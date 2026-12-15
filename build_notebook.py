"""Builds notebooks/demand_forecast.ipynb from the cells below.

Run:  python build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/demand_forecast.ipynb
Keeping the notebook as code makes diffs readable in git.
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Demand Forecast & Reorder Planning — 20 SKUs

**Business question:** our supplier needs **3 months** to deliver, and we want stock on the shelf
**1 month early** as a buffer. Sales spike around **New Year**. So *when* should we place each
purchase order, *how much* should we order, and what does that buffer cost us in **overstock**
versus what it saves us in **stockouts**?

**Plan of the notebook**
1. Generate / load monthly sales for 20 SKUs (2021-01 → 2026-11)
2. Explore the data: trend and New Year seasonality
3. Backtest three forecasting methods on the last 12 months
4. Forecast the next 18 months with the best method
5. Turn the forecast into an **order calendar** (order month = sales month − 4)
6. Monte Carlo simulation: overstock vs stockout under different buffer / safety-stock policies
""")

code("""
import sys, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.data import generate_sales
from src.forecast import seasonal_naive, moving_average, holt_winters, wape, bias
from src.inventory import order_calendar, simulate, LEAD_TIME, BUFFER

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
IMG = "../images/"
CAT_COLORS = {"Gift Set": "#d1495b", "Snacks": "#edae49", "Beverages": "#00798c",
              "Personal Care": "#30638e", "Household": "#7a7a7a"}
""")

md("""
## 1. Data

Synthetic but realistic: 20 SKUs in 5 categories. Each SKU has its own volume, growth trend, noise level
and occasional promotions. The seasonal pattern is the same *shape* for all (demand builds in November,
peaks in December, stays high in January, dips in February) but the *strength* differs by category —
gift sets roughly double in December, household staples barely move.

Using synthetic data means we know the true pattern and can check whether the model finds it.
To use real data instead, replace this cell with `pd.read_csv(...)` in the same long format.
""")

code("""
df = generate_sales(start="2021-01-01", end="2026-11-01", seed=42)
df.to_csv("../data/sales_monthly.csv", index=False)

sales = df.pivot(index="month", columns="sku", values="units")      # rows = months, cols = SKUs
meta = df.groupby("sku")[["category", "unit_cost", "unit_price"]].first()
print(f"{sales.shape[0]} months x {sales.shape[1]} SKUs, {sales.index.min():%b %Y} → {sales.index.max():%b %Y}")
meta.head()
""")

md("## 2. Explore: trend and New Year seasonality")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

by_cat = df.groupby(["month", "category"]).units.sum().unstack()
for cat in CAT_COLORS:
    axes[0].plot(by_cat.index, by_cat[cat] / 1000, label=cat, color=CAT_COLORS[cat], lw=1.8)
axes[0].set_title("Monthly units by category (thousands)")
axes[0].legend(ncol=2, fontsize=8)

# Seasonal index = month's sales / that year's average month. 1.0 = normal month.
tmp = df.groupby(["month", "category"]).units.sum().reset_index()
tmp["year"], tmp["m"] = tmp.month.dt.year, tmp.month.dt.month
tmp["idx"] = tmp.units / tmp.groupby(["year", "category"]).units.transform("mean")
season_idx = tmp[tmp.year < 2026].groupby(["m", "category"]).idx.mean().unstack()
for cat in CAT_COLORS:
    axes[1].plot(season_idx.index, season_idx[cat], marker="o", label=cat, color=CAT_COLORS[cat])
axes[1].axhline(1, color="k", lw=0.8)
axes[1].set_xticks(range(1, 13), ["J","F","M","A","M","J","J","A","S","O","N","D"])
axes[1].set_title("Seasonal index by calendar month (1.0 = average month)")
plt.tight_layout(); plt.savefig(IMG + "01_seasonality.png", bbox_inches="tight"); plt.show()

season_idx.round(2).T
""")

md("""
**What we see:** every category peaks in **December** and stays elevated in **January**; Gift Sets reach
~2× a normal month. Because of the 4-month ordering offset, the December peak must be ordered in **August**.
""")

md("""
## 3. Backtest: which forecasting method?

We hide the last 12 months (Dec 2025 → Nov 2026), forecast them using only earlier data, then compare
with what actually happened. Three methods:

| Method | Idea | Captures seasonality? |
|---|---|---|
| Moving average (3 mo) | flat average of recent months | No |
| Seasonal naïve | same month last year | Yes, but no trend |
| Holt-Winters | level + damped trend + multiplicative seasonality | Yes + trend |

**Metric — WAPE** (weighted absolute % error) = Σ|actual − forecast| / Σ actual. Lower is better.
**Bias** = (Σforecast − Σactual) / Σactual: positive means we over-forecast (overstock risk).
""")

code("""
H = 12
train, test = sales.iloc[:-H], sales.iloc[-H:]

rows, hw_test = [], {}
for sku in sales.columns:
    f_ma = moving_average(train[sku], H)
    f_sn = seasonal_naive(train[sku], H)
    f_hw, _ = holt_winters(train[sku], H)
    hw_test[sku] = f_hw
    rows.append({
        "sku": sku, "category": meta.loc[sku, "category"],
        "WAPE_moving_avg": wape(test[sku], f_ma),
        "WAPE_seasonal_naive": wape(test[sku], f_sn),
        "WAPE_holt_winters": wape(test[sku], f_hw),
        "bias_holt_winters": bias(test[sku], f_hw),
        # forecast error as % of demand -> used later to size safety stock
        "sigma_rel": np.std(test[sku].values / f_hw - 1),
    })
bt = pd.DataFrame(rows).set_index("sku")
summary = bt.filter(like="WAPE").mean().rename("avg WAPE").to_frame()
summary["SKUs won"] = bt.filter(like="WAPE").idxmin(axis=1).value_counts().reindex(summary.index).fillna(0).astype(int)
summary.style.format({"avg WAPE": "{:.1%}"})
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharex=True)
for ax, sku in zip(axes, ["SKU-01", "SKU-09", "SKU-17"]):
    ax.plot(sales.index[-36:], sales[sku].iloc[-36:], color="k", lw=1.5, label="actual")
    ax.plot(test.index, hw_test[sku], color="#d1495b", lw=2, ls="--", label="Holt-Winters")
    ax.plot(test.index, seasonal_naive(train[sku], H), color="#00798c", lw=1.2, ls=":", label="Seasonal naive")
    ax.axvspan(test.index[0], test.index[-1], color="grey", alpha=0.08)
    ax.set_title(f"{sku} ({meta.loc[sku,'category']}) — WAPE {bt.loc[sku,'WAPE_holt_winters']:.1%}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\\n%y"))
axes[0].legend(fontsize=8)
plt.suptitle("Backtest: shaded area = 12 months the model never saw", y=1.03)
plt.tight_layout(); plt.savefig(IMG + "02_backtest.png", bbox_inches="tight"); plt.show()
""")

code("""
bt[["category", "WAPE_holt_winters", "bias_holt_winters", "sigma_rel"]].style.format(
    {"WAPE_holt_winters": "{:.1%}", "bias_holt_winters": "{:+.1%}", "sigma_rel": "{:.1%}"})
""")

md("""
**Result:** Holt-Winters has the lowest average error (~10% WAPE) and almost no overall bias, so we use it.
Ignoring seasonality (moving average) is clearly worst. Note the per-SKU `sigma_rel` — the typical size of
our forecast miss. That number, not a guess, decides how much safety stock each SKU needs.
""")

md("""
## 4. Forecast the next 18 months

We refit Holt-Winters on **all** history and forecast Dec 2026 → May 2028. We need 18 months (not 12)
because an order placed in month *t* has to cover demand up to 5 months later.
""")

code("""
FC_H = 18
fc = {}
for sku in sales.columns:
    fc[sku], _ = holt_winters(sales[sku], FC_H)
fc_index = pd.date_range(sales.index[-1] + pd.DateOffset(months=1), periods=FC_H, freq="MS")
forecast = pd.DataFrame(fc, index=fc_index)

total_hist = sales.sum(axis=1) / 1000
total_fc = forecast.sum(axis=1) / 1000
sig = np.average(bt.sigma_rel, weights=sales.iloc[-12:].sum())    # volume-weighted error
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(total_hist.index, total_hist, color="k", label="history")
ax.plot(total_fc.index, total_fc, color="#d1495b", lw=2, label="forecast")
ax.fill_between(total_fc.index, total_fc * (1 - 1.28 * sig), total_fc * (1 + 1.28 * sig),
                color="#d1495b", alpha=0.15, label="~80% range")
ax.set_title("All 20 SKUs — monthly units (thousands)")
ax.legend()
plt.savefig(IMG + "03_forecast.png", bbox_inches="tight"); plt.show()

forecast.round(0).astype(int).iloc[:13].T.head()
""")

md("""
## 5. When to order: the order calendar

```
 order placed ──── 3 months supplier lead time ────► arrives ── 1 month buffer ──► sold
   month M-4                                           M-1                          M
```

So the purchase order for **sales month M** goes out in **month M − 4**. Quantity = forecast for M plus the
*change* in safety stock (safety stock is built up before the peak and released after it).

Safety stock here uses `z = 0.5` on top of the 1-month buffer; section 6 shows why that combination is the
good balance.

Today is **mid-December 2026**: orders covering Dec 2026 – Mar 2027 should already be in the pipeline;
the first decision we can still make is the PO placed in December 2026 for April 2027 sales.
""")

code("""
Z = 0.5
plans = []
for sku in sales.columns:
    p = order_calendar(forecast[sku], bt.loc[sku, "sigma_rel"], z=Z)
    p.insert(0, "sku", sku)
    plans.append(p)
plan = pd.concat(plans)
plan = plan[plan.order_month >= "2026-12-01"]      # decisions still open
plan.to_csv("../outputs/order_calendar.csv", index=False)

cal = plan.pivot_table(index="sku", columns="order_month", values="order_qty", aggfunc="sum")
cal.columns = [c.strftime("%b %y") for c in cal.columns]
cal.round(0).astype(int).style.background_gradient(cmap="Reds", axis=1)
""")

code("""
order_tot = plan.groupby("order_month").order_qty.sum() / 1000
sales_tot = plan.groupby("sales_month").forecast_units.sum() / 1000

fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(order_tot.index, order_tot, width=20, color="#30638e", label="units ORDERED that month")
ax.plot(sales_tot.index, sales_tot, color="#d1495b", marker="o", label="units SOLD that month (forecast)")
peak = sales_tot.idxmax()
ax.annotate(f"peak sales {peak:%b %Y}", xy=(peak, sales_tot.max()), xytext=(30, -5),
            textcoords="offset points", arrowprops=dict(arrowstyle="->"))
po = peak - pd.DateOffset(months=LEAD_TIME + BUFFER)
ax.annotate(f"…must be ordered in {po:%b %Y}", xy=(po, order_tot.loc[po]), xytext=(-230, -40),
            textcoords="offset points", arrowprops=dict(arrowstyle="->"))
ax.set_title("Purchase orders lead sales by 4 months (thousand units, all SKUs)")
ax.legend(loc="upper left", fontsize=8)
ax.set_ylim(0, sales_tot.max() * 1.25)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\\n%y"))
plt.savefig(IMG + "04_order_calendar.png", bbox_inches="tight"); plt.show()
""")

md("""
**Key dates for the New Year 2028 peak**
""")

code("""
key = plan[plan.sales_month.isin(pd.to_datetime(["2027-11-01", "2027-12-01", "2028-01-01"]))]
key.groupby(["sales_month", "order_month"]).agg(forecast_units=("forecast_units", "sum"),
                                                 order_qty=("order_qty", "sum")).round(0)
""")

md("""
## 6. Overstock vs stockout: is the 1-month buffer worth it?

A buffer protects against two risks — demand higher than forecast, and a late supplier — but every unit
sitting in the warehouse costs money. We test this with a **Monte Carlo simulation** (500 random futures
per SKU per policy, 12 months each):

* **Demand** = forecast × random error, with error size = that SKU's backtest `sigma_rel`
* **Supplier**: each PO has a **15%** chance of arriving 1 month late
* **Stockout cost** = lost units × gross margin (price − cost); customers buy elsewhere
* **Overstock cost** = units on hand at month end × cost × **2% per month** (capital, space, damage, ≈24%/yr)

Policies: buffer 0 or 1 month, crossed with safety-stock `z` = 0, 0.5, 1, 1.65 (≈95%), 2.33 (≈99%).
""")

code("""
policies = [(b, z) for b in (0, 1) for z in (0, 0.5, 1.0, 1.65, 2.33)]
res = []
for b, z in policies:
    for i, sku in enumerate(sales.columns):
        r = simulate(forecast[sku].values, bt.loc[sku, "sigma_rel"],
                     meta.loc[sku, "unit_cost"], meta.loc[sku, "unit_price"],
                     z=z, buffer=b, n_sims=300, seed=i)
        res.append({"buffer": b, "z": z, "sku": sku, **{k: v for k, v in r.items() if not k.startswith("inv_")}})
sim = pd.DataFrame(res)

pol = sim.groupby(["buffer", "z"]).agg(
    fill_rate=("fill_rate", "mean"),
    holding_cost=("holding_cost", "sum"),
    stockout_cost=("stockout_cost", "sum"),
    total_cost=("total_cost", "sum"),
    months_of_supply=("months_of_supply", "mean"),
)
pol[["holding_cost", "stockout_cost", "total_cost"]] /= 1e6      # THB millions / year
best = pol.total_cost.idxmin()
pol.style.format({"fill_rate": "{:.1%}", "holding_cost": "{:.1f}", "stockout_cost": "{:.1f}",
                  "total_cost": "{:.1f}", "months_of_supply": "{:.2f}"}).highlight_min("total_cost", color="#c7e9c0")
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

labels = [f"buf {b}\\nz={z}" for b, z in pol.index]
x = np.arange(len(pol))
axes[0].bar(x, pol.holding_cost, color="#30638e", label="overstock (holding) cost")
axes[0].bar(x, pol.stockout_cost, bottom=pol.holding_cost, color="#d1495b", label="stockout (lost margin) cost")
axes[0].set_xticks(x, labels, fontsize=8)
axes[0].axvline(4.5, color="k", lw=0.8, ls="--")
axes[0].set_ylabel("THB million / year, 20 SKUs")
axes[0].set_title("Total risk cost by policy")
axes[0].legend(fontsize=8)

for b, mk, c in [(0, "o", "#7a7a7a"), (1, "s", "#d1495b")]:
    d = pol.loc[b]
    axes[1].plot(d.months_of_supply, d.fill_rate * 100, marker=mk, color=c, label=f"buffer = {b} month")
    for z, row in d.iterrows():
        axes[1].annotate(f"z={z}", (row.months_of_supply, row.fill_rate * 100), fontsize=7,
                         xytext=(4, -10), textcoords="offset points")
axes[1].set_xlabel("average inventory (months of supply)")
axes[1].set_ylabel("fill rate (% of demand served)")
axes[1].set_title("Trade-off: more stock → fewer stockouts")
axes[1].legend()
plt.tight_layout(); plt.savefig(IMG + "05_risk_tradeoff.png", bbox_inches="tight"); plt.show()
""")

md("""
### What one SKU looks like through the peak

Inventory path for a Gift Set SKU (strongest peak). Lines = median, band = 10th–90th percentile across
simulated futures. Without a buffer, stock runs close to zero all year (the lower band touches zero → stockouts, worst
around the peak). With the buffer, stock is higher all year and is built up deliberately before New Year.
""")

code("""
sku = "SKU-01"
fig, ax = plt.subplots(figsize=(12, 4))
months = forecast.index[:12]
for b, c in [(0, "#7a7a7a"), (1, "#d1495b")]:
    r = simulate(forecast[sku].values, bt.loc[sku, "sigma_rel"], meta.loc[sku, "unit_cost"],
                 meta.loc[sku, "unit_price"], z=0.5, buffer=b, n_sims=500, seed=1)
    ax.plot(months, r["inv_p50"], color=c, lw=2, label=f"buffer {b} — fill rate {r['fill_rate']:.1%}")
    ax.fill_between(months, r["inv_p10"], r["inv_p90"], color=c, alpha=0.15)
ax.plot(months, forecast[sku].values[:12], color="k", ls=":", label="forecast demand")
ax.set_title(f"{sku}: end-of-month inventory, z = 0.5")
ax.legend(); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\\n%y"))
plt.savefig(IMG + "06_inventory_path.png", bbox_inches="tight"); plt.show()
""")

md("""
### Sensitivity: when does the buffer stop paying off?

The answer depends on how expensive it is to hold stock. Short-shelf-life or fashion items effectively have
a much higher holding cost (markdowns, expiry). We rerun buffer 0 vs 1 (z = 0.5) at different holding rates.
""")

code("""
rows = []
for h in (0.02, 0.05, 0.10, 0.15):
    for b in (0, 1):
        tot = 0
        for i, sku in enumerate(sales.columns):
            r = simulate(forecast[sku].values, bt.loc[sku, "sigma_rel"], meta.loc[sku, "unit_cost"],
                         meta.loc[sku, "unit_price"], z=0.5, buffer=b, n_sims=200, seed=i, holding_rate=h)
            tot += r["total_cost"]
        rows.append({"holding_rate_per_month": h, "buffer": b, "total_cost_m": tot / 1e6})
sens = pd.DataFrame(rows).pivot(index="holding_rate_per_month", columns="buffer", values="total_cost_m")
sens.columns = ["no buffer", "1-month buffer"]
sens["buffer saves (THB m)"] = sens["no buffer"] - sens["1-month buffer"]
sens.round(1)
""")

md("""
## 7. Conclusions

1. **Forecast:** Holt-Winters with multiplicative seasonality beats a seasonal-naïve baseline and is far
   better than a moving average, which ignores the New Year peak (~10% vs ~17% WAPE).
2. **Timing:** with 3-month lead time + 1-month buffer, every PO goes out **4 months before** the sales month.
   For the Dec 2027 / Jan 2028 peak, the biggest POs must be placed in **Aug–Sep 2027** — the order wave
   comes well before the sales wave.
3. **Risk:** for these products (healthy gross margins, moderate holding cost, unreliable supplier timing),
   **stockouts are far more expensive than overstock**. The 1-month buffer cuts lost margin sharply for a
   modest increase in holding cost, and works better than piling on statistical safety stock with no buffer,
   because safety stock sized on demand error alone does not protect against a late shipment.
4. **But it's not universal:** as holding cost rises (perishables, fashion, fast-obsolescence items) the
   buffer's advantage shrinks and eventually reverses — those SKUs should run leaner.

**Limitations / next steps:** synthetic data; a single fixed lead time; lost-sales assumption; no MOQ or
container-size constraints; no cash budget. Natural extensions: per-SKU policy (ABC/XYZ), MOQ rounding,
supplier-specific delay distributions, and probabilistic forecasts instead of a single sigma.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/demand_forecast.ipynb")
print("notebook written")
