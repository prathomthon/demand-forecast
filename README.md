# Demand Forecast & Reorder Planning

Forecasting monthly demand for **20 SKUs** with a strong **New Year peak**, then turning that forecast into
a **purchase-order calendar** and testing how much safety buffer is worth carrying, trading **overstock**
cost against **stockout** cost.

![Order calendar](images/04_order_calendar.png)

## The problem

A retailer buys from a supplier with a **3-month lead time** and wants goods in the warehouse **1 month
before** they sell (a buffer against late shipments and demand surprises). Demand is seasonal: it builds in
November, peaks in December, stays high in January, then drops in February.

This raises three questions:

1. **How much** will each SKU sell, month by month?
2. **When** must each purchase order be placed so stock arrives in time for the peak?
3. **How much buffer** should we carry? Too little means lost sales. Too much means cash tied up in stock.

## Approach

| Step | What | Why |
|---|---|---|
| 1. Data | Synthetic monthly sales, Jan 2021 → Nov 2026, 20 SKUs in 5 categories with different trend, noise, promo spikes and peak strength | Known ground truth; easy to swap for real data in the same long format |
| 2. Explore | Category trends and seasonal index by calendar month | Confirms the December/January peak and how strong it is by category |
| 3. Backtest | Hold out the last 12 months; compare 3-month moving average, seasonal naïve and Holt-Winters | Choose the model on data it never saw, not on in-sample fit |
| 4. Forecast | Holt-Winters (damped additive trend, multiplicative seasonality) refit on full history, 18 months ahead | An order placed today has to cover demand up to 5 months out |
| 5. Order calendar | PO for sales month **M** is placed in **M − 4** (3 months lead + 1 month buffer) | Converts a forecast into concrete purchasing dates and quantities |
| 6. Risk simulation | Monte Carlo, 300 futures × 20 SKUs × 10 policies, with demand error and a 15% chance each PO is 1 month late | Measures overstock and stockout cost instead of guessing |

**Inventory policy:** monthly review, order-up-to. Each month:

```
inventory position = on hand + on order
order-up-to level  = forecast for next (lead 3 + review 1 + buffer 1) months + safety stock
order quantity     = max(0, order-up-to level − inventory position)
safety stock       = z × forecast error (from backtest) × √(lead + review)
```

**Costs:** stockout = lost units × gross margin; overstock = month-end units × unit cost × 2% per month
(≈24% a year for capital, storage and damage).

## Results

**Forecast accuracy (12-month backtest, WAPE, lower is better)**

| Method | Avg WAPE | SKUs where best |
|---|---|---|
| 3-month moving average | 17.5% | 2 |
| Seasonal naïve | 11.4% | 4 |
| **Holt-Winters** | **10.1%** | **14** |

Holt-Winters also has almost no overall bias, so it doesn't systematically push us toward overstock or
stockout.

![Backtest](images/02_backtest.png)

**When to order for the New Year 2028 peak (all SKUs)**

| Sales month | Place PO in | Forecast units | Order qty (incl. safety stock build-up) |
|---|---|---|---|
| Nov 2027 | **Jul 2027** | 43.7k | 44.5k |
| Dec 2027 | **Aug 2027** | 54.1k | 55.5k |
| Jan 2028 | **Sep 2027** | 51.8k | 51.6k |

The purchasing peak (Aug–Sep) comes **4 months before** the sales peak. The full per-SKU calendar is in
[`outputs/order_calendar.csv`](outputs/order_calendar.csv).

**Overstock vs stockout, 20 SKUs, one year (THB million)**

| Policy | Fill rate | Holding cost | Lost margin | **Total** |
|---|---|---|---|---|
| No buffer, z = 0 | 90.4% | 0.4 | 5.5 | 6.0 |
| No buffer, z = 2.33 (≈99%) | 96.2% | 1.2 | 2.3 | 3.4 |
| **1-month buffer, z = 0.5** | **99.4%** | 2.1 | 0.3 | **2.4** |
| 1-month buffer, z = 2.33 | 100.0% | 2.9 | 0.0 | 3.0 |

![Risk trade-off](images/05_risk_tradeoff.png)

**Key findings**

1. **Stockouts cost more than overstock here.** Gross margins are 35–90% of cost, while holding a unit
   costs 2% a month, so a lost sale costs about as much as holding that unit for one to four years.
2. **The 1-month buffer beats safety stock alone.** Even at z = 2.33, a no-buffer policy only reaches 96%
   fill rate, because safety stock sized on *demand* error doesn't protect against a *late shipment*.
   Arriving one month early does.
3. **Don't over-insure.** On top of the buffer, more safety stock (z > 0.5) adds holding cost faster than it
   saves lost margin.
4. **This depends on holding cost.** The buffer saves THB 2.7m a year at 2%/month holding cost, roughly
   breaks even at 5%, and loses money at 10%+. Perishable, fashion or fast-obsolescence SKUs should run
   leaner than these 20.

![Inventory path](images/06_inventory_path.png)

## Limitations

- The data is synthetic. Real data adds stock-outs hidden in sales history (censored demand), new products
  and discontinued ones.
- Lead time is fixed at 3 months, with a simple 15% chance of a 1-month delay.
- Unmet demand is assumed lost, not backordered.
- No minimum order quantities, container sizes, shelf life or cash budget.
- One policy for all SKUs. An ABC/XYZ split would set a different z for each SKU.

## Repository structure

```
demand-forecast/
├── notebooks/demand_forecast.ipynb   # full analysis with charts (start here)
├── src/
│   ├── data.py                       # synthetic data generator
│   ├── forecast.py                   # models + WAPE / bias metrics
│   └── inventory.py                  # order calendar + Monte Carlo simulation
├── build_notebook.py                 # generates the notebook from code
├── data/sales_monthly.csv            # generated dataset
├── outputs/order_calendar.csv        # PO plan per SKU
└── images/                           # charts used in this README
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/demand_forecast.ipynb      # run all cells
```

To rebuild the notebook from source and re-execute it:

```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/demand_forecast.ipynb
```

To use your own data, replace the `generate_sales(...)` call with a CSV that has the columns
`month, sku, category, units, unit_cost, unit_price`.
