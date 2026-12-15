"""Reorder planning and Monte Carlo simulation of overstock vs stockout risk.

Timing rules (months):
    LEAD_TIME = 3   supplier needs 3 months from purchase order to our warehouse
    BUFFER    = 1   we want goods to land 1 month BEFORE the month they are sold
    -> a purchase order for sales month M must be placed in month M - 4.

Policy: periodic-review order-up-to ("base stock"), reviewed monthly.
    Every month we look at the inventory position
        IP = on hand + already ordered but not yet arrived
    and order enough to bring it up to
        S  = forecast demand for the next (LEAD_TIME + 1 + BUFFER) months + safety stock
    The "+1" is the review period: the order placed now must last until the next order lands.
"""
import numpy as np
import pandas as pd

LEAD_TIME = 3
BUFFER = 1
REVIEW = 1
HOLDING_RATE = 0.02  # cost of holding 1 unit for 1 month, as % of unit cost (~24%/yr)


def safety_stock(fc_window: np.ndarray, sigma_rel: float, z: float, lead: int = LEAD_TIME) -> float:
    """Safety stock = z * sigma of demand during lead time + review period.

    sigma_rel is the forecast error as % of demand (measured in the backtest).
    Monthly errors are assumed independent, so they add up as sqrt(n).
    """
    sigma_month = sigma_rel * fc_window.mean()
    return z * sigma_month * np.sqrt(lead + REVIEW)


def order_calendar(fc: pd.Series, sigma_rel: float, z: float,
                   lead: int = LEAD_TIME, buffer: int = BUFFER) -> pd.DataFrame:
    """Deterministic plan: which month to place each PO and how much.

    fc: forecast indexed by sales month. For each sales month M we place a PO
    in month M - (lead + buffer), it arrives in month M - buffer.
    Quantity = forecast for M + the change in safety stock needed by then
    (safety stock rises before the peak and is released after it).
    """
    offset = lead + buffer
    rows = []
    prev_ss = None
    for i, (m, demand) in enumerate(fc.items()):
        # safety stock needed while month M is being sold scales with M's own demand
        ss = safety_stock(fc.values[i:i + 1], sigma_rel, z, lead)
        ss_change = 0.0 if prev_ss is None else ss - prev_ss
        prev_ss = ss
        rows.append({
            "sales_month": m,
            "order_month": m - pd.DateOffset(months=offset),
            "arrival_month": m - pd.DateOffset(months=buffer),
            "forecast_units": demand,
            "safety_stock": ss,
            "order_qty": max(0.0, demand + ss_change),
        })
    return pd.DataFrame(rows)


def simulate(fc: np.ndarray, sigma_rel: float, unit_cost: float, unit_price: float,
             z: float, buffer: int, months: int = 12, n_sims: int = 500,
             delay_prob: float = 0.15, lead: int = LEAD_TIME, seed: int = 0,
             holding_rate: float = HOLDING_RATE) -> dict:
    """Monte Carlo simulation of one SKU under one policy.

    Sources of risk:
      * demand  = forecast * random error (size taken from the backtest)
      * supplier: each PO has `delay_prob` chance of arriving 1 month late
    Unmet demand is lost (customer buys elsewhere).

    Costs:
      * overstock  -> holding cost = units left at month end * cost * holding_rate
      * stockout   -> lost gross margin = lost units * (price - cost)
    """
    rng = np.random.default_rng(seed)
    cover = lead + REVIEW + buffer
    assert len(fc) >= months + cover, "forecast too short for the simulation horizon"
    margin = unit_price - unit_cost
    hold = unit_cost * holding_rate

    tot = dict(demand=0.0, sold=0.0, lost=0.0, hold_cost=0.0, lost_margin=0.0, avg_inv=0.0)
    inv_paths = np.zeros((n_sims, months))

    for s in range(n_sims):
        # Start in "steady state": the orders this policy would already have placed
        ss0 = safety_stock(fc[0:lead + REVIEW], sigma_rel, z, lead)
        on_hand = ss0 + fc[:buffer].sum()
        arrivals = np.zeros(months + lead + 2)
        for k in range(lead):
            arrivals[k] = fc[k + buffer]
        pipeline = arrivals[:lead].sum()

        demand = fc[:months] * rng.lognormal(-sigma_rel**2 / 2, sigma_rel, months)
        for t in range(months):
            on_hand += arrivals[t]
            pipeline -= arrivals[t]

            # place order up to target S
            ss = safety_stock(fc[t + lead:t + lead + REVIEW + 1], sigma_rel, z, lead)
            target = fc[t:t + cover].sum() + ss
            q = max(0.0, target - (on_hand + pipeline))
            late = rng.random() < delay_prob
            arrivals[t + lead + (1 if late else 0)] += q
            pipeline += q

            sold = min(on_hand, demand[t])
            lost = demand[t] - sold
            on_hand -= sold

            tot["demand"] += demand[t]
            tot["sold"] += sold
            tot["lost"] += lost
            tot["hold_cost"] += on_hand * hold
            tot["lost_margin"] += lost * margin
            tot["avg_inv"] += on_hand
            inv_paths[s, t] = on_hand

    n = n_sims
    return {
        "fill_rate": tot["sold"] / tot["demand"],
        "lost_units": tot["lost"] / n,
        "holding_cost": tot["hold_cost"] / n,
        "stockout_cost": tot["lost_margin"] / n,
        "total_cost": (tot["hold_cost"] + tot["lost_margin"]) / n,
        "avg_inventory": tot["avg_inv"] / (n * months),
        "months_of_supply": (tot["avg_inv"] / (n * months)) / fc[:months].mean(),
        "inv_p10": np.percentile(inv_paths, 10, axis=0),
        "inv_p50": np.percentile(inv_paths, 50, axis=0),
        "inv_p90": np.percentile(inv_paths, 90, axis=0),
    }
