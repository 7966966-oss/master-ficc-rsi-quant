"""Institutional Yield-to-Excess-Return Pricing for CME US Treasury Futures (ZT/ZF/ZN/ZB)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.us_treasury.instruments import UST_CODES, UST_INSTRUMENTS
from src.us_treasury.loader import USTMarketPanel


@dataclass(frozen=True)
class USTReturnComponents:
    carry: pd.DataFrame            # Excess carry over 3M USD T-Bill funding
    rolldown: pd.DataFrame         # Causal yield-curve rolldown gain
    duration_gain: pd.DataFrame    # -ModDur * dy
    convexity: pd.DataFrame        # +0.5 * Conv * dy^2
    gross_excess_return: pd.DataFrame  # Total daily futures excess return (USD basis)


def compute_ust_return_components(
    panel: USTMarketPanel,
    trading_days: float = 250.0,
) -> USTReturnComponents:
    """Compute exact strictly causal daily excess returns for UST 2Y/5Y/10Y/30Y futures."""
    y = panel.yields[list(UST_CODES)].astype(float)
    y_lag = y.shift(1).ffill().fillna(y)
    r3m_lag = panel.short_rate_3m.shift(1).ffill().fillna(panel.short_rate_3m)

    # Full lagged curve points for rolldown slope estimation: [0.25y, 2y, 5y, 10y, 30y]
    tenors = [0.25, 2.0, 5.0, 10.0, 30.0]
    curve_lag = pd.DataFrame({
        0.25: r3m_lag,
        2.0: y_lag["UST_2Y"],
        5.0: y_lag["UST_5Y"],
        10.0: y_lag["UST_10Y"],
        30.0: y_lag["UST_30Y"],
    }, index=panel.dates)

    carry = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))
    rolldown = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))
    dur_gain = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))
    conv_gain = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))

    for inst in UST_INSTRUMENTS:
        code = inst.code
        dy = (y[code] - y[code].shift(1)).fillna(0.0) / 100.0  # decimal yield change

        # 1. Exact Futures Excess Carry = (YTM_{t-1} - US_3M_{t-1}) / 250
        carry[code] = ((y_lag[code] - r3m_lag) / 100.0) / trading_days

        # 2. Causal Rolldown = ModDur * (local curve slope dy/dT) / 250
        t_idx = tenors.index(inst.tenor_years)
        prev_t = tenors[t_idx - 1]
        slope_per_yr = (curve_lag[inst.tenor_years] - curve_lag[prev_t]) / max(inst.tenor_years - prev_t, 0.25)
        rolldown[code] = (inst.mod_duration * (slope_per_yr / 100.0)) / trading_days

        # 3. Duration + 4. Convexity
        dur_gain[code] = -inst.mod_duration * dy
        conv_gain[code] = 0.5 * inst.convexity * (dy ** 2)

    gross = (carry + rolldown + dur_gain + conv_gain).clip(-0.08, 0.08).fillna(0.0)
    return USTReturnComponents(
        carry=carry.fillna(0.0),
        rolldown=rolldown.fillna(0.0),
        duration_gain=dur_gain.fillna(0.0),
        convexity=conv_gain.fillna(0.0),
        gross_excess_return=gross,
    )
