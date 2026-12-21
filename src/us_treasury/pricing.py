"""Institutional Yield-to-Excess-Return Pricing for CME US Treasury Futures (ZT/ZF/ZN/ZB)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.us_treasury.instruments import UST_CODES, UST_INSTRUMENTS
from src.us_treasury.loader import USTMarketPanel


@dataclass(frozen=True)
class USTReturnComponents:
    carry: pd.DataFrame                # Excess carry over 3M USD T-Bill BEY funding (Row 0 = 0.0)
    rolldown: pd.DataFrame             # Causal yield-curve rolldown gain (Row 0 = 0.0)
    duration_gain: pd.DataFrame        # -ModDur(y_{t-1}) * dy
    convexity: pd.DataFrame            # +0.5 * Conv(y_{t-1}) * dy^2
    roll_drag: pd.DataFrame            # Annualized CME quarterly roll friction <= 0 (MUST apply on |w|!)
    gross_excess_return: pd.DataFrame  # Signed daily futures excess return EXCLUDING roll_drag (USD basis)


def _irx_discount_to_bey(d_pct: pd.Series) -> pd.Series:
    """Convert 13-week T-Bill bank discount yield (%) to Bond Equivalent Yield (%)."""
    d = (d_pct.astype(float) / 100.0).clip(lower=0.0, upper=0.25)
    bey = (365.0 * d) / (360.0 - 91.0 * d).clip(lower=1.0)
    return bey * 100.0


def _dynamic_ctd_duration(base_dur: float, y_lag_pct: pd.Series, ref_yield_pct: float = 4.0) -> pd.Series:
    """Adjust modified duration smoothly for yield-level regime (0.5% vs 5.5% rates)."""
    # Closed-form first-order duration sensitivity: D(y) ~= D_ref * (1 + ref_y) / (1 + y) * convexity_factor
    y_dec = (y_lag_pct.fillna(ref_yield_pct) / 100.0).clip(lower=0.001, upper=0.12)
    ref_dec = ref_yield_pct / 100.0
    # Longer tenors expand more in duration at low yields; damp factor gently for CTD switching
    ratio = ((1.0 + ref_dec) / (1.0 + y_dec)) * (1.0 + 0.12 * base_dur * (ref_dec - y_dec))
    return (base_dur * ratio.clip(lower=0.75, upper=1.35)).astype(float)


def compute_ust_return_components(
    panel: USTMarketPanel,
    trading_days: float = 250.0,
) -> USTReturnComponents:
    """Compute strictly causal daily excess returns for UST 2Y/5Y/10Y/30Y futures (zero Bar-0 leak)."""
    y = panel.yields[list(UST_CODES)].astype(float)
    y_lag = y.shift(1)

    r3m_raw = panel.short_rate_3m.astype(float)
    # Yahoo ^IRX is bank-discount yield; Wind G0000884 is already CMT BEY
    if "wind" not in panel.source.lower() and "synth" not in panel.source.lower():
        r3m_bey = _irx_discount_to_bey(r3m_raw)
    else:
        r3m_bey = r3m_raw
    r3m_lag = r3m_bey.shift(1)

    # Actual calendar day count fraction (ACT/365) for carry accrual (falls back to 1/trading_days on non-DatetimeIndex)
    if isinstance(panel.dates, pd.DatetimeIndex) and len(panel.dates) >= 2:
        dt_days = panel.dates.to_series().diff().dt.days.fillna(0.0).clip(lower=0.0, upper=10.0)
        year_frac = pd.Series(dt_days.to_numpy(dtype=float) / 365.0, index=panel.dates)
    else:
        year_frac = pd.Series(1.0 / trading_days, index=panel.dates)
        if len(year_frac):
            year_frac.iloc[0] = 0.0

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
    roll_drag = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))

    for inst in UST_INSTRUMENTS:
        code = inst.code
        dy = (y[code] - y_lag[code]).fillna(0.0) / 100.0  # decimal yield change (Row 0 = 0.0)
        eff_dur = _dynamic_ctd_duration(inst.mod_duration, y_lag[code])
        eff_conv = inst.convexity * ((eff_dur / max(inst.mod_duration, 1e-6)) ** 2)

        # 1. Exact Futures Excess Carry = (YTM_{t-1} - US_3M_BEY_{t-1}) * ACT/365 (Row 0 = 0.0)
        carry[code] = (((y_lag[code] - r3m_lag) / 100.0) * year_frac).fillna(0.0)

        # 2. Causal Rolldown = ModDur * clipped(local curve slope dy/dT) * ACT/365 (Row 0 = 0.0)
        t_idx = tenors.index(inst.tenor_years)
        prev_t = tenors[t_idx - 1]
        slope_per_yr = ((curve_lag[inst.tenor_years] - curve_lag[prev_t]) / max(inst.tenor_years - prev_t, 0.25)) / 100.0
        slope_per_yr = slope_per_yr.clip(lower=-0.025, upper=0.035)
        rolldown[code] = (eff_dur * slope_per_yr * year_frac).fillna(0.0)

        # 3. Duration + 4. Convexity
        dur_gain[code] = (-eff_dur * dy).fillna(0.0)
        conv_gain[code] = (0.5 * eff_conv * (dy ** 2)).fillna(0.0)

        # 5. Unsigned quarterly futures roll drag (<= 0; applied on |w| by backtester & Shadow OMS!)
        roll_drag[code] = (-(inst.annual_roll_drag_bps / 10_000.0) * year_frac).fillna(0.0)

    # Enforce exact 0.0 on Row 0 across all return components
    if len(panel.dates) > 0:
        for df in (carry, rolldown, dur_gain, conv_gain, roll_drag):
            df.iloc[0] = 0.0

    gross = (carry + rolldown + dur_gain + conv_gain).clip(-0.08, 0.08).fillna(0.0)
    return USTReturnComponents(
        carry=carry,
        rolldown=rolldown,
        duration_gain=dur_gain,
        convexity=conv_gain,
        roll_drag=roll_drag,
        gross_excess_return=gross,
    )
