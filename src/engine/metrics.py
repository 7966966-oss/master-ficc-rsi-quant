"""Shared Institutional Quantitative Metrics, Deflated Sharpe Ratio & Calendar-Anchored Rebalance Buffer.

Single source of truth reused across Layer-1 US Treasury RSI, Layer-2 Meta-Allocator RSI,
and Layer-3 CIO Reports to eliminate copy-paste drift and ensure institutional statistical rigor:
- Calendar-day exact CAGR & effective periods-per-year (handles multi-market union calendars cleanly).
- Target-zero RMS downside deviation for Sortino ratio & excess-return std for Sharpe ratio.
- Proper distinction between cash-funded total returns (subtract DR007) vs unfunded excess returns.
- Empirical Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).
- Calendar-anchored rebalance cadence immune to historical row-insertion phase shifts.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

_CALENDAR_EPOCH = pd.Timestamp("2018-01-01")


def compute_calendar_years_and_ppy(
    index: pd.Index,
    fallback_ppy: float = 250.0,
) -> tuple[float, float]:
    """Return (elapsed_calendar_years, effective_periods_per_year) from a DatetimeIndex."""
    n = len(index)
    if n < 2:
        return max(n / fallback_ppy, 1.0 / fallback_ppy), fallback_ppy
    try:
        dt_idx = pd.DatetimeIndex(index)
        days = float((dt_idx[-1] - dt_idx[0]).days)
        if days >= 14.0:
            years = days / 365.25
            ppy = float(np.clip(n / years, 120.0, 275.0))
            return years, ppy
    except Exception:
        pass
    return max(n / fallback_ppy, 1e-6), fallback_ppy


def compute_deflated_sharpe(
    returns: pd.Series,
    n_trials: int,
    sharpe_trials_std_daily: float = 0.02,
) -> float:
    """Compute Deflated Sharpe Ratio (DSR) probability with empirical or fallback trial std."""
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 30:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr_d = float(np.mean(r)) / sd
    skew = float(pd.Series(r).skew()) if n > 3 else 0.0
    kurt = float(pd.Series(r).kurt()) + 3.0 if n > 4 else 3.0
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt):
        kurt = 3.0

    t = max(1, int(n_trials))
    std_trials = max(float(sharpe_trials_std_daily), 1e-4)
    if t == 1:
        sr_star = 0.0
    else:
        g = 0.5772156649
        sr_star = std_trials * (
            (1.0 - g) * norm.ppf(1.0 - 1.0 / t)
            + g * norm.ppf(1.0 - 1.0 / (t * math.e))
        )
    denom = math.sqrt(max(1e-6, 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2)))
    return float(np.clip(norm.cdf((sr_d - sr_star) * math.sqrt(max(1.0, n - 1.0)) / denom), 0.0, 1.0))


def compute_return_stats(
    returns: pd.Series,
    dr007_series: pd.Series | None = None,
    is_excess_return: bool = False,
    n_trials: int = 1,
    sharpe_trials_std_daily: float = 0.02,
    fallback_ppy: float = 250.0,
) -> dict[str, float]:
    """Compute exact institutional performance metrics on a daily return series."""
    r = returns.dropna().astype(float)
    n = len(r)
    if n < 5:
        return {
            "n_days": float(n),
            "total_return": 0.0,
            "cagr": 0.0,
            "annual_vol": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "max_drawdown": 0.0,
            "dsr_prob": 0.0,
            "ppy": fallback_ppy,
        }

    years, ppy = compute_calendar_years_and_ppy(r.index, fallback_ppy=fallback_ppy)
    eq = (1.0 + r).cumprod()
    tot_ret = float(eq.iloc[-1] - 1.0)
    cagr = float(max(eq.iloc[-1], 1e-9) ** (1.0 / max(years, 1e-6)) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(ppy))

    if is_excess_return or dr007_series is None:
        excess = r
    else:
        dt_idx = pd.DatetimeIndex(r.index)
        dt_days = dt_idx.to_series().diff().dt.days.fillna(1.0).clip(lower=1.0, upper=10.0)
        rf_ann = dr007_series.reindex(r.index).ffill().fillna(1.80) / 100.0
        rf_daily = rf_ann * (dt_days / 365.0)
        excess = r - rf_daily

    ex_vol = float(excess.std(ddof=1) * math.sqrt(ppy))
    sharpe = float((excess.mean() * ppy) / ex_vol) if ex_vol > 1e-9 else 0.0

    # Exact target-zero RMS downside deviation over ALL N periods (not subset std!)
    down_sq = np.minimum(excess.to_numpy(dtype=float), 0.0) ** 2
    dvol = float(math.sqrt(float(np.mean(down_sq))) * math.sqrt(ppy))
    sortino = float((excess.mean() * ppy) / dvol) if dvol > 1e-9 else 0.0

    # Anchor running peak at initial equity 1.0 so Day-1 drawdowns are never hidden
    peak = np.maximum(1.0, eq.cummax().to_numpy(dtype=float))
    max_dd = float(np.min(eq.to_numpy(dtype=float) / peak - 1.0))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0
    dsr = compute_deflated_sharpe(excess, n_trials=n_trials, sharpe_trials_std_daily=sharpe_trials_std_daily)

    return {
        "n_days": float(n),
        "total_return": tot_ret,
        "cagr": cagr,
        "annual_vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_dd,
        "dsr_prob": dsr,
        "ppy": ppy,
    }


def apply_calendar_rebalance_buffer(
    weights: pd.DataFrame,
    rebal_freq: int = 10,
    buffer_l1: float = 0.08,
) -> pd.DataFrame:
    """Calendar-anchored rebalance cadence with L1 turnover buffer (immune to historical row insertion drift).

    Rebalance eligibility is determined strictly by calendar business-day index relative to a fixed epoch
    (2018-01-01) rather than positional row index `i`, so inserting/backfilling an earlier row never
    phase-shifts future rebalance dates.
    """
    freq = max(1, int(rebal_freq))
    buf = max(0.0, float(buffer_l1))
    arr = weights.fillna(0.0).to_numpy(dtype=float)
    n = len(arr)
    if n == 0:
        return weights.copy()

    out = np.zeros_like(arr)
    cur = np.zeros(arr.shape[1], dtype=float)
    initialized = False

    if isinstance(weights.index, pd.DatetimeIndex):
        # Deterministic calendar weekday counter from fixed epoch
        epoch_ordinal = _CALENDAR_EPOCH.toordinal()
        # Approximate business-day ordinal (5/7 of calendar days, exact across weeks)
        bday_ord = np.array(
            [((ts.toordinal() - epoch_ordinal) // 7) * 5 + min(4, (ts.toordinal() - epoch_ordinal) % 7) for ts in weights.index],
            dtype=int,
        )
        last_slot = -1
        for i in range(n):
            tgt = arr[i]
            slot = int(bday_ord[i] // freq)
            is_rebal_day = (not initialized) or (slot != last_slot)
            if is_rebal_day and (not initialized or float(np.abs(tgt - cur).sum()) >= buf):
                cur = tgt.copy()
                initialized = True
                last_slot = slot
            elif is_rebal_day:
                last_slot = slot
            out[i] = cur
    else:
        for i in range(n):
            tgt = arr[i]
            if (not initialized) or (i % freq == 0 and float(np.abs(tgt - cur).sum()) >= buf):
                cur = tgt.copy()
                initialized = True
            out[i] = cur

    return pd.DataFrame(out, index=weights.index, columns=weights.columns)
