"""Live Zero-Cost US Treasury Yield Curve Loader (Eastmoney AkShare + Yahoo Finance)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.us_treasury.instruments import UST_CODES

logger = logging.getLogger(__name__)


@dataclass
class USTMarketPanel:
    """Self-contained US Treasury Curve & Macro Panel for Layer-1 US Treasury RSI."""

    dates: pd.DatetimeIndex
    yields: pd.DataFrame          # Columns: UST_2Y, UST_5Y, UST_10Y, UST_30Y (in %)
    short_rate_3m: pd.Series      # US_3M T-Bill / SOFR proxy (in %)
    macro: pd.DataFrame           # US_2S10S_BP, US_5S30S_BP, US_3M10Y_BP, VIX (optional), US_REAL_10Y (optional)
    source: str = "live_em_yahoo_ust"

    def slice_dates(self, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None) -> USTMarketPanel:
        sl = slice(start, end)
        sub_y = self.yields.loc[sl].copy()
        return USTMarketPanel(
            dates=sub_y.index,  # type: ignore[arg-type]
            yields=sub_y,
            short_rate_3m=self.short_rate_3m.loc[sl].copy(),
            macro=self.macro.loc[sl].copy(),
            source=self.source,
        )

    def slice_prefix(self, end_idx: int) -> USTMarketPanel:
        return USTMarketPanel(
            dates=self.dates[:end_idx],
            yields=self.yields.iloc[:end_idx].copy(),
            short_rate_3m=self.short_rate_3m.iloc[:end_idx].copy(),
            macro=self.macro.iloc[:end_idx].copy(),
            source=self.source,
        )


def _fetch_eastmoney_us_curve(start_date: str) -> pd.DataFrame:
    import akshare as ak

    sd_compact = start_date.replace("-", "")
    df = ak.bond_zh_us_yield_em(start_date=sd_compact)
    if df is None or df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({
        "date": pd.to_datetime(df["日期"]),
        "UST_2Y": pd.to_numeric(df["美国国债收益率2年"], errors="coerce"),
        "UST_5Y": pd.to_numeric(df["美国国债收益率5年"], errors="coerce"),
        "UST_10Y": pd.to_numeric(df["美国国债收益率10年"], errors="coerce"),
        "UST_30Y": pd.to_numeric(df["美国国债收益率30年"], errors="coerce"),
    })
    out = out.dropna(subset=["date"]).drop_duplicates(subset=["date"]).set_index("date").sort_index()
    return out


def _fetch_yahoo_us_curve(start_date: str, end_date: str) -> pd.DataFrame:
    import yfinance as yf

    end_plus = str((pd.Timestamp(end_date) + pd.Timedelta(days=3)).date())
    raw = yf.download(
        ["^IRX", "^FVX", "^TNX", "^TYX"],
        start=start_date,
        end=end_plus,
        progress=False,
        auto_adjust=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    out = pd.DataFrame(index=pd.to_datetime(close.index))
    for sym, col in (("^IRX", "US_3M"), ("^FVX", "UST_5Y_YF"), ("^TNX", "UST_10Y_YF"), ("^TYX", "UST_30Y_YF")):
        if sym in close.columns:
            out[col] = pd.to_numeric(close[sym], errors="coerce")
    out.index = out.index.tz_localize(None) if out.index.tz is not None else out.index
    return out.sort_index()


def load_us_treasury_curve(
    start_date: str,
    end_date: str,
    cache_dir: Path,
    refresh: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load & merge official daily US Treasury curve (US_3M, UST_2Y, UST_5Y, UST_10Y, UST_30Y)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "us_treasury_curve.csv"

    cached = pd.DataFrame()
    if cache_path.exists():
        try:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True).sort_index()
        except Exception as exc:
            logger.warning("Failed reading cached US Treasury CSV: %s", exc)

    if not refresh and not cached.empty:
        return cached.loc[start_date:end_date], "cache_em_yahoo_ust"

    em_df = pd.DataFrame()
    yf_df = pd.DataFrame()
    wind_df = pd.DataFrame()
    try:
        em_df = _fetch_eastmoney_us_curve(start_date)
    except Exception as exc:
        logger.warning("Eastmoney US Treasury fetch failed (will fallback): %s", exc)
    try:
        yf_df = _fetch_yahoo_us_curve(start_date, end_date)
    except Exception as exc:
        logger.warning("Yahoo Finance US Treasury fetch failed (will fallback): %s", exc)

    # Automatic local Wind EDB backup whenever either primary source (Eastmoney or Yahoo) failed!
    if em_df.empty or yf_df.empty:
        try:
            from src.data.wind_backup import fetch_wind_us_treasury_curve

            logger.info("Triggering local Wind EDB backup for US Treasury curve (%s -> %s)...", start_date, end_date)
            wind_df = fetch_wind_us_treasury_curve(start_date, end_date)
            logger.info("Wind EDB US Treasury backup succeeded (%d rows).", len(wind_df))
        except Exception as w_exc:
            logger.warning("Wind EDB US Treasury backup unavailable: %s", w_exc)

    if em_df.empty and yf_df.empty and wind_df.empty:
        if not cached.empty:
            logger.warning("Using cached US Treasury curve due to offline network.")
            return cached.loc[start_date:end_date], "cache_em_yahoo_ust"
        raise RuntimeError("Eastmoney, Yahoo Finance, and Wind EDB US Treasury sources all failed and no cache exists.")

    idx = pd.DatetimeIndex([])
    for df in (cached, em_df, yf_df, wind_df):
        if not df.empty:
            idx = idx.union(df.index)
    idx = idx.sort_values().unique()
    idx = idx[(idx >= pd.Timestamp(start_date)) & (idx <= pd.Timestamp(end_date))]

    merged = pd.DataFrame(index=idx, dtype=float)
    for col in ("US_3M", "UST_2Y", "UST_5Y", "UST_10Y", "UST_30Y"):
        if col in cached.columns:
            merged[col] = cached[col].reindex(idx)

    # Overlay fresh Eastmoney official curve (2Y/5Y/10Y/30Y)
    if not em_df.empty:
        for col in UST_CODES:
            if col in em_df.columns:
                fresh = em_df[col].reindex(idx)
                merged[col] = fresh.combine_first(merged[col]) if col in merged.columns else fresh

    # Overlay fresh Yahoo 3M T-Bill (^IRX) and backfill any missing/fresher tail on 5Y/10Y/30Y
    if not yf_df.empty:
        if "US_3M" in yf_df.columns:
            fresh_3m = yf_df["US_3M"].reindex(idx)
            merged["US_3M"] = fresh_3m.combine_first(merged["US_3M"]) if "US_3M" in merged.columns else fresh_3m
        for yf_col, col in (("UST_5Y_YF", "UST_5Y"), ("UST_10Y_YF", "UST_10Y"), ("UST_30Y_YF", "UST_30Y")):
            if yf_col in yf_df.columns:
                fresh_y = yf_df[yf_col].reindex(idx)
                merged[col] = merged[col].combine_first(fresh_y) if col in merged.columns else fresh_y

    # Overlay Wind EDB backup for any missing/failed series
    if not wind_df.empty:
        for col in ("US_3M", "UST_2Y", "UST_5Y", "UST_10Y", "UST_30Y"):
            if col in wind_df.columns:
                w_s = wind_df[col].reindex(idx)
                merged[col] = merged[col].combine_first(w_s) if col in merged.columns else w_s

    # Strict causal forward-fill ONLY (zero bfill!)
    merged = merged.ffill()
    if "US_3M" not in merged.columns or merged["US_3M"].isna().all():
        merged["US_3M"] = (merged["UST_2Y"] - 0.35).clip(lower=0.05)
    else:
        merged["US_3M"] = merged["US_3M"].fillna((merged["UST_2Y"] - 0.35).clip(lower=0.05))
    merged = merged.dropna(subset=list(UST_CODES))

    merged.to_csv(cache_path)
    if not em_df.empty or not yf_df.empty:
        src = "live_em_yahoo_ust+wind_backup" if not wind_df.empty else "live_em_yahoo_ust"
    elif not wind_df.empty:
        src = "live_wind_edb_ust_backup"
    else:
        src = "cache_em_yahoo_ust"
    return merged, src


def build_ust_market_panel(
    ust_df: pd.DataFrame,
    external_macro: pd.DataFrame | None = None,
    source: str = "live_em_yahoo_ust",
) -> USTMarketPanel:
    """Build USTMarketPanel with curve spreads and optional global macro (VIX / US_REAL_10Y)."""
    df = ust_df.sort_index().ffill()
    yields = df[list(UST_CODES)].astype(float)
    short_3m = df["US_3M"].astype(float)

    macro = pd.DataFrame(index=yields.index, dtype=float)
    macro["US_3M"] = short_3m
    macro["UST_2Y"] = yields["UST_2Y"]
    macro["UST_5Y"] = yields["UST_5Y"]
    macro["UST_10Y"] = yields["UST_10Y"]
    macro["UST_30Y"] = yields["UST_30Y"]
    macro["US_2S10S_BP"] = (yields["UST_10Y"] - yields["UST_2Y"]) * 100.0
    macro["US_5S30S_BP"] = (yields["UST_30Y"] - yields["UST_5Y"]) * 100.0
    macro["US_3M10Y_BP"] = (yields["UST_10Y"] - short_3m) * 100.0
    if external_macro is not None:
        for c in ("VIX", "DXY", "US_REAL_10Y", "CGB_10Y"):
            if c in external_macro.columns:
                macro[c] = external_macro[c].reindex(yields.index).ffill()
    if "VIX" not in macro.columns:
        macro["VIX"] = 18.0
    else:
        macro["VIX"] = macro["VIX"].fillna(18.0)
    if "US_REAL_10Y" not in macro.columns:
        macro["US_REAL_10Y"] = (yields["UST_10Y"] - 2.30).clip(-1.5, 3.5)
    else:
        macro["US_REAL_10Y"] = macro["US_REAL_10Y"].fillna((yields["UST_10Y"] - 2.30).clip(-1.5, 3.5))

    return USTMarketPanel(
        dates=yields.index,
        yields=yields,
        short_rate_3m=short_3m,
        macro=macro,
        source=source,
    )
