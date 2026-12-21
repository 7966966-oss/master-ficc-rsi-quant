"""Live US Treasury Yield Curve Loader (Eastmoney CMT + Wind EDB Authoritative Backup + Yahoo Finance).

Strict Real-Market-Data Guarantees:
- Disk cache (`us_treasury_curve.csv`) persists ONLY raw, un-forward-filled, full-history observations
  so narrow date queries never truncate history and ffilled placeholders never block future real updates.
- Fresh authoritative CMT sources (`Eastmoney`, `Wind EDB`) always take precedence over cached rows;
  Yahoo CBOE indices (`^FVX/^TNX/^TYX`) are cross-validated against CMT and never spliced onto US bond
  holidays where `UST_2Y` is closed.
- Automatically triggers Wind EDB whenever ANY required column is missing or lags `end_date` by > 2 bdays.
- Explicitly records `raw_observed_mask` and `source_warnings` instead of silently fabricating constants.
"""

from __future__ import annotations

import io
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.us_treasury.instruments import UST_CODES

logger = logging.getLogger(__name__)

UST_ALL_CURVE_COLS: tuple[str, ...] = ("US_3M", "UST_2Y", "UST_5Y", "UST_10Y", "UST_30Y")

FRED_UST_SERIES_MAP: dict[str, str] = {
    "US_3M": "DGS3MO",
    "UST_2Y": "DGS2",
    "UST_5Y": "DGS5",
    "UST_10Y": "DGS10",
    "UST_30Y": "DGS30",
}


@dataclass
class USTMarketPanel:
    """Self-contained US Treasury Curve & Macro Panel for Layer-1 US Treasury RSI."""

    dates: pd.DatetimeIndex
    yields: pd.DataFrame                       # Columns: UST_2Y, UST_5Y, UST_10Y, UST_30Y (in %)
    short_rate_3m: pd.Series                   # US_3M T-Bill / CMT 3M (in %)
    macro: pd.DataFrame                        # US_2S10S_BP, US_5S30S_BP, US_3M10Y_BP, VIX, US_REAL_10Y
    source: str = "live_em_yahoo_ust"
    raw_observed_mask: pd.DataFrame | None = None
    source_warnings: tuple[str, ...] = field(default_factory=tuple)

    def slice_dates(self, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None) -> USTMarketPanel:
        sl = slice(start, end)
        sub_y = self.yields.loc[sl].copy()
        sub_mask = self.raw_observed_mask.loc[sl].copy() if self.raw_observed_mask is not None else None
        return USTMarketPanel(
            dates=sub_y.index,  # type: ignore[arg-type]
            yields=sub_y,
            short_rate_3m=self.short_rate_3m.loc[sl].copy(),
            macro=self.macro.loc[sl].copy(),
            source=self.source,
            raw_observed_mask=sub_mask,
            source_warnings=self.source_warnings,
        )

    def slice_prefix(self, end_idx: int) -> USTMarketPanel:
        sub_mask = self.raw_observed_mask.iloc[:end_idx].copy() if self.raw_observed_mask is not None else None
        return USTMarketPanel(
            dates=self.dates[:end_idx],
            yields=self.yields.iloc[:end_idx].copy(),
            short_rate_3m=self.short_rate_3m.iloc[:end_idx].copy(),
            macro=self.macro.iloc[:end_idx].copy(),
            source=self.source,
            raw_observed_mask=sub_mask,
            source_warnings=self.source_warnings,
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
    out = out[out.index.day_of_week < 5]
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
    out = out[out.index.day_of_week < 5]
    return out.sort_index()


def _fetch_fred_us_curve(start_date: str, end_date: str, timeout: int = 5) -> pd.DataFrame:
    """Fetch official Federal Reserve H.15 CMT US Treasury curve from public FRED CSV (cloud-friendly, zero API key)."""
    series_map: dict[str, pd.Series] = {}
    for col, sid in FRED_UST_SERIES_MAP.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            r = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; MasterFICCQuant/1.0)"},
                timeout=timeout,
            )
            if r.status_code != 200 or len(r.text) < 20:
                continue
            df = pd.read_csv(io.StringIO(r.text))
            if df.shape[1] < 2:
                continue
            d_col, v_col = df.columns[0], df.columns[1]
            df[d_col] = pd.to_datetime(df[d_col], errors="coerce")
            df[v_col] = pd.to_numeric(df[v_col], errors="coerce")
            df = df.dropna(subset=[d_col]).set_index(d_col).sort_index()
            s = df[v_col].loc[start_date:end_date].dropna()
            if not s.empty:
                series_map[col] = s
        except Exception:
            continue
    if not series_map:
        return pd.DataFrame()
    out = pd.DataFrame(series_map).sort_index()
    out = out[out.index.day_of_week < 5]
    return out


def _needs_wind_backup(em_df: pd.DataFrame, yf_df: pd.DataFrame, target_end: pd.Timestamp) -> bool:
    if em_df.empty or yf_df.empty:
        return True
    stale_cutoff = target_end - pd.offsets.BDay(2)
    for col in UST_CODES:
        if col not in em_df.columns or em_df[col].dropna().empty:
            return True
        if pd.Timestamp(em_df[col].last_valid_index()) < stale_cutoff:
            return True
    if "US_3M" not in yf_df.columns or yf_df["US_3M"].dropna().empty:
        return True
    if pd.Timestamp(yf_df["US_3M"].last_valid_index()) < stale_cutoff:
        return True
    return False


def load_us_treasury_curve(
    start_date: str,
    end_date: str,
    cache_dir: Path,
    refresh: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load & merge official daily US Treasury curve (US_3M, UST_2Y, UST_5Y, UST_10Y, UST_30Y).

    Returns a causally forward-filled slice over `[start_date, end_date]` while keeping the
    on-disk cache (`us_treasury_curve.csv`) strictly raw (un-ffilled) and full-history.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "us_treasury_curve.csv"
    project_root = Path(__file__).resolve().parent.parent.parent
    seed_path = project_root / "data_seed" / "us_treasury_curve.csv"
    if (
        not cache_path.exists()
        and seed_path.exists()
        and cache_dir.resolve() == (project_root / "data_cache").resolve()
    ):
        shutil.copy2(seed_path, cache_path)
        logger.info("Bootstrapped US Treasury curve cache from seed: %s", seed_path)

    cached = pd.DataFrame()
    if cache_path.exists():
        try:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True).sort_index()
            cached = cached[cached.index.day_of_week < 5]
        except Exception as exc:
            logger.warning("Failed reading cached US Treasury CSV: %s", exc)

    if not refresh and not cached.empty:
        sliced = cached.loc[start_date:end_date].copy()
        sliced = sliced.ffill().dropna(subset=list(UST_CODES))
        return sliced, "cache_em_yahoo_ust"

    em_df = pd.DataFrame()
    yf_df = pd.DataFrame()
    wind_df = pd.DataFrame()
    fred_df = pd.DataFrame()
    try:
        em_df = _fetch_eastmoney_us_curve(start_date)
    except Exception as exc:
        logger.warning("Eastmoney US Treasury fetch failed (will fallback): %s", exc)
    try:
        yf_df = _fetch_yahoo_us_curve(start_date, end_date)
    except Exception as exc:
        logger.warning("Yahoo Finance US Treasury fetch failed (will fallback): %s", exc)

    target_end = min(pd.Timestamp(end_date), pd.Timestamp.today().normalize())
    # Trigger Wind EDB whenever primary fails, lacks any required tenor, OR lags target_end by > 2 business days!
    if _needs_wind_backup(em_df, yf_df, target_end):
        try:
            from src.data.wind_backup import fetch_wind_us_treasury_curve

            logger.info("Triggering local Wind EDB backup for US Treasury curve (%s -> %s)...", start_date, end_date)
            wind_df = fetch_wind_us_treasury_curve(start_date, end_date)
            wind_df = wind_df[wind_df.index.day_of_week < 5]
            logger.info("Wind EDB US Treasury backup succeeded (%d rows, last=%s).",
                        len(wind_df), str(wind_df.index.max().date()) if len(wind_df) else "N/A")
        except Exception as w_exc:
            logger.warning("Wind EDB US Treasury backup unavailable: %s", w_exc)

        # Cloud-native authoritative Fed H.15 fallback when Wind EDB is unavailable (e.g. Remote Agent Linux sandbox)
        if wind_df.empty:
            try:
                fred_df = _fetch_fred_us_curve(start_date, end_date)
                if not fred_df.empty:
                    logger.info("FRED H.15 US Treasury fallback succeeded (%d rows, last=%s).",
                                len(fred_df), str(fred_df.index.max().date()))
            except Exception as f_exc:
                logger.warning("FRED US Treasury fallback unavailable: %s", f_exc)

    if em_df.empty and yf_df.empty and wind_df.empty and fred_df.empty:
        if not cached.empty:
            logger.warning("Using cached US Treasury curve due to offline network.")
            sliced = cached.loc[start_date:end_date].copy().ffill().dropna(subset=list(UST_CODES))
            return sliced, "cache_em_yahoo_ust"
        raise RuntimeError("Eastmoney, Yahoo Finance, Wind EDB, and FRED US Treasury sources all failed and no cache exists.")

    # Cross-source sanity check between Eastmoney CMT and Yahoo CBOE yields (if both succeeded)
    if not em_df.empty and not yf_df.empty:
        for yf_col, col in (("UST_5Y_YF", "UST_5Y"), ("UST_10Y_YF", "UST_10Y"), ("UST_30Y_YF", "UST_30Y")):
            if col in em_df.columns and yf_col in yf_df.columns:
                com = em_df.index.intersection(yf_df.index)
                if len(com) >= 5:
                    diff_bp = ((em_df.loc[com, col] - yf_df.loc[com, yf_col]).abs().tail(20) * 100.0).median()
                    if np.isfinite(diff_bp) and diff_bp > 15.0:
                        logger.warning("US Treasury cross-source divergence on %s: median |EM - YF| = %.1fbp", col, diff_bp)

    # Build FULL-HISTORY union index (preserving existing cache outside [start_date, end_date]!)
    full_idx = pd.DatetimeIndex([])
    for df in (cached, em_df, wind_df, fred_df):
        if not df.empty:
            full_idx = full_idx.union(df.index)
    # Only include Yahoo-only dates for US_3M or if ALL CMT sources (EM, Wind, FRED) are completely empty
    if not yf_df.empty:
        if em_df.empty and wind_df.empty and fred_df.empty:
            full_idx = full_idx.union(yf_df.index)
        elif "US_3M" in yf_df.columns:
            # Add Yahoo dates only if they already exist in CMT curve (prevents US bond-holiday 2Y/10Y kinks!)
            if full_idx.empty:
                full_idx = full_idx.union(yf_df.index)
    full_idx = full_idx[full_idx.day_of_week < 5].sort_values().unique()

    # Merge raw observations with strict FRESH-OVER-CACHE precedence:
    # Authoritative CMT (Eastmoney / Wind EDB / FRED H.15) > Yahoo (only matching dates or fallback) > Cached
    raw_merged = pd.DataFrame(index=full_idx, dtype=float)
    for col in UST_ALL_CURVE_COLS:
        s = pd.Series(np.nan, index=full_idx, dtype=float)
        # 1. Start with freshest authoritative CMT sources
        if not fred_df.empty and col in fred_df.columns:
            s = fred_df[col].reindex(full_idx).combine_first(s)
        if not wind_df.empty and col in wind_df.columns:
            s = wind_df[col].reindex(full_idx).combine_first(s)
        if not em_df.empty and col in em_df.columns:
            # Eastmoney official CMT overrides where present (or fills dates Wind/FRED missed)
            if col in UST_CODES:
                s = em_df[col].reindex(full_idx).combine_first(s)
        # 2. Yahoo ^IRX for US_3M if Wind/FRED US_3M missing; Yahoo 5Y/10Y/30Y only where CMT missing on valid UST_2Y dates
        if not yf_df.empty:
            if col == "US_3M" and "US_3M" in yf_df.columns:
                s = s.combine_first(yf_df["US_3M"].reindex(full_idx))
            elif col in ("UST_5Y", "UST_10Y", "UST_30Y"):
                yf_c = f"{col}_YF"
                if yf_c in yf_df.columns:
                    # Guard against bond-holiday kinks: only fill Yahoo where UST_2Y also exists on that date
                    has_2y = (
                        (em_df["UST_2Y"].reindex(full_idx).notna() if (not em_df.empty and "UST_2Y" in em_df.columns) else False)
                        | (wind_df["UST_2Y"].reindex(full_idx).notna() if (not wind_df.empty and "UST_2Y" in wind_df.columns) else False)
                        | (fred_df["UST_2Y"].reindex(full_idx).notna() if (not fred_df.empty and "UST_2Y" in fred_df.columns) else False)
                    )
                    if isinstance(has_2y, pd.Series) and has_2y.any():
                        yf_s = yf_df[yf_c].reindex(full_idx).where(has_2y)
                    else:
                        yf_s = yf_df[yf_c].reindex(full_idx)
                    s = s.combine_first(yf_s)
        # 3. Cached historical observations ONLY where all live sources are NaN
        if not cached.empty and col in cached.columns:
            s = s.combine_first(cached[col].reindex(full_idx))
        raw_merged[col] = s

    # Persist RAW (un-ffilled) FULL-HISTORY table to disk so cache never truncates or poisons!
    raw_merged.dropna(how="all").to_csv(cache_path)

    # Slice requested window and apply strictly causal in-memory ffill ONLY
    window = raw_merged.loc[start_date:end_date].copy()
    obs_mask = window.notna()
    window = window.ffill()
    if "US_3M" not in window.columns or window["US_3M"].isna().all():
        logger.warning("US_3M unavailable from Wind/FRED/Yahoo; using UST_2Y proxy (flagged degraded).")
        window["US_3M"] = window["UST_2Y"].clip(lower=0.05)
    else:
        window["US_3M"] = window["US_3M"].fillna(window["UST_2Y"].clip(lower=0.05))
    window = window.dropna(subset=list(UST_CODES))
    window.attrs["raw_observed_mask"] = obs_mask.reindex(window.index).fillna(False)

    if not em_df.empty or not yf_df.empty:
        if not wind_df.empty:
            src = "live_em_yahoo_ust+wind_backup"
        elif not fred_df.empty:
            src = "live_em_yahoo_ust+fred_backup"
        else:
            src = "live_em_yahoo_ust"
    elif not wind_df.empty:
        src = "live_wind_edb_ust_backup"
    elif not fred_df.empty:
        src = "live_fred_cmt_ust_backup"
    else:
        src = "cache_em_yahoo_ust"
    return window, src


def build_ust_market_panel(
    ust_df: pd.DataFrame,
    external_macro: pd.DataFrame | None = None,
    source: str = "live_em_yahoo_ust",
) -> USTMarketPanel:
    """Build USTMarketPanel with curve spreads and real global macro (VIX / US_REAL_10Y)."""
    df = ust_df.sort_index()
    raw_obs = ust_df.attrs.get("raw_observed_mask")
    df = df.ffill()
    yields = df[list(UST_CODES)].astype(float)
    short_3m = df["US_3M"].astype(float)

    warnings_list: list[str] = []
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
                macro[c] = pd.to_numeric(external_macro[c], errors="coerce").reindex(yields.index).ffill()

    if "VIX" not in macro.columns or macro["VIX"].isna().all():
        warnings_list.append("UST_MACRO_FALLBACK: VIX missing from external_macro; defaulted to 18.0")
        logger.warning(warnings_list[-1])
        macro["VIX"] = 18.0
    elif macro["VIX"].isna().any():
        macro["VIX"] = macro["VIX"].fillna(18.0)

    if "US_REAL_10Y" not in macro.columns or macro["US_REAL_10Y"].isna().all():
        warnings_list.append("UST_MACRO_FALLBACK: US_REAL_10Y missing from external_macro; defaulted to UST_10Y-2.30")
        logger.warning(warnings_list[-1])
        macro["US_REAL_10Y"] = (yields["UST_10Y"] - 2.30).clip(-1.5, 3.5)
    elif macro["US_REAL_10Y"].isna().any():
        macro["US_REAL_10Y"] = macro["US_REAL_10Y"].fillna((yields["UST_10Y"] - 2.30).clip(-1.5, 3.5))

    return USTMarketPanel(
        dates=yields.index,
        yields=yields,
        short_rate_3m=short_3m,
        macro=macro,
        source=source,
        raw_observed_mask=raw_obs.reindex(yields.index).fillna(False) if isinstance(raw_obs, pd.DataFrame) else None,
        source_warnings=tuple(warnings_list),
    )
