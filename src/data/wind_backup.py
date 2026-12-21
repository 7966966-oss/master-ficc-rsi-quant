"""Unified Local Wind API (EDB + WSQ) Real-Data & Backup Connector for Master FICC Platform.

Architecture:
- Pulls live-verified Wind EDB historical series across ALL FICC domains:
  1. US Treasury CMT curve (`US_3M`, `UST_2Y/5Y/10Y/30Y`) + real 10Y TIPS (`US_REAL_10Y` = `G0005428`).
  2. China Bond full institutional curves (`CGB_1Y..30Y`, `CDB_3Y/5Y/10Y`, `MTN_AAA_3Y/5Y`,
     `MTN_AAp_3Y`, `LGFV_AAp_3Y`, `BANK_T2_AAA_3Y/5Y`, `DR007`, `R007`, `NCD_1Y_AAA`, `OMO_7D`).
  3. Global Macro & FX (`DXY`, `USDCNY`, real offshore `USDCNH` = `M0290205`).
- Pulls live-verified Wind WSQ real-time quotes (`rt_last`) across CFFEX, SHFE, COMEX, FX, VIX, DXY
  to patch stale primary feeds cleanly.
- Uses a single managed WindPy session per batch operation with per-code fallback & strict NaN/bounds guards.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

import pandas as pd

logger = logging.getLogger(__name__)

WIND_PY_EXTRA_PATHS: tuple[str, ...] = (
    "/Applications/Wind API.app/Contents/python",
    "/opt/apps/com.wind.wft/files/com.wind.api/python",
)

# Live-verified Wind EDB codes for US Treasury CMT Curve + 10Y TIPS (100% match to official Fed/FRED!)
WIND_UST_EDB_CODES: dict[str, str] = {
    "US_3M": "G0000884",
    "UST_2Y": "G0000887",
    "UST_5Y": "G0000889",
    "UST_10Y": "G0000891",
    "UST_30Y": "G0000893",
}

WIND_US_TIPS_EDB_CODE: str = "G0005428"  # Verified 100% identical to FRED DFII10 (10Y TIPS real yield)

# Live-verified Wind EDB codes for full China Bond Curves + Funding (2018-present real ChinaBond!)
WIND_CN_BOND_EDB_CODES: dict[str, str] = {
    "CGB_1Y": "S0059744",
    "CGB_3Y": "S0059746",
    "CGB_5Y": "S0059747",
    "CGB_7Y": "S0059748",
    "CGB_10Y": "S0059749",
    "CGB_30Y": "S0059752",
    "CDB_3Y": "M1004265",
    "CDB_5Y": "M1004267",
    "CDB_10Y": "M1004271",
    "MTN_AAA_3Y": "S0059761",
    "MTN_AAA_5Y": "S0059762",
    "MTN_AAp_3Y": "S0059774",
    "LGFV_AAp_3Y": "M0048424",
    "BANK_T2_AAA_3Y": "M1010704",
    "BANK_T2_AAA_5Y": "M1010706",
    "DR007": "M1001795",
    "R007": "M0041654",
    "NCD_1Y_AAA": "M1004678",
    "OMO_7D": "M0041371",
}

# Live-verified Wind EDB codes for Global FX & Macro real backfill (replaces derived USDCNH & US_REAL_10Y!)
WIND_GLOBAL_REAL_EDB_CODES: dict[str, str] = {
    "USDCNH": "M0290205",
    "USDCNY": "M0067855",
    "US_REAL_10Y": WIND_US_TIPS_EDB_CODE,
    "DXY": "M0000271",
}

# Live-verified Wind EDB codes for quick health diagnostics
WIND_CORE_MACRO_EDB_CODES: dict[str, str] = {
    "CGB_10Y": "S0059749",
    "DR007": "M1001795",
    "R007": "M0041654",
    "UST_10Y": "G0000891",
    "US_REAL_10Y": WIND_US_TIPS_EDB_CODE,
    "DXY": "M0000271",
    "USDCNY": "M0067855",
    "USDCNH": "M0290205",
}

# Live-verified Wind WSQ real-time quote codes across all FICC domains (22/22 verified ErrorCode=0!)
WIND_FICC_WSQ_CODES: dict[str, str] = {
    "TS": "TS.CFE",
    "TF": "TF.CFE",
    "T": "T.CFE",
    "TL": "TL.CFE",
    "CSI300": "000300.SH",
    "SHFE_AU": "AU.SHF",
    "SHFE_AG": "AG.SHF",
    "XAU_USD": "GC.CMX",
    "XAG_USD": "SI.CMX",
    "LDN_AU": "SPTAUUSDOZ.IDC",
    "LDN_AG": "SPTAGUSDOZ.IDC",
    "USDCNY": "USDCNY.IB",
    "USDCNH": "USDCNH.FX",
    "DXY": "USDX.FX",
    "EURUSD": "EURUSD.FX",
    "USDJPY": "USDJPY.FX",
    "GBPUSD": "GBPUSD.FX",
    "AUDUSD": "AUDUSD.FX",
    "USDCAD": "USDCAD.FX",
    "USDCHF": "USDCHF.FX",
    "VIX": "VIX.GI",
    "COPPER": "HG.CMX",
}

_WIND_SESSION_DEPTH = 0


def _import_windpy():
    if os.environ.get("FICC_DISABLE_WIND", "").strip().lower() in ("1", "true", "yes"):
        raise RuntimeError("WindPy disabled via FICC_DISABLE_WIND")
    for extra in (os.environ.get("WIND_PY_DIR"), *WIND_PY_EXTRA_PATHS):
        if extra and os.path.isdir(extra) and extra not in sys.path:
            sys.path.insert(0, extra)
    from WindPy import w  # type: ignore[import-not-found]
    return w


@contextmanager
def wind_session(wait_time: int = 12) -> Iterator[tuple[Any, int]]:
    """Reference-counted WindPy session manager to avoid destabilizing repeated w.start()/w.stop()."""
    global _WIND_SESSION_DEPTH
    w = _import_windpy()
    start_err = 0
    if _WIND_SESSION_DEPTH == 0:
        res = w.start(waitTime=wait_time)
        start_err = int(getattr(res, "ErrorCode", -1))
    _WIND_SESSION_DEPTH += 1
    try:
        yield w, start_err
    finally:
        _WIND_SESSION_DEPTH = max(0, _WIND_SESSION_DEPTH - 1)
        if _WIND_SESSION_DEPTH == 0:
            try:
                w.stop()
            except Exception:
                pass


def _parse_edb_result(r: Any, cols: list[str]) -> pd.DataFrame:
    if r is None or int(getattr(r, "ErrorCode", -1)) != 0 or not getattr(r, "Data", None) or not getattr(r, "Times", None):
        return pd.DataFrame()
    n_times = len(r.Times)
    if n_times == 0 or len(r.Data) < len(cols):
        return pd.DataFrame()
    idx = pd.to_datetime(r.Times)
    idx = idx.tz_localize(None) if idx.tz is not None else idx
    data_map: dict[str, pd.Series] = {}
    for i, col in enumerate(cols):
        row = r.Data[i]
        if row is not None and len(row) == n_times:
            data_map[col] = pd.Series(pd.to_numeric(row, errors="coerce"), index=idx, dtype=float)
    if not data_map:
        return pd.DataFrame()
    return pd.DataFrame(data_map).sort_index().dropna(how="all")


def fetch_wind_edb_table(
    code_map: dict[str, str],
    start_date: str,
    end_date: str,
    chunk_size: int = 8,
) -> pd.DataFrame:
    """Resiliently fetch arbitrary verified Wind EDB indicator map with batch + single-code fallback."""
    if not code_map:
        return pd.DataFrame()
    cols_all = list(code_map.keys())
    frames: list[pd.DataFrame] = []
    with wind_session(wait_time=12) as (w, _):
        for offset in range(0, len(cols_all), max(1, chunk_size)):
            chunk_cols = cols_all[offset : offset + chunk_size]
            codes_str = ",".join(code_map[c] for c in chunk_cols)
            r = w.edb(codes_str, start_date, end_date, "")
            df_chunk = _parse_edb_result(r, chunk_cols)
            if not df_chunk.empty:
                frames.append(df_chunk)
                continue
            # Per-code fallback if batch call failed or hit Wind EDB timeout (-40520008)
            for col in chunk_cols:
                r1 = w.edb(code_map[col], start_date, end_date, "")
                df1 = _parse_edb_result(r1, [col])
                if not df1.empty:
                    frames.append(df1)
    if not frames:
        raise RuntimeError(f"Wind EDB fetch returned empty for {len(cols_all)} indicators ({start_date} -> {end_date}).")
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()].sort_index()
    return out.dropna(how="all")


def fetch_wind_us_treasury_curve(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch official daily US Treasury curve (US_3M, UST_2Y/5Y/10Y/30Y) via local Wind EDB."""
    return fetch_wind_edb_table(WIND_UST_EDB_CODES, start_date, end_date, chunk_size=5)


def fetch_wind_cn_bond_curves(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch full institutional ChinaBond yield curves + DR007/R007/NCD/OMO via local Wind EDB."""
    return fetch_wind_edb_table(WIND_CN_BOND_EDB_CODES, start_date, end_date, chunk_size=6)


def fetch_wind_global_real_edb(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch real historical USDCNH (M0290205), USDCNY, 10Y TIPS (G0005428), and DXY via local Wind EDB."""
    return fetch_wind_edb_table(WIND_GLOBAL_REAL_EDB_CODES, start_date, end_date, chunk_size=4)


def fetch_wind_realtime_ficc_snapshot(keys: list[str] | None = None) -> dict[str, float]:
    """Fetch live FICC quotes via Wind WSQ (CFFEX, SHFE, COMEX, FX, VIX, DXY) for stale-feed patching."""
    use_keys = [k for k in (keys or list(WIND_FICC_WSQ_CODES.keys())) if k in WIND_FICC_WSQ_CODES]
    if not use_keys:
        return {}
    with wind_session(wait_time=12) as (w, _):
        w_codes = ",".join(WIND_FICC_WSQ_CODES[k] for k in use_keys)
        r = w.wsq(w_codes, "rt_last")
        if r is None or int(getattr(r, "ErrorCode", -1)) != 0 or not getattr(r, "Data", None) or not r.Data[0]:
            raise RuntimeError(f"Wind WSQ snapshot failed: ErrorCode={getattr(r, 'ErrorCode', -1)}")
        out: dict[str, float] = {}
        for k, val in zip(use_keys, r.Data[0]):
            if val is None:
                continue
            try:
                fv = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv) and fv > 0.0:
                out[k] = fv
        return out


def test_wind_backup_health() -> dict[str, Any]:
    """End-to-end health diagnostic of local Wind API backup (strict non-Fill=Previous EDB + WSQ)."""
    try:
        _import_windpy()
    except Exception as exc:
        return {"ok": False, "stage": "import", "error": str(exc)}

    end_d = datetime.now().strftime("%Y-%m-%d")
    start_d = (pd.Timestamp(end_d) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")

    with wind_session(wait_time=12) as (w, start_err):
        edb_cols = list(WIND_CORE_MACRO_EDB_CODES.keys())
        # Do NOT pass Fill=Previous so real last_non_null_date per series is never masked!
        edb_r = w.edb(",".join(WIND_CORE_MACRO_EDB_CODES[c] for c in edb_cols), start_d, end_d, "")
        edb_ok = (edb_r is not None) and (int(getattr(edb_r, "ErrorCode", -1)) == 0)
        edb_latest: dict[str, float | None] = {}
        edb_last_dates: dict[str, str | None] = {}
        edb_last_date = None
        if edb_ok and getattr(edb_r, "Times", None) and getattr(edb_r, "Data", None) and len(edb_r.Data) >= len(edb_cols):
            times = [str(t)[:10] for t in edb_r.Times]
            for i, col in enumerate(edb_cols):
                row = edb_r.Data[i]
                valid_pairs = []
                if row is not None and len(row) == len(times):
                    for ts_s, v in zip(times, row):
                        if v is None:
                            continue
                        try:
                            fv = float(v)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(fv):
                            valid_pairs.append((ts_s, fv))
                if valid_pairs:
                    edb_last_dates[col] = valid_pairs[-1][0]
                    edb_latest[col] = round(valid_pairs[-1][1], 4)
                else:
                    edb_last_dates[col] = None
                    edb_latest[col] = None
            non_null_dates = [d for d in edb_last_dates.values() if d]
            edb_last_date = max(non_null_dates) if non_null_dates else None

        wsq_keys = ["T", "SHFE_AU", "SHFE_AG", "XAU_USD", "XAG_USD", "USDCNY", "USDCNH", "EURUSD", "USDJPY", "DXY", "VIX"]
        wsq_r = w.wsq(",".join(WIND_FICC_WSQ_CODES[k] for k in wsq_keys), "rt_last")
        wsq_ok = (wsq_r is not None) and (int(getattr(wsq_r, "ErrorCode", -1)) == 0)
        wsq_latest: dict[str, float | None] = {}
        if wsq_ok and getattr(wsq_r, "Data", None) and wsq_r.Data[0]:
            for k, v in zip(wsq_keys, wsq_r.Data[0]):
                if v is None:
                    wsq_latest[k] = None
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    wsq_latest[k] = None
                    continue
                wsq_latest[k] = round(fv, 4) if math.isfinite(fv) else None

        return {
            "ok": bool(edb_ok and wsq_ok),
            "edb_ok": edb_ok,
            "wsq_ok": wsq_ok,
            "start_error_cosmos_note": start_err,
            "edb_last_date": edb_last_date,
            "edb_last_dates": edb_last_dates,
            "edb_latest": edb_latest,
            "wsq_latest": wsq_latest,
        }
