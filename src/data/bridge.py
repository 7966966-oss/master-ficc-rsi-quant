"""Cross-Engine Federated Data & 6-Sleeve Signal Bridge (CN Bond + US Treasury + Global Gold/Silver/FX).

Institutional Real-Market-Data & Strict Causality Guarantees:
1. Propagates `force_refresh` into sibling extractors (`cn-bond-rsi-quant`, `global-ficc-rsi-quant`) and
   strictly rejects any `"synthetic"` fallback source in live runs.
2. Enriches & backfills 100% real historical + live curves via local Wind EDB / WSQ (all 15 ChinaBond
   cash curves + DR007/R007/NCD/OMO, real offshore USDCNH `M0290205`, real 10Y TIPS `G0005428`, and
   real-time WSQ EOD patching when AkShare/Yahoo lag), eliminating proxy->live seam cliffs.
3. Exact CNY-base return translation with ZERO round-trip FX corruption:
   - Onshore CNY contracts (`SHFE_AU`, `SHFE_AG`, `cn_bond`): pure native CNY returns (never multiplied by FX!).
   - `USDCNY`/`USDCNH`: pure native CNY returns (`spot + carry`, no quadratic FX distortion).
   - `USD/XXX` G10 pairs (`USDJPY`, `USDCAD`, `USDCHF`): exact USD return `(1 - FX_{t-1}/FX_t) + carry`
     translated via `(1 + r_USDCNY)`.
   - `XXX/USD` pairs & USD futures (`EURUSD`, `GBPUSD`, `AUDUSD`, `XAU_USD`, `XAG_USD`, `UST_*`):
     exact USD excess return & carry translated via `(1 + r_USDCNY)`.
   - Unsigned futures roll drag (`<= 0`) stored separately in `instrument_roll_drag` and applied strictly
     on `abs(weight)` / `abs(notional)` so short futures NEVER earn roll friction.
4. Unified causal `shift(1)` lag across all 3 layers, weekday-only execution calendar (eliminating
   weekend make-up day global trades), explicit per-instrument `market_open_mask`, and full data
   freshness / provenance tracking.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    ALL_SLEEVES,
    FX_USD_SIGN,
    INSTRUMENT_CONTRACT_SPECS,
    INSTRUMENT_MARGIN_RATES,
    KNOWN_FX_CODES,
    MasterAntiCheatConfig,
    MasterRiskConfig,
    MasterSplitConfig,
    SleeveId,
)
from src.us_treasury.instruments import UST_CODES, UST_INSTRUMENTS
from src.us_treasury.loader import build_ust_market_panel, load_us_treasury_curve
from src.us_treasury.pricing import compute_ust_return_components
from src.us_treasury.rsi_engine import (
    CompiledUSTStrategy,
    load_saved_ust_champion,
    run_us_treasury_rsi,
    simulate_ust_strategy,
)

logger = logging.getLogger(__name__)


def classify_instrument_taxonomy(code: str, domain: str, asset_class: str, is_futures: bool) -> dict[str, str]:
    """Assign institutional FICC top-level asset class, sub-category & reporting group (fails closed on unknown)."""
    if domain == "cn_bond":
        if is_futures or code in ("TS", "TF", "T", "TL"):
            sub = "中金所国债期货"
        elif asset_class in ("credit_mtn", "credit_lgfv", "bank_t2") or any(k in code for k in ("MTN", "LGFV", "BANK_T2", "NCD")):
            sub = "中国信用债与银行二永"
        else:
            sub = "中国国债与政金债"
        return {"asset_class_cn": "债券类 (中债+美债)", "sub_category_cn": sub, "report_group": "债券-中债"}
    if domain == "us_treasury" or code in UST_CODES:
        return {"asset_class_cn": "债券类 (中债+美债)", "sub_category_cn": "美国国债期货 (CME UST)", "report_group": "债券-美债"}
    if domain == "gold" or code in ("XAU_USD", "SHFE_AU"):
        sub = "内盘沪金 (SHFE AU)" if code == "SHFE_AU" else "外盘黄金 (COMEX GC)"
        return {"asset_class_cn": "贵金属-黄金类", "sub_category_cn": sub, "report_group": "贵金属-黄金"}
    if domain == "silver" or code in ("XAG_USD", "SHFE_AG"):
        sub = "内盘沪银 (SHFE AG)" if code == "SHFE_AG" else "外盘白银 (COMEX SI)"
        return {"asset_class_cn": "贵金属-白银类", "sub_category_cn": sub, "report_group": "贵金属-白银"}
    if domain == "fx" or code in KNOWN_FX_CODES:
        sub = "人民币主核 (CNY/CNH)" if code in ("USDCNY", "USDCNH") else "G10 交叉外汇"
        return {"asset_class_cn": "外汇类", "sub_category_cn": sub, "report_group": "外汇"}
    raise ValueError(f"Unknown FICC instrument taxonomy: code={code!r}, domain={domain!r}, asset_class={asset_class!r}")


def _enrich_meta_specs(code: str, base_meta: dict[str, Any]) -> dict[str, Any]:
    """Attach authoritative contract sizing, margin rate, and FX USD sign from config.py."""
    m = dict(base_meta)
    spec = INSTRUMENT_CONTRACT_SPECS.get(code)
    if spec is not None:
        m["sizing_mode"] = spec.sizing_mode
        m["contract_multiplier"] = float(spec.multiplier)
        m["quantity_unit"] = spec.unit_label
        m["native_ccy"] = spec.native_ccy
        m["unit_desc"] = spec.unit_desc
    else:
        m["sizing_mode"] = "cn_cash_bond"
        m["contract_multiplier"] = 10_000.0
        m["quantity_unit"] = "万面值"
        m["native_ccy"] = "CNY"
        m.setdefault("unit_desc", "银行间现券(万元面值)")

    if code in INSTRUMENT_MARGIN_RATES:
        m["margin_rate"] = float(INSTRUMENT_MARGIN_RATES[code])
    elif m.get("domain") == "cn_bond" and not m.get("is_futures", False):
        m["margin_rate"] = 1.00
    else:
        m["margin_rate"] = 0.10

    if code in FX_USD_SIGN:
        m["usd_sign"] = float(FX_USD_SIGN[code])
    return m


@dataclass
class MasterFICCPanel:
    """Unified 6-Sleeve + 35-Instrument Master FICC Market & Signal Container (CNY base currency)."""

    dates: pd.DatetimeIndex
    sleeve_returns_cny: pd.DataFrame                      # 6 cols: daily net CNY return per sleeve (1x friction, unified shift(1))
    sleeve_returns_2x_cny: pd.DataFrame                   # 6 cols: daily net CNY return per sleeve (2x friction, unified shift(1))
    sleeve_weights_by_inst: dict[SleeveId, pd.DataFrame]  # Per-sleeve target weights over underlying instruments
    instrument_levels: pd.DataFrame                       # 35 cols: YTM (%) for CN/US bonds; native price for Metals/FX
    instrument_returns_cny: pd.DataFrame                  # 35 cols: signed daily CNY-equivalent total return (EXCLUDING roll drag!)
    instrument_carry_cny: pd.DataFrame                    # 35 cols: daily carry/coupon/FX rollover return (CNY-equivalent)
    instrument_meta: dict[str, dict[str, Any]]            # Metadata for all 35 instruments (incl. taxonomy, contract & margin specs)
    champion_ids: dict[SleeveId, str]                     # Active champion strategy_id for each of the 6 sleeves
    macro: pd.DataFrame                                   # Unified China + US + Global macro dashboard panel
    source: str = "federated_live_bridge"
    instrument_roll_drag: pd.DataFrame | None = None      # 35 cols: unsigned futures roll friction <= 0 (apply on |notional|!)
    market_open_mask: pd.DataFrame | None = None          # 35 cols bool: True iff native market observed a real quote on date
    futures_clean_prices: pd.DataFrame | None = None      # Real CFFEX futures clean prices (TS/TF/T/TL) for PM display
    domain_last_real_date: dict[str, str] = field(default_factory=dict)
    degraded_warnings: tuple[str, ...] = field(default_factory=tuple)
    proxy_disclosures: tuple[str, ...] = field(default_factory=tuple)

    def slice_dates(self, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None) -> MasterFICCPanel:
        sl = slice(start, end)
        sub_dates = self.sleeve_returns_cny.loc[sl].index
        return MasterFICCPanel(
            dates=sub_dates,  # type: ignore[arg-type]
            sleeve_returns_cny=self.sleeve_returns_cny.loc[sl].copy(),
            sleeve_returns_2x_cny=self.sleeve_returns_2x_cny.loc[sl].copy(),
            sleeve_weights_by_inst={k: v.loc[sl].copy() for k, v in self.sleeve_weights_by_inst.items()},
            instrument_levels=self.instrument_levels.loc[sl].copy(),
            instrument_returns_cny=self.instrument_returns_cny.loc[sl].copy(),
            instrument_carry_cny=self.instrument_carry_cny.loc[sl].copy(),
            instrument_meta=dict(self.instrument_meta),
            champion_ids=dict(self.champion_ids),
            macro=self.macro.loc[sl].copy(),
            source=self.source,
            instrument_roll_drag=self.instrument_roll_drag.loc[sl].copy() if self.instrument_roll_drag is not None else None,
            market_open_mask=self.market_open_mask.loc[sl].copy() if self.market_open_mask is not None else None,
            futures_clean_prices=self.futures_clean_prices.loc[sl].copy() if self.futures_clean_prices is not None else None,
            domain_last_real_date=dict(self.domain_last_real_date),
            degraded_warnings=self.degraded_warnings,
            proxy_disclosures=self.proxy_disclosures,
        )

    def slice_prefix(self, end_idx: int) -> MasterFICCPanel:
        return MasterFICCPanel(
            dates=self.dates[:end_idx],
            sleeve_returns_cny=self.sleeve_returns_cny.iloc[:end_idx].copy(),
            sleeve_returns_2x_cny=self.sleeve_returns_2x_cny.iloc[:end_idx].copy(),
            sleeve_weights_by_inst={k: v.iloc[:end_idx].copy() for k, v in self.sleeve_weights_by_inst.items()},
            instrument_levels=self.instrument_levels.iloc[:end_idx].copy(),
            instrument_returns_cny=self.instrument_returns_cny.iloc[:end_idx].copy(),
            instrument_carry_cny=self.instrument_carry_cny.iloc[:end_idx].copy(),
            instrument_meta=dict(self.instrument_meta),
            champion_ids=dict(self.champion_ids),
            macro=self.macro.iloc[:end_idx].copy(),
            source=self.source,
            instrument_roll_drag=self.instrument_roll_drag.iloc[:end_idx].copy() if self.instrument_roll_drag is not None else None,
            market_open_mask=self.market_open_mask.iloc[:end_idx].copy() if self.market_open_mask is not None else None,
            futures_clean_prices=self.futures_clean_prices.iloc[:end_idx].copy() if self.futures_clean_prices is not None else None,
            domain_last_real_date=dict(self.domain_last_real_date),
            degraded_warnings=self.degraded_warnings,
            proxy_disclosures=self.proxy_disclosures,
        )


def _bootstrap_seed_file(dst: Path, seed_path: Path) -> None:
    """Copy committed historical seed into local data_cache when running in a fresh cloud sandbox."""
    if not dst.exists() and seed_path.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seed_path, dst)
        logger.info("Bootstrapped cache file from seed: %s -> %s", seed_path, dst)


def _refresh_wind_real_backfill(
    start_date: str,
    end_date: str,
    wind_cache_dir: Path,
    refresh: bool,
) -> tuple[Path | None, Path | None, dict[str, float]]:
    """Fetch/update local Wind EDB real historical curves & optional WSQ live snapshot for stale patching."""
    wind_cache_dir.mkdir(parents=True, exist_ok=True)
    cn_wind_csv = wind_cache_dir / "wind_cn_bond_real_edb.csv"
    gl_wind_csv = wind_cache_dir / "wind_global_real_edb.csv"
    project_root = Path(__file__).resolve().parent.parent.parent
    seed_dir = project_root / "data_seed" / "wind_real_backfill"
    if wind_cache_dir.resolve() == (project_root / "data_cache" / "wind_real_backfill").resolve():
        _bootstrap_seed_file(cn_wind_csv, seed_dir / "wind_cn_bond_real_edb.csv")
        _bootstrap_seed_file(gl_wind_csv, seed_dir / "wind_global_real_edb.csv")
    wsq_patch: dict[str, float] = {}

    if refresh or not cn_wind_csv.exists() or not gl_wind_csv.exists():
        try:
            from src.data.wind_backup import (
                fetch_wind_cn_bond_curves,
                fetch_wind_global_real_edb,
                fetch_wind_realtime_ficc_snapshot,
            )

            # Incremental tail update if historical file already exists, full backfill otherwise
            def _update_edb_csv(path: Path, fetcher) -> None:
                existing = pd.DataFrame()
                fetch_start = start_date
                if path.exists():
                    try:
                        existing = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
                        if len(existing) > 50 and existing.index[0] <= pd.Timestamp(start_date) + pd.Timedelta(days=15):
                            fetch_start = str((existing.index[-1] - pd.Timedelta(days=14)).date())
                    except Exception:
                        existing = pd.DataFrame()
                fresh = fetcher(fetch_start, end_date)
                if not fresh.empty:
                    if not existing.empty:
                        idx_u = existing.index.union(fresh.index).sort_values().unique()
                        merged = pd.DataFrame(index=idx_u, dtype=float)
                        for c in list(dict.fromkeys([*fresh.columns, *existing.columns])):
                            s_f = fresh[c].reindex(idx_u) if c in fresh.columns else pd.Series(np.nan, index=idx_u)
                            s_e = existing[c].reindex(idx_u) if c in existing.columns else pd.Series(np.nan, index=idx_u)
                            merged[c] = s_f.combine_first(s_e)
                        merged.dropna(how="all").to_csv(path)
                    else:
                        fresh.to_csv(path)

            logger.info("Updating real Wind EDB ChinaBond full-curve & Global real-FX/TIPS backfill...")
            _update_edb_csv(cn_wind_csv, fetch_wind_cn_bond_curves)
            _update_edb_csv(gl_wind_csv, fetch_wind_global_real_edb)

            try:
                wsq_patch = fetch_wind_realtime_ficc_snapshot()
                logger.info("Wind WSQ real-time FICC snapshot loaded (%d live quotes).", len(wsq_patch))
            except Exception as wsq_exc:
                logger.warning("Wind WSQ live snapshot unavailable: %s", wsq_exc)
        except Exception as exc:
            logger.warning("Wind EDB real backfill refresh unavailable (reusing existing cache if any): %s", exc)

    return (
        cn_wind_csv if cn_wind_csv.exists() else None,
        gl_wind_csv if gl_wind_csv.exists() else None,
        wsq_patch,
    )


_EXTRACT_CN_BOND_SCRIPT = r'''
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
refresh_live = (len(sys.argv) > 3 and sys.argv[3] == "1")
wind_cn_csv = Path(sys.argv[4]).resolve() if (len(sys.argv) > 4 and sys.argv[4]) else None
end_date_arg = sys.argv[5] if (len(sys.argv) > 5 and sys.argv[5]) else None
wsq_json = sys.argv[6] if (len(sys.argv) > 6 and sys.argv[6]) else "{}"
wsq_quotes = json.loads(wsq_json) if wsq_json else {}

out_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))

from config import SystemConfig
from src.data.instruments import INSTRUMENTS, ALL_INSTRUMENT_CODES, CASH_BOND_CODES, FUTURES_CODES
from src.data.loader import BondMarketPanel, load_bond_market_panel
from src.engine.backtester import enforce_bond_mandate_constraints
from src.engine.bond_pricing import compute_instrument_return_components
from src.rsi.archive import BondFactorZoo, DualNicheBondArchive
from src.strategies.compiler import compile_bond_strategy

cfg = SystemConfig(data_mode="auto", cache_dir=root / "data_cache", output_dir=root / "outputs")
if end_date_arg:
    from dataclasses import replace
    cfg = replace(cfg, splits=replace(cfg.splits, holdout_end=end_date_arg))

panel = load_bond_market_panel(cfg.splits, data_mode="auto", cache_dir=cfg.cache_dir, force_refresh=refresh_live)
if "synthetic" in str(panel.source).lower():
    raise RuntimeError(f"Sibling cn-bond-rsi-quant fell back to synthetic data ({panel.source}); aborting live bridge.")

yields_df = panel.yields.copy()
macro_df_raw = panel.macro.copy()
fpx_df = panel.futures_prices.copy() if panel.futures_prices is not None else pd.DataFrame(index=panel.dates)
derived_cols = list(panel.derived_columns or ())
obs_mask = pd.DataFrame(True, index=yields_df.index, columns=yields_df.columns)
src_tag = str(panel.source)

# Overlay 100% REAL Wind EDB ChinaBond curves (2018-present) eliminating formula proxies & 2026-09-10 seam cliff!
if wind_cn_csv is not None and wind_cn_csv.exists():
    w_df = pd.read_csv(wind_cn_csv, index_col=0, parse_dates=True).sort_index()
    if end_date_arg:
        w_df = w_df.loc[:end_date_arg]
    w_df = w_df[w_df.index.day_of_week < 5]
    if not w_df.empty:
        new_idx = yields_df.index.union(w_df.index).sort_values().unique()
        new_idx = new_idx[new_idx.day_of_week < 5]
        yields_df = yields_df.reindex(new_idx)
        macro_df_raw = macro_df_raw.reindex(new_idx)
        fpx_df = fpx_df.reindex(new_idx)
        obs_mask = pd.DataFrame(False, index=new_idx, columns=yields_df.columns)
        # Preserve raw observation mask from Wind + original panel
        orig_idx_set = set(panel.dates)
        for c in yields_df.columns:
            if c in w_df.columns:
                w_col = pd.to_numeric(w_df[c], errors="coerce").reindex(new_idx)
                # Wind ChinaBond curve is authoritative continuous 2018-present real curve!
                yields_df[c] = w_col.combine_first(yields_df[c])
                obs_mask[c] = w_col.notna() | yields_df.index.isin(orig_idx_set)
            else:
                obs_mask[c] = yields_df.index.isin(orig_idx_set)
        for mc in ("DR007", "R007", "NCD_1Y_AAA", "OMO_7D"):
            if mc in w_df.columns and mc in macro_df_raw.columns:
                macro_df_raw[mc] = pd.to_numeric(w_df[mc], errors="coerce").reindex(new_idx).combine_first(macro_df_raw[mc])
        # Refresh CFFEX futures CTD effective yields from live CGB curves so TS/TF/T/TL never freeze!
        yields_df = yields_df.ffill()
        macro_df_raw = macro_df_raw.ffill()
        yields_df["TS"] = 0.50 * yields_df["CGB_1Y"] + 0.50 * yields_df["CGB_3Y"]
        yields_df["TF"] = yields_df["CGB_5Y"]
        yields_df["T"]  = yields_df["CGB_10Y"]
        yields_df["TL"] = yields_df["CGB_30Y"]
        # Patch latest CFFEX clean prices via Wind WSQ if available on last date
        if wsq_quotes and len(new_idx) > 0:
            last_dt = new_idx[-1]
            for fc in ("TS", "TF", "T", "TL"):
                if fc in wsq_quotes and float(wsq_quotes[fc]) > 0:
                    fpx_df.loc[last_dt, fc] = float(wsq_quotes[fc])
                    obs_mask.loc[last_dt, fc] = True
            if "CSI300" in wsq_quotes and "CSI300" in macro_df_raw.columns:
                macro_df_raw.loc[last_dt, "CSI300"] = float(wsq_quotes["CSI300"])
        fpx_df = fpx_df.ffill()
        # Clear resolved proxy tags (keep only genuinely missing historical prefix if any, e.g. BANK_T2 pre-2018-12)
        resolved = set(w_df.columns)
        derived_cols = [d for d in derived_cols if d.split("(")[0] not in resolved]
        src_tag = f"{src_tag}+wind_real_edb"

# Drop leading rows before core curves exist
valid_cn = yields_df["CGB_10Y"].notna() & macro_df_raw["DR007"].notna()
yields_df = yields_df.loc[valid_cn].ffill()
macro_df_raw = macro_df_raw.loc[valid_cn].ffill()
fpx_df = fpx_df.reindex(yields_df.index).ffill()
obs_mask = obs_mask.reindex(yields_df.index).fillna(False)

enriched_panel = BondMarketPanel(
    yields=yields_df,
    futures_prices=fpx_df,
    macro=macro_df_raw,
    availability_mask=yields_df.notna(),
    source=src_tag,
    derived_columns=tuple(derived_cols),
)

mem_dir = cfg.output_dir / "memory"
zoo = BondFactorZoo.load(mem_dir)
arc = DualNicheBondArchive.load(mem_dir)
f_callables = zoo.active_callables(top_k=6)

comp = compute_instrument_return_components(enriched_panel, risk=cfg.risk)
# Separate unsigned futures roll drag (<= 0) so short CFFEX futures NEVER earn positive roll friction!
td = cfg.risk.trading_days_per_year
fut_roll_daily = -(cfg.risk.futures_annual_roll_drag_bps / 10_000.0) / td
roll_drag = pd.DataFrame(0.0, index=enriched_panel.dates, columns=list(ALL_INSTRUMENT_CODES))
inst_ret = comp.total_return.copy().fillna(0.0)
inst_carry = (comp.carry + comp.rolldown).copy().fillna(0.0)
for fc in FUTURES_CODES:
    if fc in inst_ret.columns:
        # Remove baked negative roll drag from signed total_return & carry; put it in unsigned roll_drag
        inst_ret[fc] = (inst_ret[fc] - fut_roll_daily).clip(-0.08, 0.08)
        inst_carry[fc] = inst_carry[fc] - fut_roll_daily
        roll_drag[fc] = fut_roll_daily
        if len(roll_drag) > 0:
            roll_drag.iloc[0, roll_drag.columns.get_loc(fc)] = 0.0

champ_ids = {}
for sleeve_key, desk in (("cn_bond_pm", "long_only_allocation"), ("cn_bond_rv", "relative_value_ls")):
    champ = arc.champion_for_desk(desk)
    if champ is None:
        raise RuntimeError(f"No champion found in cn-bond-rsi-quant for {desk}")
    champ_ids[sleeve_key] = champ.spec.strategy_id
    compiled = compile_bond_strategy(champ.spec, factor_callables=f_callables)
    raw_w = compiled.generate_weights(enriched_panel)
    clean_w = enforce_bond_mandate_constraints(raw_w, enriched_panel, risk=cfg.risk, desk_niche=desk)
    clean_w.to_csv(out_dir / f"weights_{sleeve_key}.csv")

yields_df.to_csv(out_dir / "cn_bond_yields.csv")
fpx_df.to_csv(out_dir / "cn_bond_futures_prices.csv")
inst_ret.to_csv(out_dir / "cn_bond_inst_ret.csv")
inst_carry.to_csv(out_dir / "cn_bond_inst_carry.csv")
roll_drag.to_csv(out_dir / "cn_bond_roll_drag.csv")
obs_mask.astype(int).to_csv(out_dir / "cn_bond_obs_mask.csv")

macro_df = macro_df_raw.copy()
macro_df["CGB_10Y"] = yields_df["CGB_10Y"]
macro_df["CGB_30Y"] = yields_df["CGB_30Y"]
macro_df["CDB_10Y"] = yields_df["CDB_10Y"]
macro_df["BANK_T2_AAA_5Y"] = yields_df["BANK_T2_AAA_5Y"]
macro_df["CN_FUNDING_TIER_BP"] = (macro_df_raw["R007"] - macro_df_raw["DR007"]) * 100.0
# Drop any duplicate US_2Y/US_10Y/US_30Y columns so native US Treasury loader is single source of truth
for dup_c in ("US_2Y", "US_5Y", "US_10Y", "US_30Y", "US_3M"):
    if dup_c in macro_df.columns:
        macro_df = macro_df.drop(columns=[dup_c])
macro_df.to_csv(out_dir / "cn_bond_macro.csv")

last_real_dates = {}
for c in obs_mask.columns:
    valid_d = obs_mask.index[obs_mask[c].astype(bool)]
    last_real_dates[c] = str(valid_d[-1].date()) if len(valid_d) else ""

meta = {}
for inst in INSTRUMENTS:
    meta[inst.code] = {
        "code": inst.code,
        "cn_name": inst.cn_name,
        "domain": "cn_bond",
        "asset_class": inst.asset_class,
        "level_unit": "YTM(%)",
        "mod_duration": float(inst.mod_duration),
        "convexity": float(inst.convexity),
        "one_way_cost_bps": float(inst.bid_ask_bp * inst.mod_duration),
        "yield_bid_ask_bp": float(inst.bid_ask_bp),
        "is_futures": bool(inst.is_futures),
        "is_fx": False,
        "is_onshore_cny": True,
        "contract_notional_cny": float(inst.contract_notional_cny) if inst.is_futures else 0.0,
        "unit_desc": f"中金所 {inst.contract_notional_cny/1e4:.0f}万/手" if inst.is_futures else "银行间现券(万元面值)",
    }
(out_dir / "cn_bond_meta.json").write_text(
    json.dumps({
        "champions": champ_ids,
        "source": src_tag,
        "derived_columns": derived_cols,
        "last_date": str(yields_df.index[-1].date()) if len(yields_df) else "",
        "last_real_dates": last_real_dates,
        "instruments": meta,
    }, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print("CN_BOND_BRIDGE_OK")
'''

_EXTRACT_GLOBAL_FICC_SCRIPT = r'''
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
refresh_live = (len(sys.argv) > 3 and sys.argv[3] == "1")
wind_gl_csv = Path(sys.argv[4]).resolve() if (len(sys.argv) > 4 and sys.argv[4]) else None
end_date_arg = sys.argv[5] if (len(sys.argv) > 5 and sys.argv[5]) else None
wsq_json = sys.argv[6] if (len(sys.argv) > 6 and sys.argv[6]) else "{}"
wsq_quotes = json.loads(wsq_json) if wsq_json else {}

out_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))

from config import SystemConfig
from src.data.instruments import INSTRUMENTS
from src.data.loader import FICCMarketPanel, load_ficc_market_panel
from src.engine.backtester import enforce_ficc_track_constraints
from src.engine.ficc_pricing import compute_ficc_parity_metrics, compute_ficc_return_components
from src.rsi.archive import FICCFactorZoo, ThreeTrackFICCArchive
from src.strategies.compiler import compile_ficc_strategy

cfg = SystemConfig(data_mode="auto", cache_dir=root / "data_cache", output_dir=root / "outputs")
if end_date_arg:
    from dataclasses import replace
    cfg = replace(cfg, splits=replace(cfg.splits, holdout_end=end_date_arg))

panel = load_ficc_market_panel(cfg.splits, risk=cfg.risk, data_mode="auto", cache_dir=cfg.cache_dir, force_refresh=refresh_live)
if "synthetic" in str(panel.source).lower():
    raise RuntimeError(f"Sibling global-ficc-rsi-quant fell back to synthetic data ({panel.source}); aborting live bridge.")

px_df = panel.prices.copy()
m_df = panel.macro.copy()
derived_cols = list(panel.derived_columns or ())
src_tag = str(panel.source)

# Track real non-stale observation mask BEFORE any ffill patching!
# On liquid prices, identical consecutive closes on weekdays flag potential staleness on tail dates
obs_mask = pd.DataFrame(True, index=px_df.index, columns=px_df.columns)
for c in px_df.columns:
    # Detect unchanged stale tail rows where price stayed bit-identical while other assets moved
    same_prev = px_df[c].eq(px_df[c].shift(1))
    obs_mask[c] = ~same_prev
    if len(obs_mask) > 0:
        obs_mask.iloc[0, obs_mask.columns.get_loc(c)] = True

# Overlay 100% REAL Wind EDB USDCNH (M0290205), USDCNY (M0067855), real 10Y TIPS (G0005428), DXY!
if wind_gl_csv is not None and wind_gl_csv.exists():
    w_df = pd.read_csv(wind_gl_csv, index_col=0, parse_dates=True).sort_index()
    if end_date_arg:
        w_df = w_df.loc[:end_date_arg]
    w_df = w_df[w_df.index.day_of_week < 5]
    if not w_df.empty:
        new_idx = px_df.index.union(w_df.index).sort_values().unique()
        new_idx = new_idx[new_idx.day_of_week < 5]
        px_df = px_df.reindex(new_idx)
        m_df = m_df.reindex(new_idx)
        obs_mask = obs_mask.reindex(new_idx).fillna(False)

        orig_cnh_obs = obs_mask["USDCNH"].copy() if "USDCNH" in obs_mask.columns else pd.Series(False, index=new_idx)

        def _bounded_wind_overlay(col_name: str, target_s: pd.Series) -> tuple[pd.Series, pd.Series, pd.Timestamp | None]:
            s_raw = pd.to_numeric(w_df[col_name], errors="coerce").reindex(new_idx)
            last_valid = s_raw.last_valid_index()
            if last_valid is None:
                return target_s, pd.Series(False, index=new_idx, dtype=bool), None
            # Only fill short internal holiday gaps strictly <= last real Wind date; NEVER overwrite newer live cloud bars!
            s_bounded = s_raw.ffill(limit=5).where(new_idx <= last_valid)
            return s_bounded.combine_first(target_s), s_raw.notna(), pd.Timestamp(last_valid)

        if "USDCNH" in w_df.columns:
            px_df["USDCNH"], cnh_mask, cnh_last = _bounded_wind_overlay("USDCNH", px_df["USDCNH"])
            obs_mask["USDCNH"] = cnh_mask | ((new_idx > cnh_last) & orig_cnh_obs) if cnh_last is not None else orig_cnh_obs
        if "USDCNY" in w_df.columns:
            px_df["USDCNY"], cny_mask, _ = _bounded_wind_overlay("USDCNY", px_df["USDCNY"])
            obs_mask["USDCNY"] = obs_mask["USDCNY"] | cny_mask
        if "US_REAL_10Y" in w_df.columns:
            m_df["US_REAL_10Y"], _, _ = _bounded_wind_overlay("US_REAL_10Y", m_df["US_REAL_10Y"])
        if "DXY" in w_df.columns:
            m_df["DXY"], _, _ = _bounded_wind_overlay("DXY", m_df["DXY"])

        resolved = set(w_df.columns)
        derived_cols = [d for d in derived_cols if d.split("(")[0] not in resolved]
        src_tag = f"{src_tag}+wind_real_edb"

# Patch latest weekday with live Wind WSQ quotes so SHFE_AU / SHFE_AG / COMEX / FX stay synchronous & fresh!
if wsq_quotes and len(px_df.index) > 0:
    patch_dt = pd.Timestamp(end_date_arg) if end_date_arg else px_df.index[-1]
    if patch_dt.day_of_week < 5:
        if patch_dt not in px_df.index:
            px_df = px_df.reindex(px_df.index.union(pd.DatetimeIndex([patch_dt])).sort_values())
            m_df = m_df.reindex(px_df.index)
            obs_mask = obs_mask.reindex(px_df.index).fillna(False)
        for k in px_df.columns:
            if k in wsq_quotes and float(wsq_quotes[k]) > 0.0:
                px_df.loc[patch_dt, k] = float(wsq_quotes[k])
                obs_mask.loc[patch_dt, k] = True
        for mk in ("DXY", "VIX", "COPPER"):
            if mk in wsq_quotes and mk in m_df.columns and float(wsq_quotes[mk]) > 0.0:
                m_df.loc[patch_dt, mk] = float(wsq_quotes[mk])
        src_tag = f"{src_tag}+wind_wsq"

px_df = px_df.sort_index().ffill()
m_df = m_df.sort_index().ffill()
obs_mask = obs_mask.reindex(px_df.index).fillna(False)

enriched_panel = FICCMarketPanel(
    prices=px_df,
    macro=m_df,
    availability_mask=px_df.notna() & (px_df > 0.0),
    source=src_tag,
    derived_columns=tuple(derived_cols),
)

mem_dir = cfg.output_dir / "memory"
zoo = FICCFactorZoo.load(mem_dir)
arc = ThreeTrackFICCArchive.load(mem_dir)
f_callables = zoo.active_callables(top_k=6)

comp = compute_ficc_return_components(enriched_panel, risk=cfg.risk)
# Export native spot_return, carry_rollover, and unsigned futures_roll_drag SEPARATELY (zero FX round-trip corruption!)
comp.spot_return.fillna(0.0).to_csv(out_dir / "global_ficc_spot_ret.csv")
comp.carry_rollover.fillna(0.0).to_csv(out_dir / "global_ficc_inst_carry.csv")
comp.futures_roll_drag.fillna(0.0).to_csv(out_dir / "global_ficc_roll_drag.csv")
obs_mask.astype(int).to_csv(out_dir / "global_ficc_obs_mask.csv")

champ_ids = {}
for track in ("gold", "silver", "fx"):
    champ = arc.champion_for_track(track)
    if champ is None:
        raise RuntimeError(f"No champion found in global-ficc-rsi-quant for {track}")
    champ_ids[track] = champ.spec.strategy_id
    compiled = compile_ficc_strategy(champ.spec, factor_callables=f_callables)
    raw_w = compiled.generate_weights(enriched_panel)
    clean_w = enforce_ficc_track_constraints(raw_w, enriched_panel, risk=cfg.risk, track=track)
    clean_w.to_csv(out_dir / f"weights_{track}.csv")

px_df.to_csv(out_dir / "global_ficc_prices.csv")

# Cross-timezone causal parity metrics:
# Historically, China SHFE closes at 15:00 CST while NY COMEX closes 15h later (06:00 CST T+1).
# Use T-1 COMEX close vs T SHFE close for historical bars to avoid 15h lookahead; on the latest live-WSQ
# synchronous bar (if patched), both quotes are contemporaneous!
par_sync = compute_ficc_parity_metrics(enriched_panel, cfg.risk)
au_par_causal = (px_df["XAU_USD"].shift(1).fillna(px_df["XAU_USD"]) * px_df["USDCNY"]) / cfg.risk.troy_oz_grams
ag_par_causal = (px_df["XAG_USD"].shift(1).fillna(px_df["XAG_USD"]) * px_df["USDCNY"] / cfg.risk.troy_oz_grams) * 1000.0 * (1.0 + cfg.risk.china_silver_vat_rate)
par_df = par_sync.copy()
if len(par_df) > 1:
    # Causal lagged NY close for historical rows; keep contemporaneous on last bar only if WSQ live-synced both legs
    last_synced = ("SHFE_AU" in wsq_quotes) and ("XAU_USD" in wsq_quotes)
    end_slice = -1 if last_synced else len(par_df)
    par_df.iloc[:end_slice, par_df.columns.get_loc("AU_PREMIUM_CNY_G")] = (px_df["SHFE_AU"] - au_par_causal).iloc[:end_slice]
    par_df.iloc[:end_slice, par_df.columns.get_loc("AU_PREMIUM_BPS")] = (((px_df["SHFE_AU"] / au_par_causal.clip(lower=1e-6)) - 1.0) * 10_000.0).iloc[:end_slice]
    par_df.iloc[:end_slice, par_df.columns.get_loc("AG_PREMIUM_BPS")] = (((px_df["SHFE_AG"] / ag_par_causal.clip(lower=1e-6)) - 1.0) * 10_000.0).iloc[:end_slice]

macro_df = m_df.copy()
macro_df["USDCNY"] = px_df["USDCNY"]
macro_df["USDCNH"] = px_df["USDCNH"]
macro_df["XAU_USD"] = px_df["XAU_USD"]
macro_df["SHFE_AU"] = px_df["SHFE_AU"]
macro_df["XAG_USD"] = px_df["XAG_USD"]
macro_df["SHFE_AG"] = px_df["SHFE_AG"]
for c in ("AU_PREMIUM_BPS", "AU_PREMIUM_CNY_G", "AG_PREMIUM_BPS", "GSR", "CNH_CNY_BASIS_BPS", "US_CN_3M_DIFF_BPS"):
    macro_df[c] = par_df[c]
macro_df.to_csv(out_dir / "global_ficc_macro.csv")

last_real_dates = {}
for c in obs_mask.columns:
    valid_d = obs_mask.index[obs_mask[c].astype(bool)]
    last_real_dates[c] = str(valid_d[-1].date()) if len(valid_d) else ""

meta = {}
for inst in INSTRUMENTS:
    meta[inst.code] = {
        "code": inst.code,
        "cn_name": inst.cn_name,
        "domain": inst.track,
        "asset_class": inst.category,
        "level_unit": "CNY" if inst.is_onshore_cny else ("FX" if inst.is_fx else "USD"),
        "mod_duration": 0.0,
        "convexity": 0.0,
        "one_way_cost_bps": float(inst.one_way_cost_bps),
        "yield_bid_ask_bp": 0.0,
        "is_futures": not inst.is_fx,
        "is_fx": bool(inst.is_fx),
        "is_onshore_cny": bool(inst.is_onshore_cny),
        "contract_notional_usd": float(inst.contract_notional_approx_usd),
        "unit_desc": inst.contract_unit_desc,
    }
(out_dir / "global_ficc_meta.json").write_text(
    json.dumps({
        "champions": champ_ids,
        "source": src_tag,
        "derived_columns": derived_cols,
        "last_date": str(px_df.index[-1].date()) if len(px_df) else "",
        "last_real_dates": last_real_dates,
        "instruments": meta,
    }, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print("GLOBAL_FICC_BRIDGE_OK")
'''


def _run_extractor(
    project_root: Path,
    script: str,
    out_dir: Path,
    label: str,
    refresh_live: bool = True,
    wind_csv: Path | None = None,
    end_date: str | None = None,
    wsq_quotes: dict[str, float] | None = None,
) -> None:
    py_bin = project_root / ".venv" / "bin" / "python"
    if not py_bin.exists():
        # In cloud / single-venv workspaces (e.g. Remote Agents), reuse the active Python interpreter
        py_bin = Path(sys.executable)
        logger.info("Sibling .venv not found for %s; using active Python interpreter: %s", label, py_bin)
    args = [
        str(py_bin), "-c", script,
        str(project_root),
        str(out_dir),
        "1" if refresh_live else "0",
        str(wind_csv) if wind_csv is not None else "",
        str(end_date or ""),
        json.dumps(wsq_quotes or {}, ensure_ascii=False),
    ]
    proc = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0 or "BRIDGE_OK" not in proc.stdout:
        raise RuntimeError(
            f"{label} extractor failed (rc={proc.returncode}, ok={'BRIDGE_OK' in proc.stdout}): "
            f"STDERR={proc.stderr[-1000:]!r} STDOUT={proc.stdout[-500:]!r}"
        )


def translate_global_returns_to_cny(
    spot_ret: pd.DataFrame,
    carry_df: pd.DataFrame,
    roll_drag_df: pd.DataFrame,
    usdcny_ret: pd.Series,
    gl_meta_instruments: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert Global FICC instrument returns, carry, and roll drag to EXACT CNY base currency.

    - Onshore CNY (`SHFE_AU`, `SHFE_AG`): native CNY `spot_ret` directly (ZERO FX round-trip!).
    - `USDCNY` / `USDCNH`: native CNY `spot_ret + carry` (NO quadratic `*(1+e)` distortion!).
    - `USD/XXX` G10 pairs (`USDJPY`, `USDCAD`, `USDCHF`): exact USD return `(1 - 1/(1 + spot_ret)) + carry`,
      then translated to CNY via `*(1 + usdcny_ret)`.
    - `XXX/USD` pairs & USD futures (`EURUSD`, `GBPUSD`, `AUDUSD`, `XAU_USD`, `XAG_USD`):
      `(spot_ret + carry) * (1 + usdcny_ret)`.
    - Unsigned `roll_drag` (`<= 0`) stays separated and is FX-translated ONLY for USD-settled futures.
    """
    idx = spot_ret.index
    fx_mult = (1.0 + usdcny_ret.reindex(idx).fillna(0.0)).astype(float)

    ret_cny = pd.DataFrame(0.0, index=idx, columns=spot_ret.columns, dtype=float)
    car_cny = pd.DataFrame(0.0, index=idx, columns=spot_ret.columns, dtype=float)
    roll_cny = pd.DataFrame(0.0, index=idx, columns=spot_ret.columns, dtype=float)

    for code in spot_ret.columns:
        m = gl_meta_instruments.get(str(code), {})
        s_r = spot_ret[code].fillna(0.0).astype(float)
        c_r = carry_df[code].reindex(idx).fillna(0.0).astype(float) if code in carry_df.columns else pd.Series(0.0, index=idx)
        rd_r = roll_drag_df[code].reindex(idx).fillna(0.0).astype(float) if code in roll_drag_df.columns else pd.Series(0.0, index=idx)

        if bool(m.get("is_onshore_cny", False)) or code in ("SHFE_AU", "SHFE_AG"):
            # Pure CNY-denominated onshore futures: zero FX conversion!
            ret_cny[code] = s_r
            car_cny[code] = c_r
            roll_cny[code] = rd_r
        elif code in ("USDCNY", "USDCNH"):
            # Already quoted in CNY per USD -> native CNY return on USD notional
            ret_cny[code] = s_r + c_r
            car_cny[code] = c_r
            roll_cny[code] = 0.0
        elif code in ("USDJPY", "USDCAD", "USDCHF"):
            # USD-base FX pair: exact USD PnL per 1 USD notional = (FX_t - FX_{t-1}) / FX_t = 1 - 1/(1 + spot_ret)
            usd_spot = 1.0 - (1.0 / (1.0 + s_r).clip(lower=0.5))
            ret_cny[code] = (usd_spot + c_r) * fx_mult
            car_cny[code] = c_r * fx_mult
            roll_cny[code] = 0.0
        else:
            # USD-settled offshore futures (XAU_USD, XAG_USD) & XXX/USD FX (EURUSD, GBPUSD, AUDUSD)
            ret_cny[code] = (s_r + c_r) * fx_mult
            car_cny[code] = c_r * fx_mult
            roll_cny[code] = rd_r * fx_mult

    return ret_cny, car_cny, roll_cny


def _simulate_sleeve_cny_from_weights(
    clean_w: pd.DataFrame,
    inst_ret_cny: pd.DataFrame,
    inst_roll_drag: pd.DataFrame,
    inst_meta: dict[str, dict[str, Any]],
    dr007_series: pd.Series,
    r007_series: pd.Series,
    is_cash_bond_sleeve: bool,
    cost_multiplier: float = 1.0,
) -> pd.Series:
    """Reconstruct unified causal shift(1) CNY sleeve return from exact instrument returns & unsigned roll drag."""
    idx = clean_w.index
    cols = [c for c in clean_w.columns if c in inst_ret_cny.columns]
    if not cols:
        return pd.Series(0.0, index=idx, dtype=float)

    w_exec = clean_w[cols].fillna(0.0).shift(1).fillna(0.0)
    dw = w_exec.diff().fillna(w_exec.abs()).abs()

    r_mat = inst_ret_cny[cols].reindex(idx).fillna(0.0)
    rd_mat = inst_roll_drag[cols].reindex(idx).fillna(0.0)

    # Signed MTM + unsigned roll drag (always <= 0 regardless of long/short!)
    gross_r = (w_exec * r_mat).sum(axis=1) + (w_exec.abs() * rd_mat).sum(axis=1)

    cost_vec = pd.Series({c: (float(inst_meta.get(c, {}).get("one_way_cost_bps", 2.0)) * float(cost_multiplier)) / 10_000.0 for c in cols})
    tx_cost = (dw.mul(cost_vec, axis=1)).sum(axis=1)

    funding_r = pd.Series(0.0, index=idx, dtype=float)
    if is_cash_bond_sleeve:
        dt_days = pd.DatetimeIndex(idx).to_series().diff().dt.days.fillna(1.0).clip(lower=1.0, upper=10.0)
        yf_s = pd.Series(dt_days.to_numpy(dtype=float) / 365.0, index=idx)
        dr_lag = (dr007_series.reindex(idx).ffill().fillna(1.80).shift(1).fillna(1.80) / 100.0) * yf_s
        r7_lag = (r007_series.reindex(idx).ffill().fillna(1.95).shift(1).fillna(1.95) / 100.0) * yf_s
        cash_cols = [c for c in cols if not bool(inst_meta.get(c, {}).get("is_futures", False))]
        if cash_cols:
            cash_long = w_exec[cash_cols].clip(lower=0.0).sum(axis=1)
            cash_short = (-w_exec[cash_cols].clip(upper=0.0)).sum(axis=1)
            borrowed_repo = (cash_long - 1.0).clip(lower=0.0)
            idle_cash = (1.0 - cash_long).clip(lower=0.0)
            funding_r = idle_cash * dr_lag - borrowed_repo * r7_lag - cash_short * (0.005 * yf_s)

    return (gross_r + funding_r - tx_cost).clip(-0.15, 0.15).fillna(0.0)


def load_federated_master_panel(
    cn_bond_root: Path,
    global_ficc_root: Path,
    splits: MasterSplitConfig,
    risk: MasterRiskConfig,
    bridge_cache_dir: Path,
    mem_dir: Path | None = None,
    anti_cheat: MasterAntiCheatConfig | None = None,
    refresh_bridge: bool = True,
    refresh_ust: bool = True,
    evolve_ust: bool = False,
    ust_generations: int = 3,
    seed: int = 42,
    allow_stale: bool = False,
) -> MasterFICCPanel:
    """Extract & strictly causally align all 6 FICC sleeves and 35 instruments into a CNY-base Master Panel."""
    bridge_cache_dir.mkdir(parents=True, exist_ok=True)
    mem_path = mem_dir or (bridge_cache_dir.parent.parent / "outputs" / "memory")
    ac = anti_cheat or MasterAntiCheatConfig()

    cn_meta_path = bridge_cache_dir / "cn_bond_meta.json"
    gl_meta_path = bridge_cache_dir / "global_ficc_meta.json"
    wind_cache_dir = bridge_cache_dir.parent / "wind_real_backfill"

    # Step 1: Refresh real Wind EDB backfill (all 15 ChinaBond curves + real USDCNH + real 10Y TIPS) & live WSQ
    cn_wind_csv, gl_wind_csv, wsq_quotes = _refresh_wind_real_backfill(
        start_date=splits.start_date,
        end_date=splits.holdout_end,
        wind_cache_dir=wind_cache_dir,
        refresh=refresh_bridge,
    )

    if refresh_bridge or not (cn_meta_path.exists() and gl_meta_path.exists()):
        logger.info("Extracting live signals & positions from sibling `cn-bond-rsi-quant` (refresh=%s)...", refresh_bridge)
        _run_extractor(
            cn_bond_root, _EXTRACT_CN_BOND_SCRIPT, bridge_cache_dir, "cn-bond-rsi-quant",
            refresh_live=refresh_bridge, wind_csv=cn_wind_csv, end_date=splits.holdout_end, wsq_quotes=wsq_quotes,
        )
        logger.info("Extracting live signals & positions from sibling `global-ficc-rsi-quant` (refresh=%s)...", refresh_bridge)
        _run_extractor(
            global_ficc_root, _EXTRACT_GLOBAL_FICC_SCRIPT, bridge_cache_dir, "global-ficc-rsi-quant",
            refresh_live=refresh_bridge, wind_csv=gl_wind_csv, end_date=splits.holdout_end, wsq_quotes=wsq_quotes,
        )

    cn_meta = json.loads(cn_meta_path.read_text(encoding="utf-8"))
    gl_meta = json.loads(gl_meta_path.read_text(encoding="utf-8"))

    for lbl, src_val in (("cn-bond-rsi-quant", cn_meta.get("source", "")), ("global-ficc-rsi-quant", gl_meta.get("source", ""))):
        if "synthetic" in str(src_val).lower():
            raise RuntimeError(f"Refusing to run real Shadow Portfolio on synthetic source from {lbl}: {src_val}")

    cn_y = pd.read_csv(bridge_cache_dir / "cn_bond_yields.csv", index_col=0, parse_dates=True)
    cn_fpx_p = bridge_cache_dir / "cn_bond_futures_prices.csv"
    cn_fpx = pd.read_csv(cn_fpx_p, index_col=0, parse_dates=True) if cn_fpx_p.exists() else pd.DataFrame(index=cn_y.index)
    cn_ir = pd.read_csv(bridge_cache_dir / "cn_bond_inst_ret.csv", index_col=0, parse_dates=True)
    cn_ic = pd.read_csv(bridge_cache_dir / "cn_bond_inst_carry.csv", index_col=0, parse_dates=True)
    cn_rd_p = bridge_cache_dir / "cn_bond_roll_drag.csv"
    cn_rd = pd.read_csv(cn_rd_p, index_col=0, parse_dates=True) if cn_rd_p.exists() else pd.DataFrame(0.0, index=cn_ir.index, columns=cn_ir.columns)
    cn_obs_p = bridge_cache_dir / "cn_bond_obs_mask.csv"
    cn_obs = pd.read_csv(cn_obs_p, index_col=0, parse_dates=True).astype(bool) if cn_obs_p.exists() else pd.DataFrame(True, index=cn_y.index, columns=cn_y.columns)
    cn_m = pd.read_csv(bridge_cache_dir / "cn_bond_macro.csv", index_col=0, parse_dates=True)

    gl_p = pd.read_csv(bridge_cache_dir / "global_ficc_prices.csv", index_col=0, parse_dates=True)
    gl_spot_p = bridge_cache_dir / "global_ficc_spot_ret.csv"
    if gl_spot_p.exists():
        gl_spot = pd.read_csv(gl_spot_p, index_col=0, parse_dates=True)
    else:
        gl_spot = gl_p.pct_change(fill_method=None).fillna(0.0).clip(-0.20, 0.20)
    gl_ic = pd.read_csv(bridge_cache_dir / "global_ficc_inst_carry.csv", index_col=0, parse_dates=True)
    gl_rd_p = bridge_cache_dir / "global_ficc_roll_drag.csv"
    gl_rd = pd.read_csv(gl_rd_p, index_col=0, parse_dates=True) if gl_rd_p.exists() else pd.DataFrame(0.0, index=gl_spot.index, columns=gl_spot.columns)
    gl_obs_p = bridge_cache_dir / "global_ficc_obs_mask.csv"
    gl_obs = pd.read_csv(gl_obs_p, index_col=0, parse_dates=True).astype(bool) if gl_obs_p.exists() else pd.DataFrame(True, index=gl_p.index, columns=gl_p.columns)
    gl_m = pd.read_csv(bridge_cache_dir / "global_ficc_macro.csv", index_col=0, parse_dates=True)

    # --- Native US Treasury (美债) Curve + Layer-1 RSI Integration ---
    logger.info("Loading live US Treasury curve (2Y/5Y/10Y/30Y + 3M T-Bill)...")
    ust_df, ust_src = load_us_treasury_curve(
        start_date=splits.start_date,
        end_date=splits.holdout_end,
        cache_dir=bridge_cache_dir.parent,
        refresh=refresh_ust,
    )
    # Build external_macro prioritizing fresh gl_m (which already has real Wind EDB US_REAL_10Y & VIX!)
    ext_macro = pd.concat([gl_m, cn_m], axis=1)
    ext_macro = ext_macro.loc[:, ~ext_macro.columns.duplicated()]
    ust_panel = build_ust_market_panel(ust_df, external_macro=ext_macro, source=ust_src)

    saved_ust = None if evolve_ust else load_saved_ust_champion(mem_path)
    if saved_ust is None:
        logger.info("Running Layer-1 US Treasury RSI (strictly <= %s)...", splits.wf_end)
        ust_champ, ust_w_clean, ust_r1_usd, ust_r2_usd = run_us_treasury_rsi(
            panel=ust_panel, splits=splits, anti_cheat=ac, mem_dir=mem_path,
            generations=ust_generations, candidates_per_gen=3, seed=seed,
        )
    else:
        ust_champ = saved_ust
        comp_u = CompiledUSTStrategy(ust_champ.spec)
        raw_u = comp_u.generate_weights(ust_panel)
        t1_u = simulate_ust_strategy(raw_u, ust_panel, cost_multiplier=1.0)
        t2_u = simulate_ust_strategy(raw_u, ust_panel, cost_multiplier=2.0)
        ust_w_clean, ust_r1_usd, ust_r2_usd = t1_u.clean_weights, t1_u.net_returns, t2_u.net_returns

    ust_comp = compute_ust_return_components(ust_panel, trading_days=risk.trading_days_per_year)
    ust_ir_usd = ust_comp.gross_excess_return.fillna(0.0)
    ust_ic_usd = (ust_comp.carry + ust_comp.rolldown).fillna(0.0)
    ust_rd_usd = ust_comp.roll_drag.fillna(0.0)
    ust_obs = (
        ust_panel.raw_observed_mask[list(UST_CODES)].astype(bool)
        if (ust_panel.raw_observed_mask is not None and all(c in ust_panel.raw_observed_mask.columns for c in UST_CODES))
        else pd.DataFrame(True, index=ust_panel.dates, columns=list(UST_CODES))
    )

    # Unified weekday-only trading calendar (strictly excludes weekend make-up days so CME/FX never trade on Sunday!)
    u_idx = cn_y.index.union(gl_p.index).union(ust_panel.dates).sort_values().unique()
    u_idx = u_idx[(u_idx.day_of_week < 5) & (u_idx >= pd.Timestamp(splits.start_date)) & (u_idx <= pd.Timestamp(splits.holdout_end))]

    # Align FX rate for exact CNY translation
    usdcny = gl_p["USDCNY"].reindex(u_idx).ffill()
    usdcny_ret = usdcny.pct_change(fill_method=None).fillna(0.0).clip(-0.05, 0.05)

    # Exact CNY returns, carry, and separate unsigned roll drag across ALL 35 instruments
    gl_ret_cny, gl_car_cny, gl_rd_cny = translate_global_returns_to_cny(
        spot_ret=gl_spot.reindex(u_idx).fillna(0.0),
        carry_df=gl_ic.reindex(u_idx).fillna(0.0),
        roll_drag_df=gl_rd.reindex(u_idx).fillna(0.0),
        usdcny_ret=usdcny_ret,
        gl_meta_instruments=gl_meta["instruments"],
    )

    inst_ret = pd.concat([
        cn_ir.reindex(u_idx).fillna(0.0),
        ust_ir_usd.reindex(u_idx).fillna(0.0).mul(1.0 + usdcny_ret, axis=0),
        gl_ret_cny,
    ], axis=1)
    inst_carry = pd.concat([
        cn_ic.reindex(u_idx).fillna(0.0),
        ust_ic_usd.reindex(u_idx).fillna(0.0).mul(1.0 + usdcny_ret, axis=0),
        gl_car_cny,
    ], axis=1)
    inst_roll_drag = pd.concat([
        cn_rd.reindex(u_idx).fillna(0.0),
        ust_rd_usd.reindex(u_idx).fillna(0.0).mul(1.0 + usdcny_ret, axis=0),
        gl_rd_cny,
    ], axis=1)

    levels = pd.concat([
        cn_y.reindex(u_idx).ffill(),
        ust_panel.yields.reindex(u_idx).ffill(),
        gl_p.reindex(u_idx).ffill(),
    ], axis=1)

    market_open = pd.concat([
        cn_obs.reindex(u_idx).fillna(False).astype(bool),
        ust_obs.reindex(u_idx).fillna(False).astype(bool),
        gl_obs.reindex(u_idx).fillna(False).astype(bool),
    ], axis=1)

    # Build enriched metadata across all 35 instruments BEFORE reconstructing sleeve returns
    all_meta: dict[str, dict[str, Any]] = {}
    for src_meta in (cn_meta["instruments"], gl_meta["instruments"]):
        for code, m in src_meta.items():
            tax = classify_instrument_taxonomy(code, str(m.get("domain", "")), str(m.get("asset_class", "")), bool(m.get("is_futures", False)))
            all_meta[code] = _enrich_meta_specs(code, {**m, **tax})

    for inst in UST_INSTRUMENTS:
        tax = classify_instrument_taxonomy(inst.code, "us_treasury", "us_treasury", True)
        all_meta[inst.code] = _enrich_meta_specs(inst.code, {
            "code": inst.code,
            "cn_name": inst.cn_name,
            "domain": "us_treasury",
            "asset_class": "us_treasury",
            "level_unit": "YTM(%)",
            "mod_duration": float(inst.mod_duration),
            "convexity": float(inst.convexity),
            "one_way_cost_bps": float(inst.one_way_cost_bps),
            "yield_bid_ask_bp": float(inst.yield_bid_ask_bp),
            "is_futures": True,
            "is_fx": False,
            "is_onshore_cny": False,
            "contract_notional_cny": 0.0,
            "contract_notional_usd": float(inst.contract_notional_usd),
            "unit_desc": inst.unit_desc,
            **tax,
        })

    # Align per-sleeve underlying instrument target weights
    w_by_sleeve: dict[SleeveId, pd.DataFrame] = {}
    for sk in ("cn_bond_pm", "cn_bond_rv", "gold", "silver", "fx"):
        wf = pd.read_csv(bridge_cache_dir / f"weights_{sk}.csv", index_col=0, parse_dates=True)
        w_by_sleeve[sk] = wf.reindex(u_idx).ffill().fillna(0.0)
    w_by_sleeve["us_treasury"] = ust_w_clean.reindex(u_idx).ffill().fillna(0.0)

    # Unified macro panel: UST native curve FIRST (single source of truth for US yields!), then cn_m & gl_m
    ust_macro_cols = ust_panel.macro[["US_3M", "UST_2Y", "UST_5Y", "UST_10Y", "UST_30Y", "US_2S10S_BP", "US_5S30S_BP", "US_3M10Y_BP"]]
    macro = pd.concat([
        ust_macro_cols.reindex(u_idx).ffill(),
        cn_m.reindex(u_idx).ffill(),
        gl_m.reindex(u_idx).ffill(),
    ], axis=1)
    macro = macro.loc[:, ~macro.columns.duplicated()]
    if "CGB_10Y" in macro.columns and "UST_10Y" in macro.columns:
        macro["CN_US_10Y_SPREAD_BP"] = (macro["CGB_10Y"] - macro["UST_10Y"]) * 100.0

    # Reconstruct exact unified-shift(1) CNY sleeve returns (zero ghost SHFE FX, zero short roll-drag bug!)
    dr_s = macro["DR007"] if "DR007" in macro.columns else pd.Series(1.80, index=u_idx)
    r7_s = macro["R007"] if "R007" in macro.columns else pd.Series(1.95, index=u_idx)
    s1 = pd.DataFrame(index=u_idx, dtype=float)
    s2 = pd.DataFrame(index=u_idx, dtype=float)
    for sk in ("cn_bond_pm", "cn_bond_rv"):
        s1[sk] = _simulate_sleeve_cny_from_weights(w_by_sleeve[sk], inst_ret, inst_roll_drag, all_meta, dr_s, r7_s, is_cash_bond_sleeve=True, cost_multiplier=1.0)
        s2[sk] = _simulate_sleeve_cny_from_weights(w_by_sleeve[sk], inst_ret, inst_roll_drag, all_meta, dr_s, r7_s, is_cash_bond_sleeve=True, cost_multiplier=2.0)
    s1["us_treasury"] = ust_r1_usd.reindex(u_idx).fillna(0.0) * (1.0 + usdcny_ret)
    s2["us_treasury"] = ust_r2_usd.reindex(u_idx).fillna(0.0) * (1.0 + usdcny_ret)
    for sk in ("gold", "silver", "fx"):
        s1[sk] = _simulate_sleeve_cny_from_weights(w_by_sleeve[sk], inst_ret, inst_roll_drag, all_meta, dr_s, r7_s, is_cash_bond_sleeve=False, cost_multiplier=1.0)
        s2[sk] = _simulate_sleeve_cny_from_weights(w_by_sleeve[sk], inst_ret, inst_roll_drag, all_meta, dr_s, r7_s, is_cash_bond_sleeve=False, cost_multiplier=2.0)

    # Drop leading warm-up rows before all 3 domains start
    valid_mask = (
        cn_y["CGB_10Y"].reindex(u_idx).ffill().notna()
        & ust_panel.yields["UST_10Y"].reindex(u_idx).ffill().notna()
        & gl_p["XAU_USD"].reindex(u_idx).ffill().notna()
    )
    u_idx = u_idx[valid_mask]

    # Data freshness & provenance audit
    as_of_ts = u_idx[-1]
    domain_last: dict[str, str] = {
        "cn_bond": str(cn_y.index[cn_y.index <= as_of_ts].max().date()) if len(cn_y.index[cn_y.index <= as_of_ts]) else "N/A",
        "us_treasury": str(ust_obs.index[ust_obs.any(axis=1) & (ust_obs.index <= as_of_ts)].max().date()) if ust_obs.any(axis=1).any() else "N/A",
        "global_ficc": str(gl_p.index[gl_p.index <= as_of_ts].max().date()) if len(gl_p.index[gl_p.index <= as_of_ts]) else "N/A",
    }
    degraded: list[str] = list(ust_panel.source_warnings)
    for dom, ld_str in domain_last.items():
        if ld_str != "N/A":
            lag_bdays = int(len(pd.bdate_range(pd.Timestamp(ld_str), as_of_ts)) - 1)
            if lag_bdays > risk.max_stale_bdays:
                msg = f"STALE_DOMAIN({dom}): last_real_date={ld_str} lags as_of={as_of_ts.date()} by {lag_bdays} bdays"
                degraded.append(msg)
                logger.warning(msg)
                if not allow_stale:
                    logger.warning("Use --allow-stale to suppress staleness warnings; stale instruments are execution-frozen.")

    proxies: list[str] = []
    for d in cn_meta.get("derived_columns", []):
        proxies.append(f"cn_bond:{d}")
    for d in gl_meta.get("derived_columns", []):
        proxies.append(f"global_ficc:{d}")
    if proxies:
        logger.info("Remaining derived/proxy columns disclosed: %s", proxies)

    champions: dict[SleeveId, str] = {
        "cn_bond_pm": cn_meta["champions"]["cn_bond_pm"],
        "cn_bond_rv": cn_meta["champions"]["cn_bond_rv"],
        "us_treasury": ust_champ.spec.strategy_id,
        "gold": gl_meta["champions"]["gold"],
        "silver": gl_meta["champions"]["silver"],
        "fx": gl_meta["champions"]["fx"],
    }

    return MasterFICCPanel(
        dates=u_idx,
        sleeve_returns_cny=s1.loc[u_idx][list(ALL_SLEEVES)],
        sleeve_returns_2x_cny=s2.loc[u_idx][list(ALL_SLEEVES)],
        sleeve_weights_by_inst={k: v.loc[u_idx] for k, v in w_by_sleeve.items()},
        instrument_levels=levels.loc[u_idx],
        instrument_returns_cny=inst_ret.loc[u_idx],
        instrument_carry_cny=inst_carry.loc[u_idx],
        instrument_meta=all_meta,
        champion_ids=champions,
        macro=macro.loc[u_idx],
        source=f"federated({cn_meta['source']} + {ust_src} + {gl_meta['source']})",
        instrument_roll_drag=inst_roll_drag.loc[u_idx],
        market_open_mask=market_open.loc[u_idx],
        futures_clean_prices=cn_fpx.reindex(u_idx).ffill() if not cn_fpx.empty else None,
        domain_last_real_date=domain_last,
        degraded_warnings=tuple(degraded),
        proxy_disclosures=tuple(proxies),
    )


def generate_synthetic_master_panel(splits: MasterSplitConfig, seed: int = 42) -> MasterFICCPanel:
    """Self-contained deterministic synthetic 6-sleeve Master FICC panel (incl. US Treasury) for fast unit testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=splits.start_date, end=splits.holdout_end)
    n = len(dates)

    s1 = pd.DataFrame({
        "cn_bond_pm":  0.00022 + 0.0020 * rng.standard_normal(n),
        "cn_bond_rv":  0.00010 + 0.0012 * rng.standard_normal(n),
        "us_treasury": 0.00024 + 0.0036 * rng.standard_normal(n),
        "gold":        0.00038 + 0.0055 * rng.standard_normal(n),
        "silver":      0.00028 + 0.0075 * rng.standard_normal(n),
        "fx":          0.00018 + 0.0038 * rng.standard_normal(n),
    }, index=dates)
    s2 = s1 - 0.00003

    inst_codes = [
        "CGB_10Y", "CDB_5Y", "BANK_T2_AAA_5Y", "TF",
        "UST_2Y", "UST_5Y", "UST_10Y", "UST_30Y",
        "XAU_USD", "SHFE_AU", "XAG_USD", "SHFE_AG", "USDCNY", "USDJPY", "EURUSD",
    ]
    levels = pd.DataFrame({
        "CGB_10Y": np.clip(2.8 - 0.0005 * np.arange(n) + 0.02 * np.cumsum(rng.standard_normal(n)), 1.4, 3.8),
        "CDB_5Y":  np.clip(3.0 - 0.0006 * np.arange(n) + 0.02 * np.cumsum(rng.standard_normal(n)), 1.3, 4.0),
        "BANK_T2_AAA_5Y": np.clip(3.4 - 0.0006 * np.arange(n) + 0.02 * np.cumsum(rng.standard_normal(n)), 1.6, 4.5),
        "TF": np.clip(2.6 - 0.0005 * np.arange(n), 1.2, 3.8),
        "UST_2Y":  np.clip(2.4 + 0.0008 * np.arange(n) + 0.03 * np.cumsum(rng.standard_normal(n)), 0.2, 5.5),
        "UST_5Y":  np.clip(2.6 + 0.0008 * np.arange(n) + 0.03 * np.cumsum(rng.standard_normal(n)), 0.4, 5.5),
        "UST_10Y": np.clip(2.8 + 0.0008 * np.arange(n) + 0.03 * np.cumsum(rng.standard_normal(n)), 0.6, 5.6),
        "UST_30Y": np.clip(3.1 + 0.0008 * np.arange(n) + 0.03 * np.cumsum(rng.standard_normal(n)), 1.1, 5.8),
        "XAU_USD": 1300.0 * np.cumprod(1.0 + s1["gold"].to_numpy()),
        "SHFE_AU": 290.0 * np.cumprod(1.0 + s1["gold"].to_numpy() + 0.001 * rng.standard_normal(n)),
        "XAG_USD": 17.0 * np.cumprod(1.0 + s1["silver"].to_numpy()),
        "SHFE_AG": 3800.0 * np.cumprod(1.0 + s1["silver"].to_numpy() + 0.001 * rng.standard_normal(n)),
        "USDCNY": np.clip(6.8 + 0.003 * np.cumsum(rng.standard_normal(n)), 6.2, 7.4),
        "USDJPY": np.clip(115.0 + 0.03 * np.cumsum(rng.standard_normal(n)), 100.0, 162.0),
        "EURUSD": np.clip(1.12 + 0.001 * np.cumsum(rng.standard_normal(n)), 0.96, 1.24),
    }, index=dates)

    w_map: dict[SleeveId, pd.DataFrame] = {
        "cn_bond_pm":  pd.DataFrame({"CGB_10Y": 0.50, "CDB_5Y": 0.50}, index=dates),
        "cn_bond_rv":  pd.DataFrame({"BANK_T2_AAA_5Y": 0.45, "TF": -0.35}, index=dates),
        "us_treasury": pd.DataFrame({"UST_2Y": 0.35, "UST_5Y": 0.25, "UST_10Y": 0.30, "UST_30Y": 0.10}, index=dates),
        "gold":        pd.DataFrame({"XAU_USD": 0.50, "SHFE_AU": 0.50}, index=dates),
        "silver":      pd.DataFrame({"XAG_USD": 0.35, "SHFE_AG": 0.35}, index=dates),
        "fx":          pd.DataFrame({"USDCNY": 0.35, "USDJPY": 0.35, "EURUSD": -0.25}, index=dates),
    }

    inst_ret = pd.DataFrame(0.0, index=dates, columns=inst_codes)
    inst_ret["CGB_10Y"] = s1["cn_bond_pm"]
    inst_ret["CDB_5Y"] = s1["cn_bond_pm"]
    inst_ret["BANK_T2_AAA_5Y"] = s1["cn_bond_rv"]
    inst_ret["TF"] = -0.3 * s1["cn_bond_rv"]
    for u in UST_CODES:
        inst_ret[u] = s1["us_treasury"]
    inst_ret["XAU_USD"] = s1["gold"]
    inst_ret["SHFE_AU"] = s1["gold"]
    inst_ret["XAG_USD"] = s1["silver"]
    inst_ret["SHFE_AG"] = s1["silver"]
    inst_ret["USDCNY"] = s1["fx"]
    inst_ret["USDJPY"] = s1["fx"]
    inst_ret["EURUSD"] = -s1["fx"]
    inst_carry = pd.DataFrame(0.00008, index=dates, columns=inst_codes)
    inst_roll = pd.DataFrame(0.0, index=dates, columns=inst_codes)
    for fc in ("TF", *UST_CODES, "XAU_USD", "SHFE_AU", "XAG_USD", "SHFE_AG"):
        inst_roll[fc] = -0.000004
    open_mask = pd.DataFrame(True, index=dates, columns=inst_codes)

    macro = pd.DataFrame({
        "DR007": np.full(n, 1.80),
        "R007": np.full(n, 1.95),
        "CN_FUNDING_TIER_BP": np.full(n, 15.0),
        "CGB_10Y": levels["CGB_10Y"],
        "CGB_30Y": levels["CGB_10Y"] + 0.35,
        "US_3M": np.full(n, 3.80),
        "UST_2Y": levels["UST_2Y"],
        "UST_5Y": levels["UST_5Y"],
        "UST_10Y": levels["UST_10Y"],
        "UST_30Y": levels["UST_30Y"],
        "US_2S10S_BP": (levels["UST_10Y"] - levels["UST_2Y"]) * 100.0,
        "CN_US_10Y_SPREAD_BP": (levels["CGB_10Y"] - levels["UST_10Y"]) * 100.0,
        "VIX": np.clip(18.0 + 4.0 * rng.standard_normal(n), 11.0, 45.0),
        "DXY": np.clip(100.0 + 0.2 * np.cumsum(rng.standard_normal(n)), 88.0, 115.0),
        "US_REAL_10Y": np.full(n, 1.50),
        "USDCNY": levels["USDCNY"],
        "AU_PREMIUM_BPS": 15.0 * rng.standard_normal(n),
        "AU_PREMIUM_CNY_G": 1.2 * rng.standard_normal(n),
        "AG_PREMIUM_BPS": 25.0 * rng.standard_normal(n),
        "GSR": levels["XAU_USD"] / levels["XAG_USD"],
        "CNH_CNY_BASIS_BPS": 5.0 * rng.standard_normal(n),
        "US_CN_3M_DIFF_BPS": np.full(n, 150.0),
    }, index=dates)

    meta = {}
    for c in inst_codes:
        if c in ("CGB_10Y", "CDB_5Y", "BANK_T2_AAA_5Y", "TF"):
            dom, ac_str = "cn_bond", ("bank_t2" if "T2" in c else ("futures" if c == "TF" else "rates"))
            dur, conv, is_f, unit, is_cny = (8.5 if c == "CGB_10Y" else 4.5), (84.0 if c == "CGB_10Y" else 24.0), (c == "TF"), "YTM(%)", True
        elif c in UST_CODES:
            dom, ac_str = "us_treasury", "us_treasury"
            dur = {"UST_2Y": 1.9, "UST_5Y": 4.35, "UST_10Y": 6.85, "UST_30Y": 12.8}[c]
            conv = {"UST_2Y": 4.2, "UST_5Y": 21.0, "UST_10Y": 54.0, "UST_30Y": 195.0}[c]
            is_f, unit, is_cny = True, "YTM(%)", False
        elif "AU" in c:
            dom, ac_str, dur, conv, is_f, unit, is_cny = "gold", "gold", 0.0, 0.0, True, ("CNY" if c == "SHFE_AU" else "USD"), (c == "SHFE_AU")
        elif "AG" in c:
            dom, ac_str, dur, conv, is_f, unit, is_cny = "silver", "silver", 0.0, 0.0, True, ("CNY" if c == "SHFE_AG" else "USD"), (c == "SHFE_AG")
        else:
            dom, ac_str, dur, conv, is_f, unit, is_cny = "fx", "fx", 0.0, 0.0, False, "FX", False
        tax = classify_instrument_taxonomy(c, dom, ac_str, is_f)
        meta[c] = _enrich_meta_specs(c, {
            "code": c, "cn_name": c, "domain": dom, "asset_class": ac_str,
            "level_unit": unit, "mod_duration": dur, "convexity": conv, "one_way_cost_bps": 2.0,
            "yield_bid_ask_bp": 0.3 if dom in ("cn_bond", "us_treasury") else 0.0,
            "is_futures": is_f, "is_fx": dom == "fx", "is_onshore_cny": is_cny,
            "contract_notional_cny": 1_000_000.0 if (dom == "cn_bond" and is_f) else 0.0,
            "contract_notional_usd": 100_000.0,
            **tax,
        })

    champions: dict[SleeveId, str] = {k: f"synth_{k}" for k in ALL_SLEEVES}
    last_dt_s = str(dates[-1].date())
    return MasterFICCPanel(
        dates=dates, sleeve_returns_cny=s1, sleeve_returns_2x_cny=s2,
        sleeve_weights_by_inst=w_map, instrument_levels=levels,
        instrument_returns_cny=inst_ret, instrument_carry_cny=inst_carry,
        instrument_meta=meta, champion_ids=champions, macro=macro,
        source="synthetic_master_6sleeve",
        instrument_roll_drag=inst_roll,
        market_open_mask=open_mask,
        futures_clean_prices=pd.DataFrame({"TF": 105.0}, index=dates),
        domain_last_real_date={"cn_bond": last_dt_s, "us_treasury": last_dt_s, "global_ficc": last_dt_s},
    )
