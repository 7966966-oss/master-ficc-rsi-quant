"""Cross-Engine Federated Data & 5-Sleeve Signal Bridge (CN Bond RSI + Global FICC RSI).

Cleanly bridges both sibling RSI engines via isolated subprocess extraction (zero module collision):
- From `cn-bond-rsi-quant`: `cn_bond_pm` & `cn_bond_rv` champions, 19 China bond instruments (yields,
  exact daily total/carry/duration returns, durations, bid-ask bps, target weights) & China funding/curve macro.
- From `global-ficc-rsi-quant`: `gold`, `silver`, `fx` champions, 12 global instruments (COMEX/SHFE/FX
  prices, exact USD total/carry returns, one-way cost bps, target weights) & global macro (TIPS/DXY/VIX/Copper).

Strict causality:
- Holiday gaps in returns are filled with `0.0` (closed market earns 0 spot move; never `.bfill()`!).
- Holiday gaps in prices/yields/weights/macro are forward-filled ONLY (`.ffill()`).
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import ALL_SLEEVES, MasterRiskConfig, MasterSplitConfig, SleeveId

logger = logging.getLogger(__name__)


@dataclass
class MasterFICCPanel:
    """Unified 5-Sleeve + 31-Instrument Master FICC Market & Signal Container (CNY base currency)."""

    dates: pd.DatetimeIndex
    sleeve_returns_cny: pd.DataFrame               # 5 cols: daily net CNY return per sleeve (already 1x friction)
    sleeve_returns_2x_cny: pd.DataFrame            # 5 cols: daily net CNY return per sleeve under 2x friction
    sleeve_weights_by_inst: dict[SleeveId, pd.DataFrame]  # Per-sleeve target weights over its underlying instruments
    instrument_levels: pd.DataFrame                # 31 cols: YTM (%) for CN bonds; native price for Metals/FX
    instrument_returns_cny: pd.DataFrame           # 31 cols: exact daily CNY-equivalent total return per instrument
    instrument_carry_cny: pd.DataFrame             # 31 cols: exact daily carry/coupon/FX rollover return per instrument
    instrument_meta: dict[str, dict[str, Any]]     # Metadata for all 31 instruments (cn_name, asset_type, cost, etc.)
    champion_ids: dict[SleeveId, str]              # Active champion strategy_id for each of the 5 sleeves
    macro: pd.DataFrame                            # Unified China + Global macro dashboard panel
    source: str = "federated_live_bridge"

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
        )


_EXTRACT_CN_BOND_SCRIPT = r'''
import json, sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))

from config import SystemConfig
from src.data.instruments import INSTRUMENTS
from src.data.loader import load_bond_market_panel
from src.engine.backtester import enforce_bond_mandate_constraints, simulate_bond_portfolio
from src.engine.bond_pricing import compute_instrument_return_components
from src.rsi.archive import BondFactorZoo, DualNicheBondArchive
from src.strategies.compiler import compile_bond_strategy

cfg = SystemConfig(data_mode="auto", cache_dir=root / "data_cache", output_dir=root / "outputs")
panel = load_bond_market_panel(cfg.splits, data_mode="auto", cache_dir=cfg.cache_dir, force_refresh=False)
mem_dir = cfg.output_dir / "memory"
zoo = BondFactorZoo.load(mem_dir)
arc = DualNicheBondArchive.load(mem_dir)
f_callables = zoo.active_callables(top_k=6)

comp = compute_instrument_return_components(panel, risk=cfg.risk)
# Exact per-instrument daily CNY total return & carry+roll component
inst_ret = (comp.carry + comp.rolldown + comp.duration_gain + comp.convexity).fillna(0.0)
inst_carry = (comp.carry + comp.rolldown).fillna(0.0)

sleeve_ret_1x = pd.DataFrame(index=panel.dates)
sleeve_ret_2x = pd.DataFrame(index=panel.dates)
champ_ids = {}

for sleeve_key, desk in (("cn_bond_pm", "long_only_allocation"), ("cn_bond_rv", "relative_value_ls")):
    champ = arc.champion_for_desk(desk)
    if champ is None:
        raise RuntimeError(f"No champion found in cn-bond-rsi-quant for {desk}")
    champ_ids[sleeve_key] = champ.spec.strategy_id
    compiled = compile_bond_strategy(champ.spec, factor_callables=f_callables)
    raw_w = compiled.generate_weights(panel)
    clean_w = enforce_bond_mandate_constraints(raw_w, panel, risk=cfg.risk, desk_niche=desk)
    t1 = simulate_bond_portfolio(raw_w, panel, risk=cfg.risk, desk_niche=desk, cost_multiplier=1.0)
    t2 = simulate_bond_portfolio(raw_w, panel, risk=cfg.risk, desk_niche=desk, cost_multiplier=2.0)
    sleeve_ret_1x[sleeve_key] = t1.net_returns
    sleeve_ret_2x[sleeve_key] = t2.net_returns
    clean_w.to_csv(out_dir / f"weights_{sleeve_key}.csv")

sleeve_ret_1x.to_csv(out_dir / "cn_bond_sleeve_1x.csv")
sleeve_ret_2x.to_csv(out_dir / "cn_bond_sleeve_2x.csv")
panel.yields.to_csv(out_dir / "cn_bond_yields.csv")
inst_ret.to_csv(out_dir / "cn_bond_inst_ret.csv")
inst_carry.to_csv(out_dir / "cn_bond_inst_carry.csv")

macro_df = panel.macro.copy()
macro_df["CGB_10Y"] = panel.yields["CGB_10Y"]
macro_df["CGB_30Y"] = panel.yields["CGB_30Y"]
macro_df["CDB_10Y"] = panel.yields["CDB_10Y"]
macro_df["BANK_T2_AAA_5Y"] = panel.yields["BANK_T2_AAA_5Y"]
macro_df["CN_FUNDING_TIER_BP"] = (panel.macro["R007"] - panel.macro["DR007"]) * 100.0
macro_df.to_csv(out_dir / "cn_bond_macro.csv")

meta = {}
for inst in INSTRUMENTS:
    meta[inst.code] = {
        "code": inst.code,
        "cn_name": inst.cn_name,
        "domain": "cn_bond",
        "asset_class": inst.asset_class,
        "level_unit": "YTM(%)",
        "mod_duration": float(inst.mod_duration),
        "one_way_cost_bps": float(inst.bid_ask_bp * inst.mod_duration),  # price-impact bps = yield_bp * duration
        "yield_bid_ask_bp": float(inst.bid_ask_bp),
        "is_futures": bool(inst.is_futures),
        "is_fx": False,
        "contract_notional_cny": float(inst.contract_notional_cny) if inst.is_futures else 0.0,
        "unit_desc": f"中金所 {inst.contract_notional_cny/1e4:.0f}万/手" if inst.is_futures else "银行间现券(万元面值)",
    }
(out_dir / "cn_bond_meta.json").write_text(json.dumps({"champions": champ_ids, "source": panel.source, "instruments": meta}, indent=2, ensure_ascii=False), encoding="utf-8")
print("CN_BOND_BRIDGE_OK")
'''

_EXTRACT_GLOBAL_FICC_SCRIPT = r'''
import json, sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))

from config import SystemConfig
from src.data.instruments import INSTRUMENTS
from src.data.loader import load_ficc_market_panel
from src.engine.backtester import enforce_ficc_track_constraints, simulate_ficc_portfolio
from src.engine.ficc_pricing import compute_ficc_parity_metrics, compute_ficc_return_components
from src.rsi.archive import FICCFactorZoo, ThreeTrackFICCArchive
from src.strategies.compiler import compile_ficc_strategy

cfg = SystemConfig(data_mode="auto", cache_dir=root / "data_cache", output_dir=root / "outputs")
panel = load_ficc_market_panel(cfg.splits, risk=cfg.risk, data_mode="auto", cache_dir=cfg.cache_dir, force_refresh=False)
mem_dir = cfg.output_dir / "memory"
zoo = FICCFactorZoo.load(mem_dir)
arc = ThreeTrackFICCArchive.load(mem_dir)
f_callables = zoo.active_callables(top_k=6)

comp = compute_ficc_return_components(panel, risk=cfg.risk)
inst_ret = comp.gross_total_return.fillna(0.0)
inst_carry = comp.carry_rollover.fillna(0.0)

sleeve_ret_1x = pd.DataFrame(index=panel.dates)
sleeve_ret_2x = pd.DataFrame(index=panel.dates)
champ_ids = {}

for track in ("gold", "silver", "fx"):
    champ = arc.champion_for_track(track)
    if champ is None:
        raise RuntimeError(f"No champion found in global-ficc-rsi-quant for {track}")
    champ_ids[track] = champ.spec.strategy_id
    compiled = compile_ficc_strategy(champ.spec, factor_callables=f_callables)
    raw_w = compiled.generate_weights(panel)
    clean_w = enforce_ficc_track_constraints(raw_w, panel, risk=cfg.risk, track=track)
    t1 = simulate_ficc_portfolio(raw_w, panel, risk=cfg.risk, track=track, cost_multiplier=1.0)
    t2 = simulate_ficc_portfolio(raw_w, panel, risk=cfg.risk, track=track, cost_multiplier=2.0)
    sleeve_ret_1x[track] = t1.net_returns
    sleeve_ret_2x[track] = t2.net_returns
    clean_w.to_csv(out_dir / f"weights_{track}.csv")

sleeve_ret_1x.to_csv(out_dir / "global_ficc_sleeve_1x.csv")
sleeve_ret_2x.to_csv(out_dir / "global_ficc_sleeve_2x.csv")
panel.prices.to_csv(out_dir / "global_ficc_prices.csv")
inst_ret.to_csv(out_dir / "global_ficc_inst_ret.csv")
inst_carry.to_csv(out_dir / "global_ficc_inst_carry.csv")

par = compute_ficc_parity_metrics(panel, cfg.risk)
macro_df = panel.macro.copy()
macro_df["USDCNY"] = panel.prices["USDCNY"]
macro_df["USDCNH"] = panel.prices["USDCNH"]
macro_df["XAU_USD"] = panel.prices["XAU_USD"]
macro_df["SHFE_AU"] = panel.prices["SHFE_AU"]
macro_df["XAG_USD"] = panel.prices["XAG_USD"]
macro_df["SHFE_AG"] = panel.prices["SHFE_AG"]
for c in ("AU_PREMIUM_BPS", "AU_PREMIUM_CNY_G", "AG_PREMIUM_BPS", "GSR", "CNH_CNY_BASIS_BPS", "US_CN_3M_DIFF_BPS"):
    macro_df[c] = par[c]
macro_df.to_csv(out_dir / "global_ficc_macro.csv")

meta = {}
for inst in INSTRUMENTS:
    meta[inst.code] = {
        "code": inst.code,
        "cn_name": inst.cn_name,
        "domain": inst.track,
        "asset_class": inst.category,
        "level_unit": "CNY" if inst.is_onshore_cny else ("FX" if inst.is_fx else "USD"),
        "mod_duration": 0.0,
        "one_way_cost_bps": float(inst.one_way_cost_bps),
        "yield_bid_ask_bp": 0.0,
        "is_futures": not inst.is_fx,
        "is_fx": bool(inst.is_fx),
        "is_onshore_cny": bool(inst.is_onshore_cny),
        "contract_notional_usd": float(inst.contract_notional_approx_usd),
        "unit_desc": inst.contract_unit_desc,
    }
(out_dir / "global_ficc_meta.json").write_text(json.dumps({"champions": champ_ids, "source": panel.source, "instruments": meta}, indent=2, ensure_ascii=False), encoding="utf-8")
print("GLOBAL_FICC_BRIDGE_OK")
'''


def _run_extractor(project_root: Path, script: str, out_dir: Path, label: str) -> None:
    py_bin = project_root / ".venv" / "bin" / "python"
    if not py_bin.exists():
        raise FileNotFoundError(f"Sibling virtualenv not found for {label}: {py_bin}")
    proc = subprocess.run(
        [str(py_bin), "-c", script, str(project_root), str(out_dir)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{label} extractor failed (rc={proc.returncode}): {proc.stderr[-800:] or proc.stdout[-800:]}")


def load_federated_master_panel(
    cn_bond_root: Path,
    global_ficc_root: Path,
    splits: MasterSplitConfig,
    risk: MasterRiskConfig,
    bridge_cache_dir: Path,
    refresh_bridge: bool = True,
) -> MasterFICCPanel:
    """Extract & strictly causally align all 5 FICC sleeves and 31 instruments into a CNY-base Master Panel."""
    bridge_cache_dir.mkdir(parents=True, exist_ok=True)
    cn_meta_path = bridge_cache_dir / "cn_bond_meta.json"
    gl_meta_path = bridge_cache_dir / "global_ficc_meta.json"

    if refresh_bridge or not (cn_meta_path.exists() and gl_meta_path.exists()):
        logger.info("Extracting live signals & positions from sibling `cn-bond-rsi-quant`...")
        _run_extractor(cn_bond_root, _EXTRACT_CN_BOND_SCRIPT, bridge_cache_dir, "cn-bond-rsi-quant")
        logger.info("Extracting live signals & positions from sibling `global-ficc-rsi-quant`...")
        _run_extractor(global_ficc_root, _EXTRACT_GLOBAL_FICC_SCRIPT, bridge_cache_dir, "global-ficc-rsi-quant")

    cn_meta = json.loads(cn_meta_path.read_text(encoding="utf-8"))
    gl_meta = json.loads(gl_meta_path.read_text(encoding="utf-8"))

    cn_s1 = pd.read_csv(bridge_cache_dir / "cn_bond_sleeve_1x.csv", index_col=0, parse_dates=True)
    cn_s2 = pd.read_csv(bridge_cache_dir / "cn_bond_sleeve_2x.csv", index_col=0, parse_dates=True)
    gl_s1 = pd.read_csv(bridge_cache_dir / "global_ficc_sleeve_1x.csv", index_col=0, parse_dates=True)
    gl_s2 = pd.read_csv(bridge_cache_dir / "global_ficc_sleeve_2x.csv", index_col=0, parse_dates=True)

    cn_y = pd.read_csv(bridge_cache_dir / "cn_bond_yields.csv", index_col=0, parse_dates=True)
    gl_p = pd.read_csv(bridge_cache_dir / "global_ficc_prices.csv", index_col=0, parse_dates=True)
    cn_ir = pd.read_csv(bridge_cache_dir / "cn_bond_inst_ret.csv", index_col=0, parse_dates=True)
    gl_ir = pd.read_csv(bridge_cache_dir / "global_ficc_inst_ret.csv", index_col=0, parse_dates=True)
    cn_ic = pd.read_csv(bridge_cache_dir / "cn_bond_inst_carry.csv", index_col=0, parse_dates=True)
    gl_ic = pd.read_csv(bridge_cache_dir / "global_ficc_inst_carry.csv", index_col=0, parse_dates=True)

    cn_m = pd.read_csv(bridge_cache_dir / "cn_bond_macro.csv", index_col=0, parse_dates=True)
    gl_m = pd.read_csv(bridge_cache_dir / "global_ficc_macro.csv", index_col=0, parse_dates=True)

    # Unified trading calendar: union of China + Global business days within [start_date, holdout_end]
    u_idx = cn_s1.index.union(gl_s1.index).sort_values().unique()
    u_idx = u_idx[(u_idx >= pd.Timestamp(splits.start_date)) & (u_idx <= pd.Timestamp(splits.holdout_end))]

    # On market holidays where one market is closed, its daily return is strictly 0.0 (ZERO bfill, zero double counting!)
    s1 = pd.DataFrame(index=u_idx, dtype=float)
    s2 = pd.DataFrame(index=u_idx, dtype=float)
    for col in ("cn_bond_pm", "cn_bond_rv"):
        s1[col] = cn_s1[col].reindex(u_idx).fillna(0.0)
        s2[col] = cn_s2[col].reindex(u_idx).fillna(0.0)

    # Global FICC margin sleeves (gold, silver, fx) are unfunded excess returns; convert FX PnL to CNY base cleanly
    usdcny = gl_p["USDCNY"].reindex(u_idx).ffill()
    usdcny_ret = usdcny.pct_change(fill_method=None).fillna(0.0).clip(-0.05, 0.05)
    for col in ("gold", "silver", "fx"):
        r1 = gl_s1[col].reindex(u_idx).fillna(0.0)
        r2 = gl_s2[col].reindex(u_idx).fillna(0.0)
        # Excess derivative PnL settled in USD -> translated to CNY on daily mark-to-market: r_usd * (1 + r_usdcny)
        s1[col] = r1 * (1.0 + usdcny_ret)
        s2[col] = r2 * (1.0 + usdcny_ret)

    # Align per-sleeve underlying instrument target weights (causal ffill on single-market holidays)
    w_by_sleeve: dict[SleeveId, pd.DataFrame] = {}
    for sk in ALL_SLEEVES:
        wf = pd.read_csv(bridge_cache_dir / f"weights_{sk}.csv", index_col=0, parse_dates=True)
        w_by_sleeve[sk] = wf.reindex(u_idx).ffill().fillna(0.0)

    # Align all 31 instrument levels, daily CNY returns & carry
    levels = pd.concat([cn_y.reindex(u_idx).ffill(), gl_p.reindex(u_idx).ffill()], axis=1)
    inst_ret = pd.concat(
        [cn_ir.reindex(u_idx).fillna(0.0), gl_ir.reindex(u_idx).fillna(0.0).mul(1.0 + usdcny_ret, axis=0)],
        axis=1,
    )
    inst_carry = pd.concat(
        [cn_ic.reindex(u_idx).fillna(0.0), gl_ic.reindex(u_idx).fillna(0.0)],
        axis=1,
    )

    # Unified macro panel (China + Global)
    macro = pd.concat([cn_m.reindex(u_idx).ffill(), gl_m.reindex(u_idx).ffill()], axis=1)
    # Remove any duplicate column names cleanly keeping first
    macro = macro.loc[:, ~macro.columns.duplicated()]

    # Drop leading warm-up rows before both sides have started
    valid_mask = cn_y["CGB_10Y"].reindex(u_idx).ffill().notna() & gl_p["XAU_USD"].reindex(u_idx).ffill().notna()
    u_idx = u_idx[valid_mask]

    all_meta: dict[str, dict[str, Any]] = {}
    all_meta.update(cn_meta["instruments"])
    all_meta.update(gl_meta["instruments"])
    champions: dict[SleeveId, str] = {
        "cn_bond_pm": cn_meta["champions"]["cn_bond_pm"],
        "cn_bond_rv": cn_meta["champions"]["cn_bond_rv"],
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
        source=f"federated({cn_meta['source']} + {gl_meta['source']})",
    )


def generate_synthetic_master_panel(splits: MasterSplitConfig, seed: int = 42) -> MasterFICCPanel:
    """Self-contained deterministic synthetic 5-sleeve Master FICC panel for fast unit testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=splits.start_date, end=splits.holdout_end)
    n = len(dates)

    # Low-correlation realistic daily return streams across the 5 FICC sleeves
    s1 = pd.DataFrame({
        "cn_bond_pm": 0.00022 + 0.0020 * rng.standard_normal(n),
        "cn_bond_rv": 0.00010 + 0.0012 * rng.standard_normal(n),
        "gold":       0.00038 + 0.0055 * rng.standard_normal(n),
        "silver":     0.00028 + 0.0075 * rng.standard_normal(n),
        "fx":         0.00018 + 0.0038 * rng.standard_normal(n),
    }, index=dates)
    s2 = s1 - 0.00003

    inst_codes = ["CGB_10Y", "CDB_5Y", "BANK_T2_AAA_5Y", "TF", "XAU_USD", "SHFE_AU", "XAG_USD", "SHFE_AG", "USDCNY", "USDJPY"]
    levels = pd.DataFrame({
        "CGB_10Y": np.clip(2.8 - 0.0005 * np.arange(n) + 0.02 * np.cumsum(rng.standard_normal(n)), 1.4, 3.8),
        "CDB_5Y":  np.clip(3.0 - 0.0006 * np.arange(n) + 0.02 * np.cumsum(rng.standard_normal(n)), 1.3, 4.0),
        "BANK_T2_AAA_5Y": np.clip(3.4 - 0.0006 * np.arange(n) + 0.02 * np.cumsum(rng.standard_normal(n)), 1.6, 4.5),
        "TF": np.clip(2.6 - 0.0005 * np.arange(n), 1.2, 3.8),
        "XAU_USD": 1300.0 * np.cumprod(1.0 + s1["gold"].to_numpy()),
        "SHFE_AU": 290.0 * np.cumprod(1.0 + s1["gold"].to_numpy() + 0.001 * rng.standard_normal(n)),
        "XAG_USD": 17.0 * np.cumprod(1.0 + s1["silver"].to_numpy()),
        "SHFE_AG": 3800.0 * np.cumprod(1.0 + s1["silver"].to_numpy() + 0.001 * rng.standard_normal(n)),
        "USDCNY": np.clip(6.8 + 0.003 * np.cumsum(rng.standard_normal(n)), 6.2, 7.4),
        "USDJPY": np.clip(115.0 + 0.03 * np.cumsum(rng.standard_normal(n)), 100.0, 162.0),
    }, index=dates)

    w_map: dict[SleeveId, pd.DataFrame] = {
        "cn_bond_pm": pd.DataFrame({"CGB_10Y": 0.50, "CDB_5Y": 0.50}, index=dates),
        "cn_bond_rv": pd.DataFrame({"BANK_T2_AAA_5Y": 0.45, "TF": -0.35}, index=dates),
        "gold":       pd.DataFrame({"XAU_USD": 0.50, "SHFE_AU": 0.50}, index=dates),
        "silver":     pd.DataFrame({"XAG_USD": 0.35, "SHFE_AG": 0.35}, index=dates),
        "fx":         pd.DataFrame({"USDCNY": 0.45, "USDJPY": 0.35}, index=dates),
    }

    inst_ret = pd.DataFrame(0.0, index=dates, columns=inst_codes)
    inst_ret["CGB_10Y"] = s1["cn_bond_pm"]
    inst_ret["CDB_5Y"] = s1["cn_bond_pm"]
    inst_ret["BANK_T2_AAA_5Y"] = s1["cn_bond_rv"]
    inst_ret["TF"] = -0.3 * s1["cn_bond_rv"]
    inst_ret["XAU_USD"] = s1["gold"]
    inst_ret["SHFE_AU"] = s1["gold"]
    inst_ret["XAG_USD"] = s1["silver"]
    inst_ret["SHFE_AG"] = s1["silver"]
    inst_ret["USDCNY"] = s1["fx"]
    inst_ret["USDJPY"] = s1["fx"]
    inst_carry = pd.DataFrame(0.00008, index=dates, columns=inst_codes)

    macro = pd.DataFrame({
        "DR007": np.full(n, 1.80),
        "R007": np.full(n, 1.95),
        "CN_FUNDING_TIER_BP": np.full(n, 15.0),
        "CGB_10Y": levels["CGB_10Y"],
        "VIX": np.clip(18.0 + 4.0 * rng.standard_normal(n), 11.0, 45.0),
        "DXY": np.clip(100.0 + 0.2 * np.cumsum(rng.standard_normal(n)), 88.0, 115.0),
        "US_REAL_10Y": np.full(n, 1.50),
        "USDCNY": levels["USDCNY"],
        "AU_PREMIUM_BPS": 15.0 * rng.standard_normal(n),
        "AG_PREMIUM_BPS": 25.0 * rng.standard_normal(n),
        "GSR": levels["XAU_USD"] / levels["XAG_USD"],
        "US_CN_3M_DIFF_BPS": np.full(n, 150.0),
    }, index=dates)

    meta = {
        c: {
            "code": c, "cn_name": c,
            "domain": "cn_bond" if c in ("CGB_10Y", "CDB_5Y", "BANK_T2_AAA_5Y", "TF") else ("gold" if "AU" in c else ("silver" if "AG" in c else "fx")),
            "level_unit": "YTM(%)" if c in ("CGB_10Y", "CDB_5Y", "BANK_T2_AAA_5Y", "TF") else "PX",
            "mod_duration": 8.5 if c == "CGB_10Y" else (4.5 if c in ("CDB_5Y", "BANK_T2_AAA_5Y", "TF") else 0.0),
            "one_way_cost_bps": 2.5,
            "is_futures": c in ("TF", "XAU_USD", "SHFE_AU", "XAG_USD", "SHFE_AG"),
            "is_fx": c in ("USDCNY", "USDJPY"),
            "contract_notional_cny": 1_000_000.0,
            "contract_notional_usd": 200_000.0,
            "unit_desc": "标准合约",
        }
        for c in inst_codes
    }
    champions: dict[SleeveId, str] = {k: f"synth_{k}" for k in ALL_SLEEVES}
    return MasterFICCPanel(
        dates=dates, sleeve_returns_cny=s1, sleeve_returns_2x_cny=s2,
        sleeve_weights_by_inst=w_map, instrument_levels=levels,
        instrument_returns_cny=inst_ret, instrument_carry_cny=inst_carry,
        instrument_meta=meta, champion_ids=champions, macro=macro, source="synthetic_master",
    )
