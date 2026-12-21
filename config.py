"""Central configuration for the Unified Master FICC RSI & Shadow Reference Portfolio Platform."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

SleeveId = Literal["cn_bond_pm", "cn_bond_rv", "us_treasury", "gold", "silver", "fx"]

ALL_SLEEVES: tuple[SleeveId, ...] = ("cn_bond_pm", "cn_bond_rv", "us_treasury", "gold", "silver", "fx")

UNFUNDED_EXCESS_SLEEVES: frozenset[SleeveId] = frozenset({"us_treasury", "gold", "silver", "fx"})

SLEEVE_CN_NAMES: dict[SleeveId, str] = {
    "cn_bond_pm":  "中债纯多头久期与信用配置 (CN Bond PM)",
    "cn_bond_rv":  "中债期货与二永相对价值 (CN Bond RV)",
    "us_treasury": "美国国债曲线与期货 (US Treasury 2Y/5Y/10Y/30Y)",
    "gold":        "黄金内外盘联动 (Gold: COMEX + 沪金 AU)",
    "silver":      "白银内外盘与金银比 (Silver: COMEX + 沪银 AG)",
    "fx":          "外汇 USDCNY 主核 + G10 (FX Macro)",
}

# Ordered reporting categories for categorized holdings & daily category-change ledgers
REPORT_GROUP_ORDER: tuple[str, ...] = (
    "债券-中债",
    "债券-美债",
    "贵金属-黄金",
    "贵金属-白银",
    "外汇",
)

# Sleeve-level collateral/capital requirement used in Layer-2 Meta-Allocator simulation.
# Note: cn_bond_rv already includes internal idle-cash DR007 return inside cn-bond-rsi-quant,
# so keeping its Layer-2 capital requirement at 1.00 prevents double-counting DR007 carry.
SLEEVE_MARGIN_REQUIREMENT: dict[SleeveId, float] = {
    "cn_bond_pm":  1.00,   # Cash-funded CNY bond portfolio (repo/idle cash already inside sleeve)
    "cn_bond_rv":  1.00,   # Cash Bank T2 + CFFEX futures (internal DR007 carry already inside sleeve)
    "us_treasury": 0.06,   # CME US Treasury futures (ZT/ZF/ZN/ZB) institutional initial margin
    "gold":        0.12,   # COMEX / SHFE Gold futures margin
    "silver":      0.15,   # COMEX / SHFE Silver futures margin
    "fx":          0.08,   # Institutional FX prime/forward margin
}

# Exact FX pair USD direction sign (+1: LONG pair = LONG USD; -1: LONG pair = SHORT USD)
FX_USD_SIGN: dict[str, float] = {
    "USDCNY": +1.0,
    "USDCNH": +1.0,
    "USDJPY": +1.0,
    "USDCAD": +1.0,
    "USDCHF": +1.0,
    "EURUSD": -1.0,
    "GBPUSD": -1.0,
    "AUDUSD": -1.0,
}

KNOWN_FX_CODES: frozenset[str] = frozenset(FX_USD_SIGN.keys())

# Single source of truth for per-instrument margin rates (used identically by Shadow OMS & Risk Engine)
# Cash bonds require 100% funded capital regardless of sleeve; exchange futures/FX use institutional margin.
INSTRUMENT_MARGIN_RATES: dict[str, float] = {
    # CFFEX Treasury Futures
    "TS": 0.008,
    "TF": 0.015,
    "T":  0.025,
    "TL": 0.040,
    # CME US Treasury Futures
    "UST_2Y":  0.030,
    "UST_5Y":  0.040,
    "UST_10Y": 0.050,
    "UST_30Y": 0.080,
    # Precious Metals Futures
    "SHFE_AU": 0.120,
    "XAU_USD": 0.120,
    "SHFE_AG": 0.150,
    "XAG_USD": 0.150,
    # Institutional FX Margin
    "USDCNY": 0.080,
    "USDCNH": 0.080,
    "EURUSD": 0.080,
    "USDJPY": 0.080,
    "GBPUSD": 0.080,
    "AUDUSD": 0.080,
    "USDCAD": 0.080,
    "USDCHF": 0.080,
}


@dataclass(frozen=True)
class ContractSpec:
    """Exact physical contract sizing specification for institutional pre-trade blotter calculation."""

    sizing_mode: Literal["cn_cash_bond", "cn_futures_face", "usd_futures_face", "cny_commodity_mult", "usd_commodity_mult", "fx_usd_base", "fx_xxx_usd"]
    multiplier: float      # Face value (CNY or USD), physical units per lot (g/kg/oz), or FX base lot (1,000,000)
    unit_label: str        # e.g. "手", "万面值"
    native_ccy: str        # CNY | USD | EUR | GBP | AUD
    unit_desc: str         # Human-readable institutional contract specification


INSTRUMENT_CONTRACT_SPECS: dict[str, ContractSpec] = {
    # CFFEX Treasury Futures
    "TS": ContractSpec("cn_futures_face", 2_000_000.0, "手", "CNY", "中金所 TS 200万/手"),
    "TF": ContractSpec("cn_futures_face", 1_000_000.0, "手", "CNY", "中金所 TF 100万/手"),
    "T":  ContractSpec("cn_futures_face", 1_000_000.0, "手", "CNY", "中金所 T 100万/手"),
    "TL": ContractSpec("cn_futures_face", 1_000_000.0, "手", "CNY", "中金所 TL 100万/手"),
    # CME US Treasury Futures
    "UST_2Y":  ContractSpec("usd_futures_face", 200_000.0, "手", "USD", "CME ZT 20万美元/手"),
    "UST_5Y":  ContractSpec("usd_futures_face", 100_000.0, "手", "USD", "CME ZF 10万美元/手"),
    "UST_10Y": ContractSpec("usd_futures_face", 100_000.0, "手", "USD", "CME ZN 10万美元/手"),
    "UST_30Y": ContractSpec("usd_futures_face", 100_000.0, "手", "USD", "CME ZB 10万美元/手"),
    # Precious Metals Futures (exact live price * physical multiplier!)
    "SHFE_AU": ContractSpec("cny_commodity_mult", 1_000.0, "手", "CNY", "上期所 1000克/手"),
    "SHFE_AG": ContractSpec("cny_commodity_mult",    15.0, "手", "CNY", "上期所 15千克/手"),
    "XAU_USD": ContractSpec("usd_commodity_mult",   100.0, "手", "USD", "COMEX 100盎司/手"),
    "XAG_USD": ContractSpec("usd_commodity_mult", 5_000.0, "手", "USD", "COMEX 5000盎司/手"),
    # Institutional FX (1M base currency standard lot)
    "USDCNY": ContractSpec("fx_usd_base", 1_000_000.0, "手", "USD", "USD 100万/标准手"),
    "USDCNH": ContractSpec("fx_usd_base", 1_000_000.0, "手", "USD", "USD 100万/标准手"),
    "USDJPY": ContractSpec("fx_usd_base", 1_000_000.0, "手", "USD", "USD 100万/标准手"),
    "USDCAD": ContractSpec("fx_usd_base", 1_000_000.0, "手", "USD", "USD 100万/标准手"),
    "USDCHF": ContractSpec("fx_usd_base", 1_000_000.0, "手", "USD", "USD 100万/标准手"),
    "EURUSD": ContractSpec("fx_xxx_usd",  1_000_000.0, "手", "EUR", "EUR 100万/标准手"),
    "GBPUSD": ContractSpec("fx_xxx_usd",  1_000_000.0, "手", "GBP", "GBP 100万/标准手"),
    "AUDUSD": ContractSpec("fx_xxx_usd",  1_000_000.0, "手", "AUD", "AUD 100万/标准手"),
}

PROJECT_ROOT = Path(__file__).resolve().parent
SCRATCH_ROOT = PROJECT_ROOT.parent
DEFAULT_CN_BOND_ROOT = Path(os.environ["CN_BOND_ROOT"]).expanduser() if os.environ.get("CN_BOND_ROOT") else (SCRATCH_ROOT / "cn-bond-rsi-quant")
DEFAULT_GLOBAL_FICC_ROOT = Path(os.environ["GLOBAL_FICC_ROOT"]).expanduser() if os.environ.get("GLOBAL_FICC_ROOT") else (SCRATCH_ROOT / "global-ficc-rsi-quant")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class MasterSplitConfig:
    """Strict 3-tier isolation: Meta-Allocator & UST L1 evolve ONLY on <= 2024-12-31; Shadow replays >= 2025-01-01."""

    start_date: str = "2018-01-02"
    dev_end: str = "2022-12-30"
    wf_end: str = "2024-12-31"
    shadow_start: str = "2025-01-01"
    holdout_end: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    wf_step_days: int = 125


@dataclass(frozen=True)
class MasterRiskConfig:
    """Balanced All-Weather FICC Risk Budget (CNY 100M base currency, feasible 4.5%-5.5% target vol)."""

    initial_capital_cny: float = 100_000_000.0   # ¥1.00 亿人民币本位币
    trading_days_per_year: float = 250.0
    target_annual_vol: float = 0.048             # 4.8% feasible balanced FICC target vol (within 4.5%-5.0% range)
    max_total_sleeve_weight: float = 1.90        # Allows funded CN bonds + unfunded UST/Metals/FX futures overlay
    min_sleeve_weight: float = 0.05              # Maintain genuine multi-asset FICC diversification
    max_sleeve_weight: float = 0.65              # Prevent single-sleeve dominance
    max_asset_class_mrc_pct: float = 55.0        # Hard anti-concentration cap per asset class (Bonds / Metals / FX)
    rebalance_cost_bps: float = 3.0              # Cross-sleeve overlay rebalancing friction (bps)
    stress_cost_multiplier: float = 2.0
    collateral_haircut_bps: float = 20.0         # Haircut below DR007 on idle margin collateral cash
    short_bond_borrow_bps: float = 50.0          # Annualized China cash-bond borrow cost if short cash bonds
    min_position_enter_weight: float = 0.0025    # Symmetric hysteresis: enter position >= 0.25% NAV
    min_position_exit_weight: float = 0.0010     # Symmetric hysteresis: exit position only if < 0.10% NAV
    min_trade_delta_weight: float = 0.008        # Minimum 0.8% portfolio weight change to emit an OMS trade ticket
    max_stale_bdays: int = 2                     # Maximum tolerated business-day lag before flagging stale feed
    stop_loss_pct_metal_fx: float = 0.06         # 6% trailing drawdown / loss warning for Metals/FX
    take_profit_pct_metal_fx: float = 0.12       # 12% total-return profit warning for Metals/FX
    stop_loss_pct_bond: float = 0.015            # 1.5% trailing HWM drawdown warning for China/US Bonds
    take_profit_pct_bond: float = 0.060          # 6.0% total-return profit warning for China/US Bonds
    stop_loss_bp_bond: float = 12.0              # Legacy reference threshold (kept for compatibility)
    take_profit_bp_bond: float = 20.0
    stop_loss_bp_ust: float = 20.0
    take_profit_bp_ust: float = 35.0


@dataclass(frozen=True)
class MasterAntiCheatConfig:
    enforce_ast_audit: bool = True
    enforce_prefix_truncation_test: bool = True
    prefix_probe_count: int = 3
    max_params: int = 8
    complexity_penalty_per_param: float = 0.025
    param_perturbation_pct: float = 0.10
    min_plateau_retention: float = 0.70
    min_dev_sharpe_promotion: float = 0.25
    min_wf_sharpe_promotion: float = 0.85
    min_dsr_promotion: float = 0.60
    max_asset_class_mrc_pct: float = 55.0


@dataclass(frozen=True)
class MasterRSIConfig:
    generations: int = 5
    candidates_per_gen: int = 3
    ust_generations: int = 3
    meta_reflection_interval: int = 2
    l3_ema_decay: float = 0.85
    random_seed: int = 42


@dataclass(frozen=True)
class MasterSystemConfig:
    cn_bond_root: Path = DEFAULT_CN_BOND_ROOT
    global_ficc_root: Path = DEFAULT_GLOBAL_FICC_ROOT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    splits: MasterSplitConfig = field(default_factory=MasterSplitConfig)
    risk: MasterRiskConfig = field(default_factory=MasterRiskConfig)
    anti_cheat: MasterAntiCheatConfig = field(default_factory=MasterAntiCheatConfig)
    rsi: MasterRSIConfig = field(default_factory=MasterRSIConfig)
