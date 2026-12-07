"""Central configuration for the Unified Master FICC RSI & Shadow Reference Portfolio Platform."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

SleeveId = Literal["cn_bond_pm", "cn_bond_rv", "us_treasury", "gold", "silver", "fx"]

ALL_SLEEVES: tuple[SleeveId, ...] = ("cn_bond_pm", "cn_bond_rv", "us_treasury", "gold", "silver", "fx")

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

ASSET_CLASS_ORDER: tuple[str, ...] = (
    "债券类 (中债+美债)",
    "贵金属-黄金类",
    "贵金属-白银类",
    "外汇类",
)

# Margin collateral rates for derivative/FX sleeves (used for exact idle cash & DR007 interest modeling)
SLEEVE_MARGIN_REQUIREMENT: dict[SleeveId, float] = {
    "cn_bond_pm":  1.00,   # Cash-funded CNY bond portfolio (repo funding already inside sleeve PnL)
    "cn_bond_rv":  0.45,   # Cash Bank T2 + CFFEX futures margin
    "us_treasury": 0.08,   # CME US Treasury futures (ZT/ZF/ZN/ZB) institutional initial margin
    "gold":        0.12,   # COMEX / SHFE Gold futures margin
    "silver":      0.15,   # COMEX / SHFE Silver futures margin
    "fx":          0.08,   # Institutional FX prime/forward margin
}

PROJECT_ROOT = Path(__file__).resolve().parent
SCRATCH_ROOT = PROJECT_ROOT.parent
DEFAULT_CN_BOND_ROOT = SCRATCH_ROOT / "cn-bond-rsi-quant"
DEFAULT_GLOBAL_FICC_ROOT = SCRATCH_ROOT / "global-ficc-rsi-quant"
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
    """Balanced All-Weather FICC Risk Budget (CNY 100M base currency, target vol 6%-8%)."""

    initial_capital_cny: float = 100_000_000.0   # ¥1.00 亿人民币本位币
    trading_days_per_year: float = 250.0
    target_annual_vol: float = 0.070             # 7.0% balanced all-weather FICC target vol (within 6%-8%)
    max_total_sleeve_weight: float = 1.90        # Allows funded CN bonds + unfunded UST/Metals/FX futures overlay
    min_sleeve_weight: float = 0.05              # Maintain genuine multi-asset FICC diversification
    max_sleeve_weight: float = 0.65              # Prevent single-sleeve dominance
    rebalance_cost_bps: float = 3.0              # Cross-sleeve overlay rebalancing friction (bps)
    stress_cost_multiplier: float = 2.0
    collateral_haircut_bps: float = 20.0         # Haircut below DR007 on idle margin collateral cash
    min_trade_delta_weight: float = 0.008        # Minimum 0.8% portfolio weight change to emit an OMS trade ticket
    stop_loss_pct_metal_fx: float = 0.06         # 6% position-level stop-loss reference warning for Metals/FX
    take_profit_pct_metal_fx: float = 0.12       # 12% take-profit reference warning for Metals/FX
    stop_loss_bp_bond: float = 12.0              # 12bp yield stop-loss warning for China Bonds
    take_profit_bp_bond: float = 20.0            # 20bp yield take-profit warning for China Bonds
    stop_loss_bp_ust: float = 20.0               # 20bp yield stop-loss warning for US Treasuries
    take_profit_bp_ust: float = 35.0             # 35bp yield take-profit warning for US Treasuries


@dataclass(frozen=True)
class MasterAntiCheatConfig:
    enforce_ast_audit: bool = True
    enforce_prefix_truncation_test: bool = True
    prefix_probe_count: int = 3
    max_params: int = 8
    complexity_penalty_per_param: float = 0.03
    param_perturbation_pct: float = 0.10
    min_plateau_retention: float = 0.70
    min_wf_sharpe_promotion: float = 0.85
    min_dsr_promotion: float = 0.60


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
