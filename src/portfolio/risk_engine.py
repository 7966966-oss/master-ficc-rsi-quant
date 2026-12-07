"""Unified Institutional FICC Risk Engine: VaR/CVaR, CN+US Bond DV01, Metal/FX Greeks, 6-Sleeve Stress & Real-vs-Shadow Compare."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import ALL_SLEEVES, MasterRiskConfig, SLEEVE_MARGIN_REQUIREMENT, SleeveId
from src.data.bridge import MasterFICCPanel
from src.portfolio.shadow_oms import OpenPosition, ShadowPortfolioRunResult


@dataclass(frozen=True)
class UnifiedFICCStressResult:
    name: str
    description: str
    pnl_pct: float
    pnl_wan_cny: float
    cn_bond_pnl_wan: float
    ust_pnl_wan: float
    metal_pnl_wan: float
    fx_pnl_wan: float

    @property
    def bond_pnl_wan(self) -> float:
        return self.cn_bond_pnl_wan + self.ust_pnl_wan


@dataclass(frozen=True)
class UnifiedRiskSnapshot:
    var95_daily_pct: float
    var95_daily_wan_cny: float
    cvar95_daily_pct: float
    cvar95_daily_wan_cny: float
    var99_daily_pct: float
    var99_daily_wan_cny: float
    bond_dv01_wan_per_bp: float           # China Bond DV01 (万元/bp)
    bond_portfolio_duration: float        # China Bond effective duration (years)
    ust_dv01_wan_per_bp: float            # US Treasury DV01 (万元/bp)
    ust_portfolio_duration: float         # US Treasury effective duration (years)
    total_bond_dv01_wan_per_bp: float     # Combined CN + US Bond DV01 (万元/bp)
    total_bond_portfolio_duration: float  # Combined CN + US Bond effective duration (years)
    gold_net_delta_wan_per_1pct: float
    silver_net_delta_wan_per_1pct: float
    fx_net_usdcny_delta_wan_per_1pct: float
    fx_g10_gross_wan: float
    margin_utilization_pct: float
    gross_leverage: float
    sleeve_corr_matrix: pd.DataFrame
    sleeve_risk_contrib_pct: dict[SleeveId, float]
    stress_scenarios: list[UnifiedFICCStressResult]


def compute_unified_ficc_risk(
    panel: MasterFICCPanel,
    shadow: ShadowPortfolioRunResult,
    master_weights_latest: pd.Series,
    risk: MasterRiskConfig,
) -> UnifiedRiskSnapshot:
    """Compute portfolio VaR/CVaR, CN+US Bond DV01, cross-asset Greeks, MRC% & 4 unified stress scenarios."""
    eq = max(shadow.final_equity_cny, 1.0)
    r_series = shadow.nav_history["daily_return"].dropna().to_numpy(dtype=float)

    if len(r_series) >= 20:
        var95 = float(-np.percentile(r_series, 5))
        var99 = float(-np.percentile(r_series, 1))
        tail95 = r_series[r_series <= -var95]
        cvar95 = float(-np.mean(tail95)) if len(tail95) else var95
    else:
        sd = float(np.std(r_series, ddof=1)) if len(r_series) > 2 else 0.004
        var95 = float(norm.ppf(0.95) * sd)
        var99 = float(norm.ppf(0.99) * sd)
        cvar95 = var95 * 1.25

    cn_bond_dv01_cny = 0.0
    ust_dv01_cny = 0.0
    gold_net_cny = 0.0
    silver_net_cny = 0.0
    usdcny_net_cny = 0.0
    g10_gross_cny = 0.0
    margin_cny = 0.0
    gross_cny = 0.0

    for pos in shadow.open_positions:
        meta = panel.instrument_meta.get(pos.code, {})
        gross_cny += abs(pos.notional_cny)
        if pos.domain == "cn_bond":
            dur = float(meta.get("mod_duration", 5.0))
            cn_bond_dv01_cny += pos.notional_cny * dur * 0.0001
            margin_cny += abs(pos.notional_cny) * (1.0 if (not meta.get("is_futures") and pos.sleeve == "cn_bond_pm") else 0.45)
        elif pos.domain == "us_treasury":
            dur = float(meta.get("mod_duration", 7.9))
            ust_dv01_cny += pos.notional_cny * dur * 0.0001
            margin_cny += abs(pos.notional_cny) * SLEEVE_MARGIN_REQUIREMENT["us_treasury"]
        elif pos.code in ("XAU_USD", "SHFE_AU"):
            gold_net_cny += pos.notional_cny
            margin_cny += abs(pos.notional_cny) * SLEEVE_MARGIN_REQUIREMENT["gold"]
        elif pos.code in ("XAG_USD", "SHFE_AG"):
            silver_net_cny += pos.notional_cny
            margin_cny += abs(pos.notional_cny) * SLEEVE_MARGIN_REQUIREMENT["silver"]
        elif pos.code in ("USDCNY", "USDCNH"):
            usdcny_net_cny += pos.notional_cny
            margin_cny += abs(pos.notional_cny) * SLEEVE_MARGIN_REQUIREMENT["fx"]
        else:
            g10_gross_cny += abs(pos.notional_cny)
            margin_cny += abs(pos.notional_cny) * SLEEVE_MARGIN_REQUIREMENT["fx"]

    # 6x6 Cross-Sleeve Correlation Matrix & Marginal Risk Contribution over shadow window
    s_ret_win = panel.sleeve_returns_cny.loc[shadow.start_date : shadow.end_date][list(ALL_SLEEVES)].fillna(0.0)
    corr_mat = s_ret_win.corr().fillna(0.0)
    cov_ann = (s_ret_win.cov().fillna(0.0) * risk.trading_days_per_year).to_numpy(dtype=float)
    w_vec = np.array([float(master_weights_latest.get(sk, 0.0)) for sk in ALL_SLEEVES], dtype=float)
    port_var = float(w_vec @ cov_ann @ w_vec)
    mrc_dict: dict[SleeveId, float] = {}
    if port_var > 1e-12:
        comp_var = w_vec * (cov_ann @ w_vec)
        for i, sk in enumerate(ALL_SLEEVES):
            mrc_dict[sk] = float((comp_var[i] / port_var) * 100.0)
    else:
        eq_share = 100.0 / len(ALL_SLEEVES)
        for sk in ALL_SLEEVES:
            mrc_dict[sk] = eq_share

    stresses = _run_unified_stress_tests(shadow.open_positions, panel.instrument_meta, eq)
    tot_bond_dv01_cny = cn_bond_dv01_cny + ust_dv01_cny

    return UnifiedRiskSnapshot(
        var95_daily_pct=var95,
        var95_daily_wan_cny=(var95 * eq) / 1e4,
        cvar95_daily_pct=cvar95,
        cvar95_daily_wan_cny=(cvar95 * eq) / 1e4,
        var99_daily_pct=var99,
        var99_daily_wan_cny=(var99 * eq) / 1e4,
        bond_dv01_wan_per_bp=cn_bond_dv01_cny / 1e4,
        bond_portfolio_duration=(cn_bond_dv01_cny / 0.0001) / eq,
        ust_dv01_wan_per_bp=ust_dv01_cny / 1e4,
        ust_portfolio_duration=(ust_dv01_cny / 0.0001) / eq,
        total_bond_dv01_wan_per_bp=tot_bond_dv01_cny / 1e4,
        total_bond_portfolio_duration=(tot_bond_dv01_cny / 0.0001) / eq,
        gold_net_delta_wan_per_1pct=(gold_net_cny * 0.01) / 1e4,
        silver_net_delta_wan_per_1pct=(silver_net_cny * 0.01) / 1e4,
        fx_net_usdcny_delta_wan_per_1pct=(usdcny_net_cny * 0.01) / 1e4,
        fx_g10_gross_wan=g10_gross_cny / 1e4,
        margin_utilization_pct=(margin_cny / eq) * 100.0,
        gross_leverage=gross_cny / eq,
        sleeve_corr_matrix=corr_mat,
        sleeve_risk_contrib_pct=mrc_dict,
        stress_scenarios=stresses,
    )


def _run_unified_stress_tests(
    open_positions: list[OpenPosition],
    inst_meta: dict[str, dict[str, Any]],
    equity_cny: float,
) -> list[UnifiedFICCStressResult]:
    # Each scenario: (name, desc, cn_rates_bp, cn_credit_bp, ust_bp, metal_fx_shocks)
    specs: list[tuple[str, str, float, float, float, dict[str, float]]] = [
        (
            "联合情景1: 2020.03 全球美元流动性危机",
            "美债避险大涨(-45bp) + 中债利率-15bp/信用+10bp + 恐慌抛售(金-5%/银-14%/AUD-7%/USDCNY+1.8%)",
            -15.0, +10.0, -45.0,
            {"XAU_USD": -0.050, "SHFE_AU": -0.035, "XAG_USD": -0.140, "SHFE_AG": -0.125,
             "USDCNY": +0.018, "USDCNH": +0.022, "EURUSD": -0.025, "USDJPY": -0.035,
             "GBPUSD": -0.055, "AUDUSD": -0.070, "USDCAD": +0.045, "USDCHF": -0.020},
        ),
        (
            "联合情景2: 2022.11 国内理财赎回债市负反馈",
            "中债利率+20bp/信用二永+45bp + 美债温和下行-10bp + 黄金白银+1.5% + USDCNY+1.0%",
            +20.0, +45.0, -10.0,
            {"XAU_USD": +0.015, "SHFE_AU": +0.025, "XAG_USD": +0.015, "SHFE_AG": +0.025,
             "USDCNY": +0.010, "USDCNH": +0.013, "EURUSD": -0.005, "USDJPY": +0.005,
             "GBPUSD": -0.005, "AUDUSD": -0.012, "USDCAD": +0.006, "USDCHF": +0.004},
        ),
        (
            "联合情景3: 2024.08 日元套息交易踩踏",
            "美债避险-30bp + 中债-8bp + USDJPY-5.5%/银-6.5%/金-2.0%/AUD-4.0%/USDCNY-1.0%",
            -8.0, +5.0, -30.0,
            {"XAU_USD": -0.020, "SHFE_AU": -0.028, "XAG_USD": -0.065, "SHFE_AG": -0.072,
             "USDCNY": -0.010, "USDCNH": -0.012, "EURUSD": +0.012, "USDJPY": -0.055,
             "GBPUSD": -0.015, "AUDUSD": -0.040, "USDCAD": +0.015, "USDCHF": -0.035},
        ),
        (
            "联合情景4: 美联储超预期鹰派 + 人民币急贬",
            "美债急跌(+35bp) + 中债+5bp + 金-4%/银-7.5% + USDCNY+2.0%(沪金沪银获汇兑缓冲)",
            +5.0, +8.0, +35.0,
            {"XAU_USD": -0.040, "SHFE_AU": -0.020, "XAG_USD": -0.075, "SHFE_AG": -0.055,
             "USDCNY": +0.020, "USDCNH": +0.024, "EURUSD": -0.028, "USDJPY": +0.032,
             "GBPUSD": -0.025, "AUDUSD": -0.030, "USDCAD": +0.022, "USDCHF": +0.024},
        ),
    ]

    out: list[UnifiedFICCStressResult] = []
    for name, desc, rates_bp, credit_bp, ust_bp, mfx_shocks in specs:
        cn_b_pnl = ust_pnl = m_pnl = f_pnl = 0.0
        for pos in open_positions:
            meta = inst_meta.get(pos.code, {})
            if pos.domain == "cn_bond":
                dur = float(meta.get("mod_duration", 5.0))
                is_cr = meta.get("asset_class", "") in ("credit_mtn", "credit_lgfv", "bank_t2")
                dy_bp = credit_bp if is_cr else rates_bp
                cn_b_pnl += pos.notional_cny * (-dur * (dy_bp / 10_000.0))
            elif pos.domain == "us_treasury":
                dur = float(meta.get("mod_duration", 7.9))
                ust_pnl += pos.notional_cny * (-dur * (ust_bp / 10_000.0))
            elif pos.code in ("XAU_USD", "SHFE_AU", "XAG_USD", "SHFE_AG"):
                m_pnl += pos.notional_cny * mfx_shocks.get(pos.code, 0.0)
            else:
                f_pnl += pos.notional_cny * mfx_shocks.get(pos.code, 0.0)
        tot = cn_b_pnl + ust_pnl + m_pnl + f_pnl
        out.append(UnifiedFICCStressResult(
            name=name, description=desc,
            pnl_pct=tot / max(equity_cny, 1.0),
            pnl_wan_cny=tot / 1e4,
            cn_bond_pnl_wan=cn_b_pnl / 1e4,
            ust_pnl_wan=ust_pnl / 1e4,
            metal_pnl_wan=m_pnl / 1e4,
            fx_pnl_wan=f_pnl / 1e4,
        ))
    return out


def compare_real_vs_shadow(
    shadow_nav_csv: Path,
    real_nav_csv: Path,
) -> dict[str, Any]:
    """Benchmark a real trading portfolio's daily/weekly/monthly NAV against the Shadow Reference Portfolio."""
    sh = pd.read_csv(shadow_nav_csv)
    sh["date"] = pd.to_datetime(sh["date"])
    sh = sh.set_index("date").sort_index()

    rl = pd.read_csv(real_nav_csv)
    d_col = next((c for c in rl.columns if str(c).strip().lower() in ("date", "日期")), rl.columns[0])
    n_col = next((c for c in rl.columns if str(c).strip().lower() in ("nav", "real_nav", "净值")), rl.columns[1])
    rl[d_col] = pd.to_datetime(rl[d_col])
    rl = rl.dropna(subset=[d_col]).drop_duplicates(subset=[d_col]).set_index(d_col).sort_index()

    common = sh.index.intersection(rl.index)
    if len(common) < 2:
        raise ValueError(f"Need at least 2 overlapping dates between real NAV and shadow NAV (found {len(common)}).")

    sh_nav = sh.loc[common, "nav"].astype(float)
    rl_nav = pd.to_numeric(rl.loc[common, n_col], errors="coerce").astype(float)
    sh_nav = sh_nav / sh_nav.iloc[0]
    rl_nav = rl_nav / rl_nav.iloc[0]

    sh_r = sh_nav.pct_change(fill_method=None).dropna()
    rl_r = rl_nav.pct_change(fill_method=None).dropna()
    active_r = rl_r - sh_r

    elapsed_years = max((common[-1] - common[0]).days / 365.25, 1.0 / 250.0)
    periods_per_year = float(np.clip(len(active_r) / elapsed_years, 1.0, 252.0))

    te_ann = float(active_r.std(ddof=1) * math.sqrt(periods_per_year)) if len(active_r) > 2 else 0.0
    active_ann = float(active_r.mean() * periods_per_year)
    ir = active_ann / te_ann if te_ann > 1e-9 else 0.0
    rel_curve = rl_nav / sh_nav
    max_rel_dd = float((rel_curve / rel_curve.cummax() - 1.0).min())

    return {
        "overlap_days": int(len(common)),
        "start_date": str(common[0].date()),
        "end_date": str(common[-1].date()),
        "shadow_cum_return_pct": round(float((sh_nav.iloc[-1] - 1.0) * 100.0), 3),
        "real_cum_return_pct": round(float((rl_nav.iloc[-1] - 1.0) * 100.0), 3),
        "active_cum_alpha_bps": round(float((rl_nav.iloc[-1] - sh_nav.iloc[-1]) * 10_000.0), 1),
        "annualized_active_alpha_pct": round(active_ann * 100.0, 3),
        "annualized_tracking_error_pct": round(te_ann * 100.0, 3),
        "information_ratio": round(ir, 3),
        "max_relative_drawdown_pct": round(max_rel_dd * 100.0, 3),
    }
