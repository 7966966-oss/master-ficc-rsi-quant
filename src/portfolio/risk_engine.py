"""Unified Institutional FICC Risk Engine: Holdings-Based VaR/CVaR, MRC%, Greeks, 6-Scenario Stress & Real-vs-Shadow Compare."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import ALL_SLEEVES, FX_USD_SIGN, MasterRiskConfig, SleeveId
from src.data.bridge import MasterFICCPanel
from src.portfolio.shadow_oms import OpenPosition, ShadowPortfolioRunResult, compute_margin_and_funding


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
    var95_daily_pct: float                # Forward-looking Holdings-Based Historical Simulation 95% VaR
    var95_daily_wan_cny: float
    cvar95_daily_pct: float               # Holdings-Based 95% Conditional VaR (Expected Shortfall)
    cvar95_daily_wan_cny: float
    var99_daily_pct: float                # Holdings-Based 99% VaR
    var99_daily_wan_cny: float
    bond_dv01_wan_per_bp: float           # China Bond DV01 (万元/bp)
    bond_portfolio_duration: float        # China Bond portfolio contribution duration (组合贡献久期, years)
    ust_dv01_wan_per_bp: float            # US Treasury DV01 (万元/bp)
    ust_portfolio_duration: float         # US Treasury portfolio contribution duration (组合贡献久期, years)
    total_bond_dv01_wan_per_bp: float     # Combined CN + US Bond DV01 (万元/bp)
    total_bond_portfolio_duration: float  # Combined CN + US Bond portfolio contribution duration (years)
    gold_net_delta_wan_per_1pct: float
    silver_net_delta_wan_per_1pct: float
    fx_net_usdcny_delta_wan_per_1pct: float
    fx_g10_gross_wan: float
    margin_utilization_pct: float
    gross_leverage: float
    sleeve_corr_matrix: pd.DataFrame
    sleeve_risk_contrib_pct: dict[SleeveId, float]
    stress_scenarios: list[UnifiedFICCStressResult]
    fx_net_usd_delta_wan_per_1pct: float = 0.0   # Exact USD directional Delta across ALL FX pairs via FX_USD_SIGN
    realized_var95_daily_pct: float = 0.0        # Secondary trailing realized NAV 95% VaR for reference
    var_method: str = "holdings_hist_sim_250d"


def compute_unified_ficc_risk(
    panel: MasterFICCPanel,
    shadow: ShadowPortfolioRunResult,
    master_weights_latest: pd.Series,
    risk: MasterRiskConfig,
) -> UnifiedRiskSnapshot:
    """Compute holdings-based VaR/CVaR, holdings-based MRC%, CN+US Bond DV01, cross-asset Greeks & 6 stress scenarios."""
    eq = max(float(shadow.final_equity_cny), 1.0)

    # Trailing realized NAV VaR (kept as secondary diagnostic)
    r_realized = shadow.nav_history["daily_return"].dropna().to_numpy(dtype=float)
    if len(r_realized) >= 20:
        realized_var95 = float(max(0.0, -np.percentile(r_realized, 5)))
    elif len(r_realized) > 2:
        realized_var95 = float(max(0.0, norm.ppf(0.95) * float(np.std(r_realized, ddof=1))))
    else:
        realized_var95 = 0.0

    # --- 1. Holdings-Based Historical Simulation VaR / CVaR (250d trailing instrument returns) ---
    ret_hist = panel.instrument_returns_cny.loc[:shadow.end_date].tail(250).fillna(0.0)
    w_by_code: dict[str, float] = {}
    w_by_sleeve_code: dict[SleeveId, dict[str, float]] = {sk: {} for sk in ALL_SLEEVES}
    for pos in shadow.open_positions:
        w_p = float(pos.notional_cny) / eq
        w_by_code[pos.code] = w_by_code.get(pos.code, 0.0) + w_p
        w_by_sleeve_code[pos.sleeve][pos.code] = w_by_sleeve_code[pos.sleeve].get(pos.code, 0.0) + w_p

    valid_codes = [c for c in w_by_code if c in ret_hist.columns and abs(w_by_code[c]) > 1e-9]
    if not valid_codes:
        var95 = var99 = cvar95 = 0.0
        var_method = "holdings_flat_cash"
    elif len(ret_hist) >= 20:
        w_vec_inst = np.array([w_by_code[c] for c in valid_codes], dtype=float)
        sim_port_r = ret_hist[valid_codes].to_numpy(dtype=float) @ w_vec_inst
        var95 = float(max(0.0, -np.percentile(sim_port_r, 5)))
        var99 = float(max(0.0, -np.percentile(sim_port_r, 1)))
        tail95 = sim_port_r[sim_port_r <= -var95]
        cvar95 = float(max(var95, -np.mean(tail95))) if len(tail95) else var95
        var_method = f"holdings_hist_sim_{len(ret_hist)}d"
    else:
        w_vec_inst = np.array([w_by_code[c] for c in valid_codes], dtype=float)
        sim_port_r = ret_hist[valid_codes].to_numpy(dtype=float) @ w_vec_inst
        sd = float(np.std(sim_port_r, ddof=1)) if len(sim_port_r) > 2 else 0.004
        var95 = float(max(0.0, norm.ppf(0.95) * sd))
        var99 = float(max(0.0, norm.ppf(0.99) * sd))
        cvar95 = var95 * 1.25
        var_method = "holdings_parametric"

    # --- 2. Cross-Asset Greeks & Shared Single-Source-of-Truth Margin Utilization ---
    cn_bond_dv01_cny = 0.0
    ust_dv01_cny = 0.0
    gold_net_cny = 0.0
    silver_net_cny = 0.0
    usdcny_net_cny = 0.0
    fx_usd_net_cny = 0.0
    g10_gross_cny = 0.0
    gross_cny = 0.0

    for pos in shadow.open_positions:
        meta = panel.instrument_meta.get(pos.code, {})
        gross_cny += abs(pos.notional_cny)
        if pos.domain == "cn_bond":
            dur = float(meta.get("mod_duration", 5.0))
            cn_bond_dv01_cny += pos.notional_cny * dur * 0.0001
        elif pos.domain == "us_treasury":
            dur = float(meta.get("mod_duration", 6.85))
            ust_dv01_cny += pos.notional_cny * dur * 0.0001
        elif pos.code in ("XAU_USD", "SHFE_AU") or pos.report_group == "贵金属-黄金":
            gold_net_cny += pos.notional_cny
        elif pos.code in ("XAG_USD", "SHFE_AG") or pos.report_group == "贵金属-白银":
            silver_net_cny += pos.notional_cny
        else:
            usd_sign = float(FX_USD_SIGN.get(pos.code, 1.0))
            fx_usd_net_cny += pos.notional_cny * usd_sign
            if pos.code in ("USDCNY", "USDCNH"):
                usdcny_net_cny += pos.notional_cny
            else:
                g10_gross_cny += abs(pos.notional_cny)

    funding = compute_margin_and_funding(shadow.open_positions, panel.instrument_meta, eq)

    # --- 3. 6x6 Realized Correlation Matrix & Exact Holdings-Based Sleeve MRC% ---
    s_ret_win = panel.sleeve_returns_cny.loc[shadow.start_date : shadow.end_date][list(ALL_SLEEVES)].fillna(0.0)
    corr_mat = s_ret_win.corr().fillna(0.0)

    mrc_dict: dict[SleeveId, float] = {}
    if len(ret_hist) >= 20 and valid_codes:
        sleeve_sim_r: dict[SleeveId, np.ndarray] = {}
        port_sim = np.zeros(len(ret_hist), dtype=float)
        for sk in ALL_SLEEVES:
            sk_codes = [c for c in w_by_sleeve_code[sk] if c in ret_hist.columns and abs(w_by_sleeve_code[sk][c]) > 1e-9]
            if sk_codes:
                sv = np.array([w_by_sleeve_code[sk][c] for c in sk_codes], dtype=float)
                sr = ret_hist[sk_codes].to_numpy(dtype=float) @ sv
            else:
                sr = np.zeros(len(ret_hist), dtype=float)
            sleeve_sim_r[sk] = sr
            port_sim += sr
        port_var = float(np.var(port_sim, ddof=1))
        if port_var > 1e-12:
            for sk in ALL_SLEEVES:
                cov_sk = float(np.cov(sleeve_sim_r[sk], port_sim, ddof=1)[0, 1])
                mrc_dict[sk] = float((cov_sk / port_var) * 100.0)
        else:
            eq_share = 100.0 / len(ALL_SLEEVES)
            for sk in ALL_SLEEVES:
                mrc_dict[sk] = eq_share
    else:
        cov_ann = (s_ret_win.cov().fillna(0.0) * risk.trading_days_per_year).to_numpy(dtype=float)
        w_vec = np.array([float(master_weights_latest.get(sk, 0.0)) for sk in ALL_SLEEVES], dtype=float)
        port_var = float(w_vec @ cov_ann @ w_vec)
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
        margin_utilization_pct=float(funding["margin_utilization_pct"]),
        gross_leverage=gross_cny / eq,
        sleeve_corr_matrix=corr_mat,
        sleeve_risk_contrib_pct=mrc_dict,
        stress_scenarios=stresses,
        fx_net_usd_delta_wan_per_1pct=(fx_usd_net_cny * 0.01) / 1e4,
        realized_var95_daily_pct=realized_var95,
        var_method=var_method,
    )


def _run_unified_stress_tests(
    open_positions: list[OpenPosition],
    inst_meta: dict[str, dict[str, Any]],
    equity_cny: float,
) -> list[UnifiedFICCStressResult]:
    """Run 6 unified FICC stress scenarios (4 historical + 2 adversarial) with convexity & FX translation."""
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
            "美债避险-30bp + 中债利率-8bp/信用+5bp + USDJPY-5.5%/银-6.5%/金-2.0%/AUD-4.0%/USDCNY-1.0%",
            -8.0, +5.0, -30.0,
            {"XAU_USD": -0.020, "SHFE_AU": -0.028, "XAG_USD": -0.065, "SHFE_AG": -0.072,
             "USDCNY": -0.010, "USDCNH": -0.012, "EURUSD": +0.012, "USDJPY": -0.055,
             "GBPUSD": -0.015, "AUDUSD": -0.040, "USDCAD": +0.015, "USDCHF": -0.035},
        ),
        (
            "联合情景4: 美联储超预期鹰派 + 人民币急贬",
            "美债急跌(+35bp) + 中债利率+5bp/信用+8bp + 金-4%/银-7.5% + USDCNY+2.0%(沪金沪银获汇兑缓冲)",
            +5.0, +8.0, +35.0,
            {"XAU_USD": -0.040, "SHFE_AU": -0.020, "XAG_USD": -0.075, "SHFE_AG": -0.055,
             "USDCNY": +0.020, "USDCNH": +0.024, "EURUSD": -0.028, "USDJPY": +0.032,
             "GBPUSD": -0.025, "AUDUSD": -0.030, "USDCAD": +0.022, "USDCHF": +0.024},
        ),
        (
            "联合情景5: 美元暴跌 + 金银空头逼空 (对抗情景)",
            "美债-20bp + 中债利率-5bp/信用+0bp + 金+8.5%/银+14.0% + USDCNY-2.2%/EUR+3.5%/JPY-4.0%",
            -5.0, 0.0, -20.0,
            {"XAU_USD": +0.085, "SHFE_AU": +0.062, "XAG_USD": +0.140, "SHFE_AG": +0.115,
             "USDCNY": -0.022, "USDCNH": -0.025, "EURUSD": +0.035, "USDJPY": -0.040,
             "GBPUSD": +0.030, "AUDUSD": +0.042, "USDCAD": -0.025, "USDCHF": -0.032},
        ),
        (
            "联合情景6: 中美利率同步熊市 + 滞胀冲击 (对抗情景)",
            "中债利率+35bp/信用+50bp + 美债+45bp + 金+3.0%/银+2.0% + USDCNY+1.5%",
            +35.0, +50.0, +45.0,
            {"XAU_USD": +0.030, "SHFE_AU": +0.045, "XAG_USD": +0.020, "SHFE_AG": +0.035,
             "USDCNY": +0.015, "USDCNH": +0.018, "EURUSD": -0.018, "USDJPY": +0.025,
             "GBPUSD": -0.015, "AUDUSD": -0.020, "USDCAD": +0.014, "USDCHF": +0.010},
        ),
    ]

    out: list[UnifiedFICCStressResult] = []
    for name, desc, rates_bp, credit_bp, ust_bp, mfx_shocks in specs:
        fx_cny_shock = float(mfx_shocks.get("USDCNY", 0.0))
        cn_b_pnl = ust_pnl = m_pnl = f_pnl = 0.0
        for pos in open_positions:
            meta = inst_meta.get(pos.code, {})
            if pos.domain == "cn_bond":
                dur = float(meta.get("mod_duration", 5.0))
                conv = float(meta.get("convexity", dur * dur))
                is_cr = meta.get("asset_class", "") in ("credit_mtn", "credit_lgfv", "bank_t2")
                dy = (credit_bp if is_cr else rates_bp) / 10_000.0
                bond_ret = -dur * dy + 0.5 * conv * (dy ** 2)
                cn_b_pnl += pos.notional_cny * bond_ret
            elif pos.domain == "us_treasury":
                dur = float(meta.get("mod_duration", 6.85))
                conv = float(meta.get("convexity", dur * dur))
                dy = ust_bp / 10_000.0
                usd_ret = -dur * dy + 0.5 * conv * (dy ** 2)
                # Translate USD futures variation margin PnL to CNY base
                ust_pnl += pos.notional_cny * usd_ret * (1.0 + fx_cny_shock)
            elif pos.code in ("XAU_USD", "SHFE_AU", "XAG_USD", "SHFE_AG"):
                shk = float(mfx_shocks.get(pos.code, 0.0))
                if pos.code in ("XAU_USD", "XAG_USD"):
                    m_pnl += pos.notional_cny * shk * (1.0 + fx_cny_shock)
                else:
                    m_pnl += pos.notional_cny * shk
            else:
                shk = float(mfx_shocks.get(pos.code, 0.0))
                if pos.code in ("USDCNY", "USDCNH"):
                    f_pnl += pos.notional_cny * shk
                elif pos.code in ("USDJPY", "USDCAD", "USDCHF"):
                    # Exact USD return of USD/XXX pair: (1 - 1/(1+shk)) translated to CNY
                    usd_ret = 1.0 - 1.0 / max(1.0 + shk, 1e-6)
                    f_pnl += pos.notional_cny * usd_ret * (1.0 + fx_cny_shock)
                else:
                    f_pnl += pos.notional_cny * shk * (1.0 + fx_cny_shock)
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
    """Benchmark a real trading portfolio's daily/weekly/monthly/irregular NAV against the Shadow Reference Portfolio."""
    sh = pd.read_csv(shadow_nav_csv)
    sh["date"] = pd.to_datetime(sh["date"], errors="coerce")
    sh = sh.dropna(subset=["date"]).drop_duplicates(subset=["date"]).set_index("date").sort_index()
    sh["nav"] = pd.to_numeric(sh["nav"], errors="coerce")
    sh = sh[sh["nav"].notna() & (sh["nav"] > 0.0)]

    rl = pd.read_csv(real_nav_csv)
    d_col = next((c for c in rl.columns if str(c).strip().lower() in ("date", "日期")), rl.columns[0])
    n_col = next((c for c in rl.columns if str(c).strip().lower() in ("nav", "real_nav", "净值")), rl.columns[1])
    raw_rl_rows = len(rl)
    rl[d_col] = pd.to_datetime(rl[d_col], errors="coerce")
    rl[n_col] = pd.to_numeric(rl[n_col], errors="coerce")
    rl = rl.dropna(subset=[d_col, n_col])
    rl = rl[rl[n_col] > 0.0].drop_duplicates(subset=[d_col]).set_index(d_col).sort_index()
    dropped_real_dates = int(raw_rl_rows - len(rl))

    common = sh.index.intersection(rl.index)
    if len(common) < 2:
        raise ValueError(
            f"Need at least 2 valid overlapping dates (>0 NAV) between real NAV and shadow NAV (found {len(common)})."
        )

    sh_nav = sh.loc[common, "nav"].astype(float)
    rl_nav = rl.loc[common, n_col].astype(float)
    sh_nav = sh_nav / sh_nav.iloc[0]
    rl_nav = rl_nav / rl_nav.iloc[0]

    sh_r = sh_nav.pct_change(fill_method=None).dropna()
    rl_r = rl_nav.pct_change(fill_method=None).dropna()
    active_r = rl_r - sh_r

    # Exact irregular-interval time scaling: var(a_i / sqrt(dt_i)) = annualized variance!
    dt_days = pd.Series(common).diff().dt.days.iloc[1:].to_numpy(dtype=float)
    dt_years = np.maximum(dt_days / 365.25, 1.0 / 365.25)
    total_years = max(float(np.sum(dt_years)), 1.0 / 365.25)

    if len(active_r) >= 2:
        scaled_active = active_r.to_numpy(dtype=float) / np.sqrt(dt_years)
        te_ann = float(np.std(scaled_active, ddof=1))
    else:
        te_ann = 0.0

    active_ann = float(np.sum(active_r.to_numpy(dtype=float)) / total_years)
    ir = active_ann / te_ann if te_ann > 1e-9 else 0.0
    rel_curve = rl_nav / sh_nav
    max_rel_dd = float((rel_curve / np.maximum(1.0, rel_curve.cummax()) - 1.0).min())

    return {
        "overlap_days": int(len(common)),
        "dropped_real_dates": dropped_real_dates,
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
