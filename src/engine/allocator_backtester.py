"""Layer-2 Cross-Sleeve Meta-Allocator Compiler, CNY-Base Simulator & Anti-Cheat Evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import (
    ALL_SLEEVES,
    MasterAntiCheatConfig,
    MasterRiskConfig,
    MasterSplitConfig,
    SLEEVE_MARGIN_REQUIREMENT,
    SleeveId,
)
from src.data.bridge import MasterFICCPanel
from src.engine.auditor import audit_source_code, audit_zero_lookahead
from src.engine.metrics import (
    apply_calendar_rebalance_buffer,
    compute_deflated_sharpe,
    compute_return_stats,
)


@dataclass(frozen=True)
class MetaAllocatorSpec:
    allocator_id: str
    name: str
    family: str           # risk_parity | macro_regime_rp | adaptive_momentum_rp | fixed_anchor
    hypothesis: str
    code: str
    params: dict[str, float] = field(default_factory=dict)
    generation: int = 0
    parent_id: str | None = None
    mutation_note: str = "seed"


@dataclass(frozen=True)
class MasterPerformanceMetrics:
    n_days: int
    total_return: float
    cagr: float
    annual_vol: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    annual_turnover: float
    avg_total_weight: float
    collateral_carry_ann_pct: float
    rebal_cost_ann_pct: float
    dsr_prob: float


@dataclass(frozen=True)
class MasterBacktestTrace:
    sleeve_weights: pd.DataFrame          # 6-sleeve capital allocation weights
    net_returns: pd.Series                # Total CNY-base daily portfolio return
    sleeve_contribs: pd.DataFrame         # Daily CNY return contribution per sleeve
    collateral_carry: pd.Series           # Daily CNY money-market yield on unencumbered margin cash
    rebal_cost: pd.Series                 # Daily cross-sleeve rebalance friction
    turnover: pd.Series
    metrics: MasterPerformanceMetrics


@dataclass(frozen=True)
class MetaAllocatorEvalResult:
    allocator_id: str
    family: str
    passed_audit: bool
    promoted: bool
    fitness_score: float
    dev_metrics: MasterPerformanceMetrics | None
    wf_metrics: MasterPerformanceMetrics | None
    wf_2x_metrics: MasterPerformanceMetrics | None
    plateau_retention: float
    wf_win_window_ratio: float
    rejection_reasons: list[str] = field(default_factory=list)
    diagnostic_summary: str = ""
    max_asset_class_mrc_pct: float = 0.0
    wf_excess_returns: pd.Series | None = None


# --- Strictly Causal Cross-Sleeve Primitives ---
def apply_rebalance_buffer(weights: pd.DataFrame, rebal_freq: int = 10, buffer_l1: float = 0.08) -> pd.DataFrame:
    return apply_calendar_rebalance_buffer(weights, rebal_freq=rebal_freq, buffer_l1=buffer_l1)


def inverse_vol_weights(sleeve_rets: pd.DataFrame, vol_window: int = 60, floor_vol: float = 0.015) -> pd.DataFrame:
    w = max(15, int(vol_window))
    vol = (sleeve_rets.rolling(w, min_periods=max(10, w // 3)).std() * np.sqrt(250.0)).clip(lower=floor_vol).fillna(0.06)
    inv = 1.0 / vol
    return inv.div(inv.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(1.0 / len(sleeve_rets.columns))


def corr_adjusted_risk_parity(sleeve_rets: pd.DataFrame, vol_window: int = 60, corr_window: int = 90) -> pd.DataFrame:
    """Strictly causal correlation-penalized Risk Parity (gives higher budget to orthogonal sleeves!)."""
    w_iv = inverse_vol_weights(sleeve_rets, vol_window=vol_window)
    cw = max(20, int(corr_window))
    cols = list(sleeve_rets.columns)
    arr = sleeve_rets.fillna(0.0).to_numpy(dtype=float)
    iv_arr = w_iv.to_numpy(dtype=float)
    out = np.zeros_like(iv_arr)
    n, k = arr.shape
    for i in range(n):
        if i < cw - 1:
            out[i] = iv_arr[i]
            continue
        sub = arr[i - cw + 1 : i + 1]
        sd = np.std(sub, axis=0)
        if np.any(sd < 1e-8):
            out[i] = iv_arr[i]
            continue
        cmat = np.corrcoef(sub, rowvar=False)
        cmat = np.nan_to_num(cmat, nan=0.0)
        avg_pos_corr = np.clip((np.sum(np.maximum(0.0, cmat), axis=1) - 1.0) / max(1, k - 1), 0.0, 0.9)
        adj = iv_arr[i] / (1.0 + 0.85 * avg_pos_corr)
        s = float(np.sum(adj))
        out[i] = adj / s if s > 1e-9 else iv_arr[i]
    return pd.DataFrame(out, index=sleeve_rets.index, columns=cols)


def scale_to_target_vol(
    weights: pd.DataFrame,
    sleeve_rets: pd.DataFrame,
    target_vol: float = 0.048,
    vol_window: int = 45,
    max_total: float = 1.90,
) -> pd.DataFrame:
    """Scale 6-sleeve weights cleanly to hit Balanced All-Weather FICC target volatility."""
    w_win = max(15, int(vol_window))
    pr = (weights.shift(1).fillna(0.0) * sleeve_rets.fillna(0.0)).sum(axis=1)
    rv = (pr.rolling(w_win, min_periods=max(10, w_win // 2)).std() * np.sqrt(250.0)).clip(lower=0.012)
    scale = (float(target_vol) / rv).clip(lower=0.45, upper=float(max_total)).fillna(1.0)
    scaled = weights.mul(scale, axis=0)
    tot = scaled.abs().sum(axis=1)
    cap = np.where(tot > max_total, max_total / tot.clip(lower=1e-9), 1.0)
    return scaled.mul(cap, axis=0)


class CompiledMetaAllocator:
    def __init__(self, spec: MetaAllocatorSpec) -> None:
        # Enforce AST security & anti-lookahead audit BEFORE exec()!
        ast_r = audit_source_code(spec.code)
        if not ast_r.passed:
            raise ValueError(f"Meta-allocator AST audit failed: {ast_r.violations}")
        self.spec = spec
        self.allocator_id = spec.allocator_id
        self.family = spec.family
        self.params = dict(spec.params)
        ns = {
            "__builtins__": {
                "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": range,
                "float": float, "int": int, "bool": bool, "str": str, "dict": dict,
                "list": list, "tuple": tuple, "enumerate": enumerate, "zip": zip, "round": round,
            },
            "np": np,
            "pd": pd,
            "ALL_SLEEVES": ALL_SLEEVES,
            "apply_rebalance_buffer": apply_rebalance_buffer,
            "inverse_vol_weights": inverse_vol_weights,
            "corr_adjusted_risk_parity": corr_adjusted_risk_parity,
            "scale_to_target_vol": scale_to_target_vol,
        }
        exec(spec.code, ns, ns)  # noqa: S102
        fn = ns.get("allocate_sleeves")
        if not callable(fn):
            raise ValueError("Allocator code must define `allocate_sleeves(panel, params)`.")
        self._fn = fn

    def generate_weights(self, panel: MasterFICCPanel) -> pd.DataFrame:
        raw = self._fn(panel, self.params)
        if not isinstance(raw, pd.DataFrame):
            raise TypeError("Allocator must return a DataFrame.")
        return raw.reindex(index=panel.dates, columns=list(ALL_SLEEVES)).fillna(0.0).astype(float)

    def clone_with_params(self, new_params: dict[str, float]) -> CompiledMetaAllocator:
        sp = MetaAllocatorSpec(
            allocator_id=self.spec.allocator_id, name=self.spec.name, family=self.spec.family,
            hypothesis=self.spec.hypothesis, code=self.spec.code, params=dict(new_params),
            generation=self.spec.generation, parent_id=self.spec.parent_id, mutation_note=self.spec.mutation_note,
        )
        return CompiledMetaAllocator(sp)


def enforce_master_sleeve_constraints(raw_w: pd.DataFrame, risk: MasterRiskConfig) -> pd.DataFrame:
    """Project each row onto {w: min_w <= w_i <= max_w, sum(w) <= max_total} without ever breaching min_w."""
    w = raw_w.reindex(columns=list(ALL_SLEEVES)).fillna(0.0).replace([np.inf, -np.inf], 0.0)
    lo = float(risk.min_sleeve_weight)
    hi = float(risk.max_sleeve_weight)
    cap_tot = float(risk.max_total_sleeve_weight)
    k = len(ALL_SLEEVES)
    if lo * k > cap_tot + 1e-9:
        lo = cap_tot / k

    arr = np.clip(w.to_numpy(dtype=float), lo, hi)
    # Exact water-filling / box-constrained reduction ONLY on excess above `lo` when row sum > cap_tot
    row_sums = arr.sum(axis=1)
    over = row_sums > cap_tot
    if np.any(over):
        excess_above_lo = np.maximum(arr[over] - lo, 0.0)
        budget_above_lo = max(0.0, cap_tot - lo * k)
        sum_ex = excess_above_lo.sum(axis=1, keepdims=True)
        scale = np.where(sum_ex > 1e-12, budget_above_lo / np.maximum(sum_ex, 1e-12), 0.0)
        arr[over] = lo + excess_above_lo * scale
    return pd.DataFrame(arr, index=w.index, columns=list(ALL_SLEEVES))


def compute_master_dsr(returns: pd.Series, n_trials: int, sharpe_trials_std_daily: float = 0.02) -> float:
    return compute_deflated_sharpe(returns, n_trials=n_trials, sharpe_trials_std_daily=sharpe_trials_std_daily)


def compute_master_metrics(
    net_returns: pd.Series,
    turnover: pd.Series,
    total_weight: pd.Series,
    collateral_carry: pd.Series,
    rebal_cost: pd.Series,
    dr007_series: pd.Series,
    n_trials: int = 1,
    trading_days: float = 250.0,
    sharpe_trials_std_daily: float = 0.02,
) -> MasterPerformanceMetrics:
    r = net_returns.fillna(0.0)
    n = len(r)
    if n < 5:
        return MasterPerformanceMetrics(n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    st = compute_return_stats(
        returns=r,
        dr007_series=dr007_series,
        is_excess_return=False,
        n_trials=n_trials,
        sharpe_trials_std_daily=sharpe_trials_std_daily,
        fallback_ppy=trading_days,
    )
    ppy = st["ppy"]
    return MasterPerformanceMetrics(
        n_days=n,
        total_return=st["total_return"],
        cagr=st["cagr"],
        annual_vol=st["annual_vol"],
        sharpe=st["sharpe"],
        sortino=st["sortino"],
        calmar=st["calmar"],
        max_drawdown=st["max_drawdown"],
        annual_turnover=float(turnover.fillna(0.0).mean() * ppy),
        avg_total_weight=float(total_weight.fillna(0.0).mean()),
        collateral_carry_ann_pct=float(collateral_carry.fillna(0.0).mean() * ppy * 100.0),
        rebal_cost_ann_pct=float(rebal_cost.fillna(0.0).mean() * ppy * 100.0),
        dsr_prob=st["dsr_prob"],
    )


def simulate_master_ficc_portfolio(
    raw_weights: pd.DataFrame,
    panel: MasterFICCPanel,
    risk: MasterRiskConfig,
    cost_multiplier: float = 1.0,
    n_trials: int = 1,
    sharpe_trials_std_daily: float = 0.02,
) -> MasterBacktestTrace:
    """Simulate CNY-base 6-Sleeve Master FICC Portfolio with ACT/365 idle-margin DR007 cash carry."""
    w = enforce_master_sleeve_constraints(raw_weights, risk=risk)
    w_exec = w.shift(1).fillna(0.0)
    dw = w_exec.diff().fillna(w_exec.abs()).abs()

    s_rets = panel.sleeve_returns_2x_cny if cost_multiplier >= 1.99 else panel.sleeve_returns_cny
    contribs = w_exec * s_rets.reindex(index=panel.dates, columns=list(ALL_SLEEVES)).fillna(0.0)

    # Idle CNY collateral cash backing margin sleeves earns DR007 - haircut (ACT/365, strictly causal shift(1))
    # Note: cn_bond_pm & cn_bond_rv have SLEEVE_MARGIN_REQUIREMENT=1.00 so their internal DR007 is never double-counted.
    margin_vec = pd.Series({k: SLEEVE_MARGIN_REQUIREMENT[k] for k in ALL_SLEEVES})
    margin_used = (w_exec.mul(margin_vec, axis=1)).sum(axis=1)
    idle_cash_wt = (1.0 - margin_used).clip(lower=0.0, upper=1.0)
    dt_days = pd.DatetimeIndex(panel.dates).to_series().diff().dt.days.fillna(1.0).clip(lower=1.0, upper=10.0)
    yf_s = pd.Series(dt_days.to_numpy(dtype=float) / 365.0, index=panel.dates)
    dr007_lag = panel.macro["DR007"].shift(1).ffill().fillna(1.80)
    coll_rate = ((dr007_lag - risk.collateral_haircut_bps / 100.0).clip(lower=0.5) / 100.0) * yf_s
    coll_carry = idle_cash_wt * coll_rate
    if len(coll_carry) > 0:
        coll_carry.iloc[0] = 0.0

    rebal_cost = -dw.sum(axis=1) * ((risk.rebalance_cost_bps * float(cost_multiplier)) / 10_000.0)
    net_r = (contribs.sum(axis=1) + coll_carry + rebal_cost).clip(-0.15, 0.15)
    turnover = dw.sum(axis=1)
    tot_w = w_exec.sum(axis=1)

    metrics = compute_master_metrics(
        net_returns=net_r, turnover=turnover, total_weight=tot_w,
        collateral_carry=coll_carry, rebal_cost=rebal_cost,
        dr007_series=panel.macro["DR007"], n_trials=n_trials,
        trading_days=risk.trading_days_per_year,
        sharpe_trials_std_daily=sharpe_trials_std_daily,
    )
    return MasterBacktestTrace(
        sleeve_weights=w, net_returns=net_r, sleeve_contribs=contribs,
        collateral_carry=coll_carry, rebal_cost=rebal_cost, turnover=turnover, metrics=metrics,
    )


def _compute_wf_max_asset_class_mrc(
    trace: MasterBacktestTrace,
    visible: MasterFICCPanel,
    wf_start: str,
    wf_end: str,
) -> float:
    """Compute maximum single asset-class Marginal Risk Contribution (Bonds / Metals / FX) over WF."""
    s_ret = visible.sleeve_returns_cny.loc[wf_start:wf_end][list(ALL_SLEEVES)].fillna(0.0)
    w_mean = trace.sleeve_weights.loc[wf_start:wf_end][list(ALL_SLEEVES)].mean(axis=0).to_numpy(dtype=float)
    if len(s_ret) < 20:
        return 0.0
    cov = s_ret.cov().fillna(0.0).to_numpy(dtype=float)
    port_var = float(w_mean @ cov @ w_mean)
    if port_var <= 1e-12:
        return 0.0
    comp_var = w_mean * (cov @ w_mean)
    mrc = {sk: float((comp_var[i] / port_var) * 100.0) for i, sk in enumerate(ALL_SLEEVES)}
    bonds_mrc = mrc["cn_bond_pm"] + mrc["cn_bond_rv"] + mrc["us_treasury"]
    metals_mrc = mrc["gold"] + mrc["silver"]
    fx_mrc = mrc["fx"]
    return max(bonds_mrc, metals_mrc, fx_mrc)


def compute_meta_fitness(
    dev_sr: float,
    wf_sr: float,
    wf_2x_sr: float,
    wf_vol: float,
    plateau: float,
    win_ratio: float,
    dsr_prob: float,
    n_params: int,
    risk: MasterRiskConfig,
    anti_cheat: MasterAntiCheatConfig,
    family: str = "",
) -> float:
    """Balanced Dev+WF fitness function with fair complexity & feasible target-vol deviation penalties."""
    vol_dev_pen = max(0.0, abs(wf_vol - risk.target_annual_vol) - 0.015) * 3.5
    # Prevent fixed_anchor from gaming complexity penalty by hiding 6 static sleeve weights in code
    eff_params = max(n_params, 6) if family == "fixed_anchor" else n_params
    return float(
        0.35 * dev_sr
        + 0.35 * wf_sr
        + 0.30 * wf_2x_sr
        + 0.20 * plateau
        + 0.15 * win_ratio
        + 0.15 * dsr_prob
        - vol_dev_pen
        - anti_cheat.complexity_penalty_per_param * eff_params
    )


def evaluate_meta_allocator_for_rsi(
    allocator: CompiledMetaAllocator | MetaAllocatorSpec,
    panel: MasterFICCPanel,
    splits: MasterSplitConfig,
    risk: MasterRiskConfig,
    anti_cheat: MasterAntiCheatConfig,
    n_trials_so_far: int,
    source_code: str = "",
) -> MetaAllocatorEvalResult:
    """Ironclad sandbox evaluation strictly on Dev + Walk-Forward (Shadow Holdout >= 2025-01-01 hidden!)."""
    if isinstance(allocator, MetaAllocatorSpec):
        spec = allocator
        code_to_audit = source_code or spec.code
        aid, fam, params_dict = spec.allocator_id, spec.family, dict(spec.params)
    else:
        spec = allocator.spec
        code_to_audit = source_code or spec.code
        aid, fam, params_dict = allocator.allocator_id, allocator.family, dict(allocator.params)

    # 1. Static AST audit strictly BEFORE compiling/executing code
    if anti_cheat.enforce_ast_audit and code_to_audit:
        ast_r = audit_source_code(code_to_audit)
        if not ast_r.passed:
            return MetaAllocatorEvalResult(
                aid, fam, False, False, -99.0,
                None, None, None, 0.0, 0.0, ast_r.violations, f"AST failed: {ast_r.violations}",
            )

    if len(params_dict) > anti_cheat.max_params:
        reason = f"TOO_MANY_PARAMS({len(params_dict)}>{anti_cheat.max_params})"
        return MetaAllocatorEvalResult(
            aid, fam, False, False, -99.0,
            None, None, None, 0.0, 0.0, [reason], f"Param cap failed: {reason}",
        )

    try:
        compiled = CompiledMetaAllocator(spec) if isinstance(allocator, MetaAllocatorSpec) else allocator
    except Exception as exc:
        return MetaAllocatorEvalResult(
            aid, fam, False, False, -99.0,
            None, None, None, 0.0, 0.0, [f"COMPILE_ERROR: {exc}"], f"Compile failed: {exc}",
        )

    visible = panel.slice_dates(splits.start_date, splits.wf_end)
    if anti_cheat.enforce_prefix_truncation_test:
        dyn = audit_zero_lookahead(compiled.generate_weights, visible, probe_count=anti_cheat.prefix_probe_count)
        if not dyn.passed:
            return MetaAllocatorEvalResult(
                aid, fam, False, False, -99.0,
                None, None, None, 0.0, 0.0, dyn.violations, f"Lookahead failed: {dyn.violations}",
            )

    raw_w = compiled.generate_weights(visible)
    t1 = simulate_master_ficc_portfolio(raw_w, visible, risk=risk, cost_multiplier=1.0, n_trials=n_trials_so_far)
    t2 = simulate_master_ficc_portfolio(raw_w, visible, risk=risk, cost_multiplier=risk.stress_cost_multiplier, n_trials=n_trials_so_far)

    wf_start = str((pd.Timestamp(splits.dev_end) + pd.Timedelta(days=1)).date())
    dr = visible.macro["DR007"]

    def _sub(tr: MasterBacktestTrace, s: str, e: str, nt: int) -> MasterPerformanceMetrics:
        sl = slice(s, e)
        return compute_master_metrics(
            tr.net_returns.loc[sl], tr.turnover.loc[sl], tr.sleeve_weights.shift(1).fillna(0.0).sum(axis=1).loc[sl],
            tr.collateral_carry.loc[sl], tr.rebal_cost.loc[sl], dr.loc[sl], n_trials=nt, trading_days=risk.trading_days_per_year,
        )

    dev_m = _sub(t1, splits.start_date, splits.dev_end, 1)
    wf_m = _sub(t1, wf_start, splits.wf_end, n_trials_so_far)
    wf_2x = _sub(t2, wf_start, splits.wf_end, n_trials_so_far)

    wf_r = t1.net_returns.loc[wf_start : splits.wf_end]
    wf_dt_days = pd.DatetimeIndex(wf_r.index).to_series().diff().dt.days.fillna(1.0).clip(lower=1.0, upper=10.0)
    wf_rf = (dr.reindex(wf_r.index).ffill().fillna(1.80) / 100.0) * pd.Series(wf_dt_days.to_numpy(dtype=float) / 365.0, index=wf_r.index)
    wf_excess = wf_r - wf_rf

    # 6M rolling positive window consistency
    step = max(40, splits.wf_step_days)
    wins, tots = 0, 0
    for i in range(0, max(1, len(wf_r) - step // 2), step):
        seg = wf_r.iloc[i : i + step]
        if len(seg) >= 40:
            tots += 1
            if float(seg.mean()) > 0.0:
                wins += 1
    win_ratio = wins / tots if tots > 0 else 0.0

    # +/-10% parameter plateau stability across ALL non-bool numeric parameters (returns 0.0 if base_sr <= 0.15!)
    base_sr = wf_m.sharpe
    pert: list[float] = []
    if compiled.params and base_sr > 0.15:
        pct = anti_cheat.param_perturbation_pct
        for k, v in compiled.params.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or abs(float(v)) < 1e-6:
                continue
            if isinstance(v, int):
                step_i = max(1, int(round(abs(v) * pct)))
                cand_vals = (max(1, v - step_i), v + step_i)
            else:
                cand_vals = (float(v * (1.0 - pct)), float(v * (1.0 + pct)))
            for nv in cand_vals:
                pc = dict(compiled.params)
                pc[k] = nv
                try:
                    pt = simulate_master_ficc_portfolio(compiled.clone_with_params(pc).generate_weights(visible), visible, risk=risk, cost_multiplier=1.0)
                    pm = _sub(pt, wf_start, splits.wf_end, 1)
                    pert.append(pm.sharpe)
                except Exception:
                    pert.append(0.0)
    plateau = float(np.clip(np.median(pert) / max(base_sr, 1e-6), 0.0, 1.2)) if pert else 0.0

    max_mrc = _compute_wf_max_asset_class_mrc(t1, visible, wf_start, splits.wf_end)
    mrc_cap = min(float(risk.max_asset_class_mrc_pct), float(anti_cheat.max_asset_class_mrc_pct))

    reasons: list[str] = []
    if dev_m.sharpe < anti_cheat.min_dev_sharpe_promotion:
        reasons.append(f"LOW_DEV_SHARPE({dev_m.sharpe:.2f}<{anti_cheat.min_dev_sharpe_promotion:.2f})")
    if wf_m.sharpe < anti_cheat.min_wf_sharpe_promotion:
        reasons.append(f"LOW_WF_SHARPE({wf_m.sharpe:.2f}<{anti_cheat.min_wf_sharpe_promotion:.2f})")
    if wf_2x.sharpe < anti_cheat.min_wf_sharpe_promotion * 0.70:
        reasons.append(f"FAILED_2X_STRESS({wf_2x.sharpe:.2f})")
    if wf_m.max_drawdown < -0.10:
        reasons.append(f"EXCESSIVE_PORTFOLIO_DD({wf_m.max_drawdown:.1%})")
    if wf_m.dsr_prob < anti_cheat.min_dsr_promotion:
        reasons.append(f"LOW_DSR({wf_m.dsr_prob:.2f}<{anti_cheat.min_dsr_promotion:.2f})")
    if plateau < anti_cheat.min_plateau_retention:
        reasons.append(f"FAILED_PLATEAU({plateau:.2f}<{anti_cheat.min_plateau_retention:.2f})")
    if max_mrc > mrc_cap:
        reasons.append(f"EXCESSIVE_MRC({max_mrc:.1f}%>{mrc_cap:.1f}%)")

    fitness = compute_meta_fitness(
        dev_m.sharpe, wf_m.sharpe, wf_2x.sharpe, wf_m.annual_vol,
        plateau, win_ratio, wf_m.dsr_prob, len(compiled.params), risk, anti_cheat, family=fam,
    )
    promoted = len(reasons) == 0
    diag = (
        f"[MASTER FICC] Dev SR={dev_m.sharpe:.2f} | WF SR={wf_m.sharpe:.2f} "
        f"(CAGR={wf_m.cagr:+.1%}, Vol={wf_m.annual_vol:.1%}, MaxDD={wf_m.max_drawdown:.1%}, MaxMRC={max_mrc:.0f}%) | "
        f"2x SR={wf_2x.sharpe:.2f} | DSR={wf_m.dsr_prob:.0%} | Plateau={plateau:.0%}"
        + (f" | REJECT: {', '.join(reasons)}" if reasons else " | PROMOTED")
    )
    return MetaAllocatorEvalResult(
        aid, fam, True, promoted, float(fitness),
        dev_m, wf_m, wf_2x, plateau, win_ratio, reasons, diag,
        max_asset_class_mrc_pct=max_mrc, wf_excess_returns=wf_excess,
    )
