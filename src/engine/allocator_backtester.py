"""Layer-2 Cross-Sleeve Meta-Allocator Compiler, CNY-Base Simulator & Anti-Cheat Evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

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
    sleeve_weights: pd.DataFrame          # 5-sleeve capital allocation weights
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


# --- Strictly Causal Cross-Sleeve Primitives ---
def apply_rebalance_buffer(weights: pd.DataFrame, rebal_freq: int = 10, buffer_l1: float = 0.08) -> pd.DataFrame:
    freq = max(1, int(rebal_freq))
    buf = max(0.0, float(buffer_l1))
    arr = weights.fillna(0.0).to_numpy(dtype=float)
    out = np.zeros_like(arr)
    cur = np.zeros(arr.shape[1], dtype=float)
    for i in range(len(arr)):
        tgt = arr[i]
        if i == 0 or (i % freq == 0 and float(np.abs(tgt - cur).sum()) >= buf):
            cur = tgt.copy()
        out[i] = cur
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def inverse_vol_weights(sleeve_rets: pd.DataFrame, vol_window: int = 60, floor_vol: float = 0.025) -> pd.DataFrame:
    w = max(15, int(vol_window))
    vol = (sleeve_rets.rolling(w, min_periods=max(10, w // 3)).std() * np.sqrt(250.0)).clip(lower=floor_vol).fillna(0.08)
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
        if i < cw:
            out[i] = iv_arr[i]
            continue
        sub = arr[i - cw + 1 : i + 1]
        sd = np.std(sub, axis=0)
        if np.any(sd < 1e-8):
            out[i] = iv_arr[i]
            continue
        cmat = np.corrcoef(sub, rowvar=False)
        cmat = np.nan_to_num(cmat, nan=0.0)
        # Penalize average positive correlation with other sleeves
        avg_pos_corr = np.clip((np.sum(np.maximum(0.0, cmat), axis=1) - 1.0) / max(1, k - 1), 0.0, 0.9)
        adj = iv_arr[i] / (1.0 + 0.85 * avg_pos_corr)
        s = float(np.sum(adj))
        out[i] = adj / s if s > 1e-9 else iv_arr[i]
    return pd.DataFrame(out, index=sleeve_rets.index, columns=cols)


def scale_to_target_vol(
    weights: pd.DataFrame,
    sleeve_rets: pd.DataFrame,
    target_vol: float = 0.07,
    vol_window: int = 45,
    max_total: float = 1.80,
) -> pd.DataFrame:
    """Scale 5-sleeve weights cleanly to hit Balanced All-Weather FICC target volatility (6%-8%)."""
    w_win = max(15, int(vol_window))
    # Causal portfolio return under lagged weights
    pr = (weights.shift(1).fillna(0.0) * sleeve_rets.fillna(0.0)).sum(axis=1)
    rv = (pr.rolling(w_win, min_periods=max(10, w_win // 2)).std() * np.sqrt(250.0)).clip(lower=0.020)
    scale = (float(target_vol) / rv).clip(lower=0.45, upper=float(max_total)).fillna(1.0)
    scaled = weights.mul(scale, axis=0)
    tot = scaled.abs().sum(axis=1)
    cap = np.where(tot > max_total, max_total / tot.clip(lower=1e-9), 1.0)
    return scaled.mul(cap, axis=0)


class CompiledMetaAllocator:
    def __init__(self, spec: MetaAllocatorSpec) -> None:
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
    w = raw_w.reindex(columns=list(ALL_SLEEVES)).fillna(0.0).replace([np.inf, -np.inf], 0.0)
    # Sleeves are long-only risk-budget allocations (individual sleeves handle long/short internally)
    w = w.clip(lower=risk.min_sleeve_weight, upper=risk.max_sleeve_weight)
    tot = w.sum(axis=1)
    cap = np.where(tot > risk.max_total_sleeve_weight, risk.max_total_sleeve_weight / tot.clip(lower=1e-9), 1.0)
    return w.mul(cap, axis=0)


def compute_master_dsr(returns: pd.Series, n_trials: int, sharpe_trials_std_daily: float = 0.02) -> float:
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 30:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr_d = float(np.mean(r)) / sd
    skew = float(pd.Series(r).skew()) if n > 3 else 0.0
    kurt = float(pd.Series(r).kurt()) + 3.0 if n > 4 else 3.0
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt):
        kurt = 3.0
    t = max(1, int(n_trials))
    if t == 1:
        sr_star = 0.0
    else:
        g = 0.5772156649
        sr_star = sharpe_trials_std_daily * ((1.0 - g) * norm.ppf(1.0 - 1.0 / t) + g * norm.ppf(1.0 - 1.0 / (t * math.e)))
    denom = math.sqrt(max(1e-6, 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2)))
    return float(np.clip(norm.cdf((sr_d - sr_star) * math.sqrt(max(1.0, n - 1.0)) / denom), 0.0, 1.0))


def compute_master_metrics(
    net_returns: pd.Series,
    turnover: pd.Series,
    total_weight: pd.Series,
    collateral_carry: pd.Series,
    rebal_cost: pd.Series,
    dr007_series: pd.Series,
    n_trials: int = 1,
    trading_days: float = 250.0,
) -> MasterPerformanceMetrics:
    r = net_returns.fillna(0.0)
    n = len(r)
    if n < 5:
        return MasterPerformanceMetrics(n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    rf_daily = (dr007_series.reindex(r.index).ffill().fillna(1.80) / 100.0) / trading_days
    excess = r - rf_daily
    eq = (1.0 + r).cumprod()
    tot_ret = float(eq.iloc[-1] - 1.0)
    years = max(n / trading_days, 1e-6)
    cagr = float((max(eq.iloc[-1], 1e-9)) ** (1.0 / years) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(trading_days))
    sharpe = float((excess.mean() * trading_days) / vol) if vol > 1e-9 else 0.0
    down = excess[excess < 0.0]
    dvol = float(down.std(ddof=1) * math.sqrt(trading_days)) if len(down) > 5 else vol
    sortino = float((excess.mean() * trading_days) / dvol) if dvol > 1e-9 else 0.0
    dd = eq / eq.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0
    dsr = compute_master_dsr(excess, n_trials=n_trials)

    return MasterPerformanceMetrics(
        n_days=n,
        total_return=tot_ret,
        cagr=cagr,
        annual_vol=vol,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_dd,
        annual_turnover=float(turnover.fillna(0.0).mean() * trading_days),
        avg_total_weight=float(total_weight.fillna(0.0).mean()),
        collateral_carry_ann_pct=float(collateral_carry.fillna(0.0).mean() * trading_days * 100.0),
        rebal_cost_ann_pct=float(rebal_cost.fillna(0.0).mean() * trading_days * 100.0),
        dsr_prob=dsr,
    )


def simulate_master_ficc_portfolio(
    raw_weights: pd.DataFrame,
    panel: MasterFICCPanel,
    risk: MasterRiskConfig,
    cost_multiplier: float = 1.0,
    n_trials: int = 1,
) -> MasterBacktestTrace:
    """Simulate CNY-base 5-Sleeve Master FICC Portfolio with exact idle-margin DR007 cash carry."""
    w = enforce_master_sleeve_constraints(raw_weights, risk=risk)
    w_exec = w.shift(1).fillna(0.0)
    dw = w_exec.diff().fillna(w_exec.abs()).abs()

    s_rets = panel.sleeve_returns_2x_cny if cost_multiplier >= 1.99 else panel.sleeve_returns_cny
    contribs = w_exec * s_rets.reindex(index=panel.dates, columns=list(ALL_SLEEVES)).fillna(0.0)

    # Idle CNY collateral cash backing margin sleeves earns DR007 - haircut (strictly causal shift(1))
    margin_vec = pd.Series({k: SLEEVE_MARGIN_REQUIREMENT[k] for k in ALL_SLEEVES})
    margin_used = (w_exec.mul(margin_vec, axis=1)).sum(axis=1)
    idle_cash_wt = (1.0 - margin_used).clip(lower=0.0, upper=1.0)
    dr007_lag = panel.macro["DR007"].shift(1).ffill().fillna(1.80)
    coll_rate = ((dr007_lag - risk.collateral_haircut_bps / 100.0).clip(lower=0.5) / 100.0) / risk.trading_days_per_year
    coll_carry = idle_cash_wt * coll_rate

    rebal_cost = -dw.sum(axis=1) * ((risk.rebalance_cost_bps * float(cost_multiplier)) / 10_000.0)
    net_r = (contribs.sum(axis=1) + coll_carry + rebal_cost).clip(-0.15, 0.15)
    turnover = dw.sum(axis=1)
    tot_w = w_exec.sum(axis=1)

    metrics = compute_master_metrics(
        net_returns=net_r, turnover=turnover, total_weight=tot_w,
        collateral_carry=coll_carry, rebal_cost=rebal_cost,
        dr007_series=panel.macro["DR007"], n_trials=n_trials, trading_days=risk.trading_days_per_year,
    )
    return MasterBacktestTrace(
        sleeve_weights=w, net_returns=net_r, sleeve_contribs=contribs,
        collateral_carry=coll_carry, rebal_cost=rebal_cost, turnover=turnover, metrics=metrics,
    )


def evaluate_meta_allocator_for_rsi(
    allocator: CompiledMetaAllocator,
    panel: MasterFICCPanel,
    splits: MasterSplitConfig,
    risk: MasterRiskConfig,
    anti_cheat: MasterAntiCheatConfig,
    n_trials_so_far: int,
    source_code: str = "",
) -> MetaAllocatorEvalResult:
    """Ironclad sandbox evaluation strictly on Dev + Walk-Forward (Shadow Holdout >= 2025-01-01 hidden!)."""
    if anti_cheat.enforce_ast_audit and source_code:
        ast_r = audit_source_code(source_code)
        if not ast_r.passed:
            return MetaAllocatorEvalResult(
                allocator.allocator_id, allocator.family, False, False, -99.0,
                None, None, None, 0.0, 0.0, ast_r.violations, f"AST failed: {ast_r.violations}",
            )

    visible = panel.slice_dates(splits.start_date, splits.wf_end)
    if anti_cheat.enforce_prefix_truncation_test:
        dyn = audit_zero_lookahead(allocator.generate_weights, visible, probe_count=anti_cheat.prefix_probe_count)
        if not dyn.passed:
            return MetaAllocatorEvalResult(
                allocator.allocator_id, allocator.family, False, False, -99.0,
                None, None, None, 0.0, 0.0, dyn.violations, f"Lookahead failed: {dyn.violations}",
            )

    raw_w = allocator.generate_weights(visible)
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

    # 6M rolling positive window consistency
    wf_r = t1.net_returns.loc[wf_start : splits.wf_end]
    step = max(40, splits.wf_step_days)
    wins, tots = 0, 0
    for i in range(0, max(1, len(wf_r) - step // 2), step):
        seg = wf_r.iloc[i : i + step]
        if len(seg) >= 40:
            tots += 1
            if float(seg.mean()) > 0.0:
                wins += 1
    win_ratio = wins / tots if tots > 0 else 0.0

    # +/-10% parameter plateau stability
    base_sr = wf_m.sharpe
    pert: list[float] = []
    if allocator.params and base_sr > 0.15:
        for k, v in list(allocator.params.items())[:4]:
            if not isinstance(v, (int, float)) or abs(float(v)) < 1e-6:
                continue
            for mult in (1.0 - anti_cheat.param_perturbation_pct, 1.0 + anti_cheat.param_perturbation_pct):
                pc = dict(allocator.params)
                pc[k] = max(5, int(round(v * mult))) if isinstance(v, int) else float(v * mult)
                try:
                    pt = simulate_master_ficc_portfolio(allocator.clone_with_params(pc).generate_weights(visible), visible, risk=risk, cost_multiplier=1.0)
                    pm = _sub(pt, wf_start, splits.wf_end, 1)
                    pert.append(pm.sharpe)
                except Exception:
                    pert.append(0.0)
    plateau = float(np.clip(np.median(pert) / max(base_sr, 1e-6), 0.0, 1.2)) if pert else 1.0

    reasons: list[str] = []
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

    # Reward balanced vol near 6%-8% target + 2x resilience + low drawdown!
    vol_dev_pen = max(0.0, abs(wf_m.annual_vol - risk.target_annual_vol) - 0.025) * 4.0
    fitness = (
        0.45 * wf_m.sharpe
        + 0.35 * wf_2x.sharpe
        + 0.20 * dev_m.sharpe
        + 0.25 * plateau
        + 0.20 * win_ratio
        + 0.15 * wf_m.dsr_prob
        - vol_dev_pen
        - anti_cheat.complexity_penalty_per_param * len(allocator.params)
    )
    promoted = len(reasons) == 0
    diag = (
        f"[MASTER FICC] Dev SR={dev_m.sharpe:.2f} | WF SR={wf_m.sharpe:.2f} "
        f"(CAGR={wf_m.cagr:+.1%}, Vol={wf_m.annual_vol:.1%}, MaxDD={wf_m.max_drawdown:.1%}) | "
        f"2x SR={wf_2x.sharpe:.2f} | DSR={wf_m.dsr_prob:.0%} | Plateau={plateau:.0%}"
        + (f" | REJECT: {', '.join(reasons)}" if reasons else " | PROMOTED")
    )
    return MetaAllocatorEvalResult(
        allocator.allocator_id, allocator.family, True, promoted, float(fitness),
        dev_m, wf_m, wf_2x, plateau, win_ratio, reasons, diag,
    )
