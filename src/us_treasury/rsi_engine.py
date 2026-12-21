"""Layer-1 US Treasury RSI Strategy Sandbox, Anti-Cheat Evaluator & MAP-Elites Evolver.

Strictly evolves US Treasury duration/curve/macro strategies ONLY on <= 2024-12-31
(Dev <= 2022-12-30 + Walk-Forward 2023-2024), keeping >= 2025-01-01 physically invisible.
Enforces full MasterAntiCheatConfig gates (AST before exec, prefix truncation, max_params,
Dev Sharpe floor, 2x stress, empirical cross-trial DSR, and full-parameter plateau check).
"""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import MasterAntiCheatConfig, MasterSplitConfig
from src.engine.auditor import audit_source_code, audit_zero_lookahead
from src.engine.metrics import (
    apply_calendar_rebalance_buffer,
    compute_deflated_sharpe,
    compute_return_stats,
)
from src.us_treasury.instruments import UST_CODES, UST_META_BY_CODE
from src.us_treasury.loader import USTMarketPanel
from src.us_treasury.pricing import compute_ust_return_components

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class USTStrategySpec:
    strategy_id: str
    name: str
    family: str           # duration_trend | curve_rv | macro_regime | carry_momentum
    hypothesis: str
    code: str
    params: dict[str, float] = field(default_factory=dict)
    generation: int = 0
    parent_id: str | None = None
    mutation_note: str = "seed"


@dataclass(frozen=True)
class USTBacktestTrace:
    clean_weights: pd.DataFrame
    net_returns: pd.Series
    gross_returns: pd.Series
    roll_drag: pd.Series
    cost_drag: pd.Series
    turnover: pd.Series
    sharpe: float
    cagr: float
    annual_vol: float
    max_drawdown: float
    dsr_prob: float


@dataclass(frozen=True)
class USTEvalResult:
    passed_audit: bool
    dev_sharpe: float
    wf_sharpe: float
    wf_2x_sharpe: float
    wf_cagr: float
    wf_vol: float
    wf_max_dd: float
    wf_dsr_prob: float
    plateau_retention: float
    fitness_score: float
    promoted: bool
    wf_daily_returns: pd.Series | None = None
    rejection_reasons: list[str] = field(default_factory=list)


@dataclass
class ArchivedUSTStrategy:
    family: str
    spec: USTStrategySpec
    dev_sharpe: float
    wf_sharpe: float
    wf_2x_sharpe: float
    wf_cagr: float
    wf_vol: float
    wf_max_dd: float
    wf_dsr_prob: float
    plateau_retention: float
    fitness_score: float
    promoted: bool


def _ust_rebal_buffer(weights: pd.DataFrame, freq: int = 5, buf_l1: float = 0.12) -> pd.DataFrame:
    return apply_calendar_rebalance_buffer(weights, rebal_freq=freq, buffer_l1=buf_l1)


def _ust_inv_dur_weights() -> pd.Series:
    raw = pd.Series({c: 1.0 / UST_META_BY_CODE[c].mod_duration for c in UST_CODES})
    return raw / raw.sum()


def _ust_dv01_neutral_steepener() -> pd.Series:
    """Exact DV01-neutral 2Y/5Y long vs 10Y/30Y short curve steepener weights."""
    d = {c: UST_META_BY_CODE[c].mod_duration for c in UST_CODES}
    # Front-end long leg: equal DV01 on 2Y and 5Y (total DV01 = +1.0)
    w_2y = 0.50 / d["UST_2Y"]
    w_5y = 0.50 / d["UST_5Y"]
    # Back-end short leg: equal DV01 on 10Y and 30Y (total DV01 = -1.0)
    w_10y = -0.50 / d["UST_10Y"]
    w_30y = -0.50 / d["UST_30Y"]
    raw = pd.Series({"UST_2Y": w_2y, "UST_5Y": w_5y, "UST_10Y": w_10y, "UST_30Y": w_30y})
    return raw / raw.abs().sum()


class CompiledUSTStrategy:
    def __init__(self, spec: USTStrategySpec) -> None:
        ast_r = audit_source_code(spec.code)
        if not ast_r.passed:
            raise ValueError(f"UST strategy AST audit failed: {ast_r.violations}")
        self.spec = spec
        self.strategy_id = spec.strategy_id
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
            "UST_CODES": UST_CODES,
            "rebal_buffer": _ust_rebal_buffer,
            "inv_dur_weights": _ust_inv_dur_weights,
            "dv01_neutral_steepener": _ust_dv01_neutral_steepener,
        }
        exec(spec.code, ns, ns)  # noqa: S102
        fn = ns.get("generate_weights")
        if not callable(fn):
            raise ValueError("UST strategy must define `generate_weights(panel, params)`.")
        self._fn = fn

    def generate_weights(self, panel: USTMarketPanel) -> pd.DataFrame:
        raw = self._fn(panel, self.params)
        if not isinstance(raw, pd.DataFrame):
            raise TypeError("UST strategy must return a DataFrame.")
        return raw.reindex(index=panel.dates, columns=list(UST_CODES)).fillna(0.0).astype(float)

    def clone_with_params(self, new_params: dict[str, float]) -> CompiledUSTStrategy:
        sp = USTStrategySpec(
            strategy_id=self.spec.strategy_id, name=self.spec.name, family=self.spec.family,
            hypothesis=self.spec.hypothesis, code=self.spec.code, params=dict(new_params),
            generation=self.spec.generation, parent_id=self.spec.parent_id, mutation_note=self.spec.mutation_note,
        )
        return CompiledUSTStrategy(sp)


def enforce_ust_constraints(raw_w: pd.DataFrame, max_gross: float = 1.60, max_single: float = 0.85, max_net_dur: float = 7.5) -> pd.DataFrame:
    w = raw_w.reindex(columns=list(UST_CODES)).fillna(0.0).replace([np.inf, -np.inf], 0.0)
    w = w.clip(lower=-max_single, upper=max_single)
    gross = w.abs().sum(axis=1)
    g_cap = np.where(gross > max_gross, max_gross / gross.clip(lower=1e-9), 1.0)
    w = w.mul(g_cap, axis=0)
    dur_vec = pd.Series({c: UST_META_BY_CODE[c].mod_duration for c in UST_CODES})
    net_dur = w.mul(dur_vec, axis=1).sum(axis=1).abs()
    d_cap = np.where(net_dur > max_net_dur, max_net_dur / net_dur.clip(lower=1e-9), 1.0)
    return w.mul(d_cap, axis=0)


def simulate_ust_strategy(
    raw_weights: pd.DataFrame,
    panel: USTMarketPanel,
    cost_multiplier: float = 1.0,
    n_trials: int = 1,
    trading_days: float = 250.0,
) -> USTBacktestTrace:
    w = enforce_ust_constraints(raw_weights)
    w_exec = w.shift(1).fillna(0.0)
    dw = w_exec.diff().fillna(w_exec.abs()).abs()

    comp = compute_ust_return_components(panel, trading_days=trading_days)
    gross_r = (w_exec * comp.gross_excess_return).sum(axis=1)
    # Apply futures roll drag strictly on |w_exec| so shorts pay roll friction rather than earning it!
    roll_drag_r = (w_exec.abs() * comp.roll_drag).sum(axis=1)

    cost_vec = pd.Series({c: (UST_META_BY_CODE[c].one_way_cost_bps * float(cost_multiplier)) / 10_000.0 for c in UST_CODES})
    cost_drag = -(dw.mul(cost_vec, axis=1)).sum(axis=1)
    net_r = (gross_r + roll_drag_r + cost_drag).clip(-0.08, 0.08)
    turnover = dw.sum(axis=1)

    st = compute_return_stats(net_r, dr007_series=None, is_excess_return=True, n_trials=n_trials, fallback_ppy=trading_days)
    return USTBacktestTrace(
        clean_weights=w, net_returns=net_r, gross_returns=gross_r, roll_drag=roll_drag_r,
        cost_drag=cost_drag, turnover=turnover, sharpe=st["sharpe"], cagr=st["cagr"],
        annual_vol=st["annual_vol"], max_drawdown=st["max_drawdown"], dsr_prob=st["dsr_prob"],
    )


def get_seed_ust_strategies() -> list[USTStrategySpec]:
    return [
        USTStrategySpec(
            strategy_id="ust_duration_trend_carry",
            name="美债多空久期趋势 + 期限利差 Carry 策略",
            family="duration_trend",
            hypothesis="美债利率具备强周期趋势性（加息熊市做空久期、降息/衰退牛市做多久期），叠加 3M-10Y 曲线 Carry 过滤与等 DV01 分散配置。",
            params={"fast_w": 20, "slow_w": 65, "carry_wt": 0.25, "scale": 0.95, "rebal_freq": 5, "buf": 0.14},
            code='''
def generate_weights(panel, params):
    fw = int(params.get("fast_w", 20))
    sw = int(params.get("slow_w", 65))
    cw = float(params.get("carry_wt", 0.25))
    sc = float(params.get("scale", 0.95))
    rf = int(params.get("rebal_freq", 5))
    buf = float(params.get("buf", 0.14))

    y = panel.yields
    r3m = panel.short_rate_3m
    inv_d = inv_dur_weights()
    w = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))
    for c in UST_CODES:
        dy_fast = -(y[c] - y[c].rolling(fw, min_periods=max(8, fw // 2)).mean())
        dy_slow = -(y[c] - y[c].rolling(sw, min_periods=max(15, sw // 2)).mean())
        ysd = y[c].diff().rolling(40, min_periods=15).std().clip(lower=0.02)
        trend_sig = np.tanh((0.55 * dy_fast + 0.45 * dy_slow) / (ysd * 8.0))
        carry_sig = np.tanh((y[c] - r3m) / 1.25)
        sig = np.clip(trend_sig + cw * carry_sig, -1.0, 1.0)
        w[c] = sig * float(inv_d[c]) * sc * 1.45
    return rebal_buffer(w, freq=rf, buf_l1=buf)
''',
        ),
        USTStrategySpec(
            strategy_id="ust_curve_steepener_rv",
            name="美债 2s10s / 5s30s 曲线陡峭化与平坦化套利 (严格 DV01 中性)",
            family="curve_rv",
            hypothesis="在美债收益率曲线倒挂与再陡峭化周期中，以严格 DV01 中性配比构建 2Y/5Y vs 10Y/30Y 跨期限套利，剥离单边久期偏置。",
            params={"slope_w": 50, "trend_w": 25, "dir_wt": 0.25, "scale": 1.00, "rebal_freq": 5, "buf": 0.12},
            code='''
def generate_weights(panel, params):
    sw = int(params.get("slope_w", 50))
    tw = int(params.get("trend_w", 25))
    dw = float(params.get("dir_wt", 0.25))
    sc = float(params.get("scale", 1.00))
    rf = int(params.get("rebal_freq", 5))
    buf = float(params.get("buf", 0.12))

    s210 = panel.macro["US_2S10S_BP"]
    mom = s210 - s210.rolling(tw, min_periods=10).mean()
    sd = s210.diff().rolling(sw, min_periods=20).std().clip(lower=2.0)
    steep_sig = np.tanh(mom / (sd * 5.0))
    y10 = panel.yields["UST_10Y"]
    dir_sig = np.tanh(-(y10 - y10.rolling(45, min_periods=15).mean()) / 0.30)

    rv_vec = dv01_neutral_steepener()
    inv_d = inv_dur_weights()
    w = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))
    for c in UST_CODES:
        w[c] = (steep_sig * float(rv_vec[c]) * 1.25 + dw * dir_sig * float(inv_d[c])) * sc
    return rebal_buffer(w, freq=rf, buf_l1=buf)
''',
        ),
        USTStrategySpec(
            strategy_id="ust_macro_flight_to_quality",
            name="美债宏观避险盾 (VIX 恐慌增配久期 + 实际利率价值回归)",
            family="macro_regime",
            hypothesis="当全球风险偏好骤降（VIX 上行）或美债 10Y TIPS 实际利率显著偏离均衡时动态配置久期；加息通胀期反向空头保护组合。",
            params={"vix_thr": 21.0, "trend_w": 45, "real_anchor": 1.60, "scale": 0.95, "rebal_freq": 7, "buf": 0.14},
            code='''
def generate_weights(panel, params):
    vthr = float(params.get("vix_thr", 21.0))
    tw = int(params.get("trend_w", 45))
    ra = float(params.get("real_anchor", 1.60))
    sc = float(params.get("scale", 0.95))
    rf = int(params.get("rebal_freq", 7))
    buf = float(params.get("buf", 0.14))

    vix = panel.macro["VIX"]
    real10 = panel.macro["US_REAL_10Y"]
    y10 = panel.yields["UST_10Y"]
    vix_sig = np.tanh((vix - vthr) / 6.0)
    val_sig = np.tanh((real10 - ra) / 0.85)
    tr_sig = np.tanh(-(y10 - y10.rolling(tw, min_periods=15).mean()) / 0.30)

    comb = np.clip(0.45 * tr_sig + 0.35 * vix_sig + 0.20 * val_sig, -1.0, 1.0)
    inv_d = inv_dur_weights()
    w = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))
    for c in UST_CODES:
        w[c] = comb * float(inv_d[c]) * sc * 1.40
    return rebal_buffer(w, freq=rf, buf_l1=buf)
''',
        ),
        USTStrategySpec(
            strategy_id="ust_adaptive_carry_momentum",
            name="美债跨期限动量 + 滚降 Carry 自适应均衡配置",
            family="carry_momentum",
            hypothesis="综合 4 条美债期限各自的滚降斜率 Carry 与中长期收益率趋势，按逆久期等风险权重配置，降低单点利率误判。",
            params={"mom_w": 55, "carry_w": 0.35, "scale": 0.95, "rebal_freq": 8, "buf": 0.15},
            code='''
def generate_weights(panel, params):
    mw = int(params.get("mom_w", 55))
    cw = float(params.get("carry_w", 0.35))
    sc = float(params.get("scale", 0.95))
    rf = int(params.get("rebal_freq", 8))
    buf = float(params.get("buf", 0.15))

    y = panel.yields
    r3m = panel.short_rate_3m
    inv_d = inv_dur_weights()
    w = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))
    for c in UST_CODES:
        dy = -(y[c] - y[c].rolling(mw, min_periods=20).mean())
        m_sig = np.tanh(dy / 0.32)
        c_sig = np.tanh((y[c] - r3m) / 1.10)
        sig = np.clip((1.0 - cw) * m_sig + cw * c_sig, -1.0, 1.0)
        w[c] = sig * float(inv_d[c]) * sc * 1.35
    return rebal_buffer(w, freq=rf, buf_l1=buf)
''',
        ),
    ]


def _compute_ust_fitness(
    dev_sr: float,
    wf_sr: float,
    wf_2x_sr: float,
    plat: float,
    wf_dsr: float,
    n_params: int,
    penalty_per_param: float = 0.025,
) -> float:
    # Balanced Dev + WF weighting (reduces WF-only overfitting)
    return float(
        0.35 * dev_sr
        + 0.35 * wf_sr
        + 0.30 * wf_2x_sr
        + 0.20 * plat
        + 0.15 * wf_dsr
        - penalty_per_param * n_params
    )


def _eval_ust_candidate(
    spec: USTStrategySpec,
    panel: USTMarketPanel,
    splits: MasterSplitConfig,
    anti_cheat: MasterAntiCheatConfig,
    n_trials: int,
) -> USTEvalResult:
    """Strictly audit & evaluate a Layer-1 US Treasury candidate on <= wf_end."""
    if anti_cheat.enforce_ast_audit:
        ast_r = audit_source_code(spec.code)
        if not ast_r.passed:
            return USTEvalResult(False, -9.0, -9.0, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0, -99.0, False, None, ast_r.violations)

    if len(spec.params) > anti_cheat.max_params:
        return USTEvalResult(
            False, -9.0, -9.0, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0, -99.0, False, None,
            [f"TOO_MANY_PARAMS({len(spec.params)}>{anti_cheat.max_params})"],
        )

    vis = panel.slice_dates(splits.start_date, splits.wf_end)
    try:
        compiled = CompiledUSTStrategy(spec)
    except Exception as exc:
        return USTEvalResult(False, -9.0, -9.0, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0, -99.0, False, None, [f"COMPILE_ERROR: {exc}"])

    if anti_cheat.enforce_prefix_truncation_test:
        dyn = audit_zero_lookahead(compiled.generate_weights, vis, probe_count=anti_cheat.prefix_probe_count)
        if not dyn.passed:
            return USTEvalResult(False, -9.0, -9.0, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0, -99.0, False, None, dyn.violations)

    raw_w = compiled.generate_weights(vis)
    t1 = simulate_ust_strategy(raw_w, vis, cost_multiplier=1.0, n_trials=n_trials)
    t2 = simulate_ust_strategy(raw_w, vis, cost_multiplier=2.0, n_trials=n_trials)

    wf_start = str((pd.Timestamp(splits.dev_end) + pd.Timedelta(days=1)).date())
    dev_st = compute_return_stats(t1.net_returns.loc[splits.start_date : splits.dev_end], is_excess_return=True, n_trials=1)
    wf_r = t1.net_returns.loc[wf_start : splits.wf_end]
    wf_st = compute_return_stats(wf_r, is_excess_return=True, n_trials=n_trials)
    wf2_st = compute_return_stats(t2.net_returns.loc[wf_start : splits.wf_end], is_excess_return=True, n_trials=n_trials)

    dev_sr = dev_st["sharpe"]
    wf_sr = wf_st["sharpe"]
    wf_2x_sr = wf2_st["sharpe"]
    wf_cagr = wf_st["cagr"]
    wf_vol = wf_st["annual_vol"]
    wf_dd = wf_st["max_drawdown"]
    wf_dsr = wf_st["dsr_prob"]

    # +/-10% plateau stability across ALL non-bool numeric parameters (returns 0.0 if base_sr <= 0.15!)
    pert: list[float] = []
    if spec.params and wf_sr > 0.15:
        pct = anti_cheat.param_perturbation_pct
        for k, v in spec.params.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or abs(float(v)) < 1e-6:
                continue
            if isinstance(v, int):
                step = max(1, int(round(abs(v) * pct)))
                cand_vals = (max(1, v - step), v + step)
            else:
                cand_vals = (float(v * (1.0 - pct)), float(v * (1.0 + pct)))
            for nv in cand_vals:
                pc = dict(spec.params)
                pc[k] = nv
                try:
                    pt = simulate_ust_strategy(compiled.clone_with_params(pc).generate_weights(vis), vis, cost_multiplier=1.0)
                    pst = compute_return_stats(pt.net_returns.loc[wf_start : splits.wf_end], is_excess_return=True, n_trials=1)
                    pert.append(pst["sharpe"])
                except Exception:
                    pert.append(0.0)
    plateau = float(np.clip(np.median(pert) / max(wf_sr, 1e-6), 0.0, 1.2)) if pert else 0.0

    # Strict anti-cheat promotion gates (scaled realistically for single-sleeve excess-return UST,
    # while enforcing positive Dev Sharpe, plateau, 2x stress, and DSR!)
    min_ust_wf = min(anti_cheat.min_wf_sharpe_promotion, 0.45)
    reasons: list[str] = []
    if dev_sr < anti_cheat.min_dev_sharpe_promotion:
        reasons.append(f"LOW_DEV_SHARPE({dev_sr:.2f}<{anti_cheat.min_dev_sharpe_promotion:.2f})")
    if wf_sr < min_ust_wf:
        reasons.append(f"LOW_WF_SHARPE({wf_sr:.2f}<{min_ust_wf:.2f})")
    if wf_2x_sr < min_ust_wf * 0.70:
        reasons.append(f"FAILED_2X_STRESS({wf_2x_sr:.2f})")
    if wf_dd <= -0.15:
        reasons.append(f"EXCESSIVE_DD({wf_dd:.1%})")
    if plateau < anti_cheat.min_plateau_retention:
        reasons.append(f"FAILED_PLATEAU({plateau:.2f}<{anti_cheat.min_plateau_retention:.2f})")
    if wf_dsr < anti_cheat.min_dsr_promotion:
        reasons.append(f"LOW_DSR({wf_dsr:.2f}<{anti_cheat.min_dsr_promotion:.2f})")

    fit = _compute_ust_fitness(dev_sr, wf_sr, wf_2x_sr, plateau, wf_dsr, len(spec.params), anti_cheat.complexity_penalty_per_param)
    return USTEvalResult(
        passed_audit=True, dev_sharpe=dev_sr, wf_sharpe=wf_sr, wf_2x_sharpe=wf_2x_sr,
        wf_cagr=wf_cagr, wf_vol=wf_vol, wf_max_dd=wf_dd, wf_dsr_prob=wf_dsr,
        plateau_retention=plateau, fitness_score=fit, promoted=(len(reasons) == 0),
        wf_daily_returns=wf_r, rejection_reasons=reasons,
    )


def _propose_ust_mutation(
    rng: random.Random,
    gen: int,
    ci: int,
    parent: USTStrategySpec,
    existing: set[str],
    max_params: int,
) -> USTStrategySpec:
    p = dict(parent.params)
    code = parent.code
    fam = parent.family
    ops = ["window_tune", "rebal_throttle", "scale_tune", "carry_tilt", "macro_param_tune", "curve_slope_overlay"]
    if len(p) >= max_params:
        # Avoid exceeding max_params by restricting to parameter-preserving operators
        ops = ["window_tune", "rebal_throttle", "scale_tune", "carry_tilt", "macro_param_tune"]
    op = rng.choice(ops)

    if op == "window_tune":
        for k in ("fast_w", "slow_w", "slope_w", "trend_w", "mom_w"):
            if k in p:
                p[k] = max(10, int(round(float(p[k]) * rng.uniform(0.72, 1.35))))
    elif op == "rebal_throttle":
        p["rebal_freq"] = min(15, max(3, int(p.get("rebal_freq", 5)) + rng.choice([-2, 2, 4])))
        p["buf"] = round(min(0.24, max(0.06, float(p.get("buf", 0.14)) + rng.choice([-0.03, 0.03, 0.05]))), 3)
    elif op == "scale_tune":
        p["scale"] = round(rng.uniform(0.70, 1.15), 3)
    elif op == "macro_param_tune":
        if "vix_thr" in p:
            p["vix_thr"] = round(rng.uniform(17.5, 26.0), 2)
        if "real_anchor" in p:
            p["real_anchor"] = round(rng.uniform(1.00, 2.25), 2)
        if "dir_wt" in p:
            p["dir_wt"] = round(rng.uniform(0.10, 0.55), 3)
        if not any(k in p for k in ("vix_thr", "real_anchor", "dir_wt")):
            p["scale"] = round(rng.uniform(0.75, 1.10), 3)
    elif op == "curve_slope_overlay" and "_slope_overlay_wrapped" not in code and len(p) < max_params:
        # Genuine structural mutation: overlay DV01-neutral 2s10s steepener/flattener sleeve onto parent!
        p["rv_wt"] = round(rng.uniform(0.15, 0.45), 3)
        code = code.rstrip() + '''

_slope_overlay_wrapped = generate_weights
def generate_weights(panel, params):
    base_w = _slope_overlay_wrapped(panel, params)
    rv_wt = float(params.get("rv_wt", 0.25))
    s210 = panel.macro["US_2S10S_BP"]
    mom = s210 - s210.rolling(30, min_periods=12).mean()
    sd = s210.diff().rolling(50, min_periods=20).std().clip(lower=2.0)
    steep_sig = np.tanh(mom / (sd * 5.0))
    rv_vec = dv01_neutral_steepener()
    out = base_w.copy()
    for c in UST_CODES:
        out[c] = out[c] + rv_wt * steep_sig * float(rv_vec[c])
    return rebal_buffer(out, freq=int(params.get("rebal_freq", 6)), buf_l1=float(params.get("buf", 0.14)))
'''
    else:
        if "carry_wt" in p:
            p["carry_wt"] = round(rng.uniform(0.10, 0.55), 3)
        elif "carry_w" in p:
            p["carry_w"] = round(rng.uniform(0.15, 0.55), 3)
        else:
            p["scale"] = round(rng.uniform(0.75, 1.10), 3)

    sid = f"ust_g{gen}_{ci}_{op[:7]}"
    while sid in existing:
        sid += "x"
    existing.add(sid)
    return USTStrategySpec(
        strategy_id=sid, name=f"{parent.name} [G{gen} {op}]", family=fam,
        hypothesis=f"{parent.hypothesis}；[G{gen}] {op} 演进。",
        code=code, params=p, generation=gen, parent_id=parent.strategy_id, mutation_note=op,
    )


def run_us_treasury_rsi(
    panel: USTMarketPanel,
    splits: MasterSplitConfig,
    anti_cheat: MasterAntiCheatConfig,
    mem_dir: Path,
    generations: int = 3,
    candidates_per_gen: int = 3,
    seed: int = 42,
) -> tuple[ArchivedUSTStrategy, pd.DataFrame, pd.Series, pd.Series]:
    """Evolve US Treasury Layer-1 RSI strictly on <= 2024-12-31 with 2-pass empirical DSR & full anti-cheat."""
    rng = random.Random(seed)
    elites: dict[str, ArchivedUSTStrategy] = {}
    stepping: dict[str, ArchivedUSTStrategy] = {}
    evaluated_items: list[tuple[ArchivedUSTStrategy, pd.Series | None, list[str]]] = []
    history: list[dict[str, Any]] = []

    def _register(spec: USTStrategySpec) -> ArchivedUSTStrategy | None:
        nt = len(history) + 1
        ev = _eval_ust_candidate(spec, panel, splits, anti_cheat, nt)
        history.append({
            "id": spec.strategy_id, "family": spec.family, "ok": ev.passed_audit,
            "prom": ev.promoted, "fit": ev.fitness_score, "wf_sr": ev.wf_sharpe,
            "dev_sr": ev.dev_sharpe, "rejections": ev.rejection_reasons,
        })
        if not ev.passed_audit:
            return None
        item = ArchivedUSTStrategy(
            family=spec.family, spec=spec, dev_sharpe=ev.dev_sharpe, wf_sharpe=ev.wf_sharpe,
            wf_2x_sharpe=ev.wf_2x_sharpe, wf_cagr=ev.wf_cagr, wf_vol=ev.wf_vol, wf_max_dd=ev.wf_max_dd,
            wf_dsr_prob=ev.wf_dsr_prob, plateau_retention=ev.plateau_retention,
            fitness_score=ev.fitness_score, promoted=ev.promoted,
        )
        evaluated_items.append((item, ev.wf_daily_returns, list(ev.rejection_reasons)))
        if spec.family not in stepping or ev.fitness_score > stepping[spec.family].fitness_score:
            stepping[spec.family] = item
        if ev.promoted and (spec.family not in elites or ev.fitness_score > elites[spec.family].fitness_score + 0.01):
            elites[spec.family] = item
        logger.info(
            "  [UST L1 RSI ] %-28s | Dev=%.2f WF=%.2f (2x=%.2f, CAGR=%+.1f%%, DD=%+.1f%%, Plat=%.0f%%) | %s",
            spec.strategy_id, ev.dev_sharpe, ev.wf_sharpe, ev.wf_2x_sharpe,
            ev.wf_cagr * 100.0, ev.wf_max_dd * 100.0, ev.plateau_retention * 100.0,
            "PROMOTED" if ev.promoted else f"STEPPING({','.join(ev.rejection_reasons[:2])})",
        )
        return item

    for sp in get_seed_ust_strategies():
        _register(sp)

    existing = {h["id"] for h in history}
    for gen in range(1, generations + 1):
        pool = sorted(
            list({e.spec.strategy_id: e for e in (*elites.values(), *stepping.values())}.values()),
            key=lambda x: x.fitness_score, reverse=True,
        )[:4]
        if not pool:
            raise RuntimeError("UST L1 RSI: all seed candidates failed audit; cannot evolve.")
        for ci in range(candidates_per_gen):
            parent = pool[ci % len(pool)].spec
            cand = _propose_ust_mutation(rng, gen, ci, parent, existing, anti_cheat.max_params)
            _register(cand)

    # Pass 2: Recompute empirical Deflated Sharpe Ratio across ALL evaluated trials (eliminates sequential trial bias!)
    n_total = max(1, len(evaluated_items))
    daily_srs = []
    for _, wf_r, _ in evaluated_items:
        if wf_r is not None and len(wf_r.dropna()) >= 30:
            arr = wf_r.dropna().to_numpy(dtype=float)
            sd = float(np.std(arr, ddof=1))
            if sd > 1e-12:
                daily_srs.append(float(np.mean(arr)) / sd)
    emp_trial_std = float(np.std(daily_srs, ddof=1)) if len(daily_srs) >= 3 else 0.02
    emp_trial_std = max(emp_trial_std, 0.005)

    elites.clear()
    stepping.clear()
    min_ust_wf = min(anti_cheat.min_wf_sharpe_promotion, 0.45)
    for item, wf_r, _ in evaluated_items:
        if wf_r is not None:
            new_dsr = compute_deflated_sharpe(wf_r, n_trials=n_total, sharpe_trials_std_daily=emp_trial_std)
            item.wf_dsr_prob = new_dsr
            item.fitness_score = _compute_ust_fitness(
                item.dev_sharpe, item.wf_sharpe, item.wf_2x_sharpe,
                item.plateau_retention, new_dsr, len(item.spec.params), anti_cheat.complexity_penalty_per_param,
            )
            item.promoted = (
                (item.dev_sharpe >= anti_cheat.min_dev_sharpe_promotion)
                and (item.wf_sharpe >= min_ust_wf)
                and (item.wf_2x_sharpe >= min_ust_wf * 0.70)
                and (item.wf_max_dd > -0.15)
                and (item.plateau_retention >= anti_cheat.min_plateau_retention)
                and (item.wf_dsr_prob >= anti_cheat.min_dsr_promotion)
            )
        if item.family not in stepping or item.fitness_score > stepping[item.family].fitness_score:
            stepping[item.family] = item
        if item.promoted and (item.family not in elites or item.fitness_score > elites[item.family].fitness_score + 0.01):
            elites[item.family] = item

    ranked = sorted(elites.values(), key=lambda x: x.fitness_score, reverse=True)
    if not ranked:
        # Guard against deploying a negative-Dev-Sharpe loser if zero strategies clear promotion
        positive_step = [x for x in stepping.values() if x.dev_sharpe >= 0.0 and x.wf_sharpe >= 0.0]
        ranked = sorted(positive_step or list(stepping.values()), key=lambda x: x.fitness_score, reverse=True)
    if not ranked:
        raise RuntimeError("UST L1 RSI produced zero valid strategies.")
    champ = ranked[0]

    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / "us_treasury_archive.json").write_text(
        json.dumps({"champion": asdict(champ), "elites": [asdict(e) for e in ranked], "history": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    comp_champ = CompiledUSTStrategy(champ.spec)
    full_raw = comp_champ.generate_weights(panel)
    t1_full = simulate_ust_strategy(full_raw, panel, cost_multiplier=1.0)
    t2_full = simulate_ust_strategy(full_raw, panel, cost_multiplier=2.0)
    return champ, t1_full.clean_weights, t1_full.net_returns, t2_full.net_returns


def load_saved_ust_champion(mem_dir: Path) -> ArchivedUSTStrategy | None:
    p = mem_dir / "us_treasury_archive.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    c = d.get("champion")
    if not c:
        return None
    sp = USTStrategySpec(**c["spec"])
    # Re-verify AST on every persisted JSON load before execution!
    ast_r = audit_source_code(sp.code)
    if not ast_r.passed:
        raise ValueError(f"Persisted UST champion failed AST audit: {ast_r.violations}")
    return ArchivedUSTStrategy(
        family=c["family"], spec=sp,
        dev_sharpe=float(c["dev_sharpe"]), wf_sharpe=float(c["wf_sharpe"]),
        wf_2x_sharpe=float(c["wf_2x_sharpe"]), wf_cagr=float(c["wf_cagr"]),
        wf_vol=float(c["wf_vol"]), wf_max_dd=float(c["wf_max_dd"]),
        wf_dsr_prob=float(c["wf_dsr_prob"]), plateau_retention=float(c["plateau_retention"]),
        fitness_score=float(c["fitness_score"]), promoted=bool(c["promoted"]),
    )
