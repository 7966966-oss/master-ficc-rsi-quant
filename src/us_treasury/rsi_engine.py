"""Layer-1 US Treasury RSI Strategy Sandbox, Anti-Cheat Evaluator & MAP-Elites Evolver.

Strictly evolves US Treasury duration/curve/macro strategies ONLY on <= 2024-12-31
(Dev <= 2022-12-30 + Walk-Forward 2023-2024), keeping >= 2025-01-01 physically invisible.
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
from scipy.stats import norm

from config import MasterAntiCheatConfig, MasterSplitConfig
from src.engine.auditor import audit_source_code, audit_zero_lookahead
from src.us_treasury.instruments import UST_CODES, UST_META_BY_CODE
from src.us_treasury.loader import USTMarketPanel
from src.us_treasury.pricing import compute_ust_return_components

logger = logging.getLogger(__name__)


def _compute_ust_dsr(returns: pd.Series, n_trials: int, sharpe_trials_std_daily: float = 0.02) -> float:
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
    cost_drag: pd.Series
    turnover: pd.Series
    sharpe: float
    cagr: float
    annual_vol: float
    max_drawdown: float
    dsr_prob: float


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
    f = max(1, int(freq))
    b = max(0.0, float(buf_l1))
    arr = weights.fillna(0.0).to_numpy(dtype=float)
    out = np.zeros_like(arr)
    cur = np.zeros(arr.shape[1], dtype=float)
    for i in range(len(arr)):
        tgt = arr[i]
        if i == 0 or (i % f == 0 and float(np.abs(tgt - cur).sum()) >= b):
            cur = tgt.copy()
        out[i] = cur
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def _ust_inv_dur_weights() -> pd.Series:
    raw = pd.Series({c: 1.0 / UST_META_BY_CODE[c].mod_duration for c in UST_CODES})
    return raw / raw.sum()


class CompiledUSTStrategy:
    def __init__(self, spec: USTStrategySpec) -> None:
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
    # Enforce DV01 / net effective duration cap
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

    cost_vec = pd.Series({c: (UST_META_BY_CODE[c].one_way_cost_bps * float(cost_multiplier)) / 10_000.0 for c in UST_CODES})
    cost_drag = -(dw.mul(cost_vec, axis=1)).sum(axis=1)
    net_r = (gross_r + cost_drag).clip(-0.08, 0.08)
    turnover = dw.sum(axis=1)

    eq = (1.0 + net_r).cumprod()
    n = len(net_r)
    years = max(n / trading_days, 1e-6)
    cagr = float(max(eq.iloc[-1], 1e-9) ** (1.0 / years) - 1.0) if n > 5 else 0.0
    vol = float(net_r.std(ddof=1) * math.sqrt(trading_days)) if n > 5 else 0.0
    sharpe = float((net_r.mean() * trading_days) / vol) if vol > 1e-9 else 0.0
    max_dd = float((eq / eq.cummax() - 1.0).min()) if n > 5 else 0.0
    dsr = _compute_ust_dsr(net_r, n_trials=n_trials)

    return USTBacktestTrace(
        clean_weights=w, net_returns=net_r, gross_returns=gross_r, cost_drag=cost_drag,
        turnover=turnover, sharpe=sharpe, cagr=cagr, annual_vol=vol, max_drawdown=max_dd, dsr_prob=dsr,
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
        # Yield drop => positive bond price trend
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
            name="美债 2s10s / 5s30s 曲线陡峭化与平坦化套利 (DV01 中性)",
            family="curve_rv",
            hypothesis="在美债收益率曲线极端倒挂后转向牛陡或加息周期熊平时，以 DV01 匹配方式构建 2Y/5Y vs 10Y/30Y 跨期限套利，剥离单边方向风险。",
            params={"slope_w": 50, "trend_w": 25, "scale": 0.90, "rebal_freq": 5, "buf": 0.12},
            code='''
def generate_weights(panel, params):
    sw = int(params.get("slope_w", 50))
    tw = int(params.get("trend_w", 25))
    sc = float(params.get("scale", 0.90))
    rf = int(params.get("rebal_freq", 5))
    buf = float(params.get("buf", 0.12))

    s210 = panel.macro["US_2S10S_BP"]
    # Steepener momentum + extreme inversion mean-reversion
    mom = s210 - s210.rolling(tw, min_periods=10).mean()
    sd = s210.diff().rolling(sw, min_periods=20).std().clip(lower=2.0)
    steep_sig = np.tanh(mom / (sd * 5.0))
    # Add gentle directional 10Y trend overlay so curve RV earns carry in bull steepeners
    y10 = panel.yields["UST_10Y"]
    dir_sig = np.tanh(-(y10 - y10.rolling(45, min_periods=15).mean()) / 0.30)

    w = pd.DataFrame(0.0, index=panel.dates, columns=list(UST_CODES))
    # Steepener = Long 2Y/5Y, Short 10Y/30Y (DV01-balanced ratio)
    w["UST_2Y"] = (0.55 * steep_sig + 0.25 * dir_sig) * sc
    w["UST_5Y"] = (0.30 * steep_sig + 0.25 * dir_sig) * sc
    w["UST_10Y"] = (-0.25 * steep_sig + 0.25 * dir_sig) * sc
    w["UST_30Y"] = (-0.12 * steep_sig + 0.10 * dir_sig) * sc
    return rebal_buffer(w, freq=rf, buf_l1=buf)
''',
        ),
        USTStrategySpec(
            strategy_id="ust_macro_flight_to_quality",
            name="美债宏观避险盾 (VIX 恐慌增配久期 + 实际利率价值回归)",
            family="macro_regime",
            hypothesis="当全球风险偏好骤降（VIX 上行）或美债实际利率显著高于均衡水平时战略做多 5Y/10Y 美债避险；低波动加息通胀期反向空头保护组合。",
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


def _eval_ust_candidate(
    spec: USTStrategySpec,
    panel: USTMarketPanel,
    splits: MasterSplitConfig,
    anti_cheat: MasterAntiCheatConfig,
    n_trials: int,
) -> tuple[bool, float, float, float, float, float, float, float, float, bool]:
    """Return (passed_audit, dev_sr, wf_sr, wf_2x_sr, wf_cagr, wf_vol, wf_dd, wf_dsr, plateau, fitness, promoted)."""
    ast_r = audit_source_code(spec.code)
    if not ast_r.passed:
        return (False, -9.0, -9.0, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    vis = panel.slice_dates(splits.start_date, splits.wf_end)
    compiled = CompiledUSTStrategy(spec)
    dyn = audit_zero_lookahead(compiled.generate_weights, vis, probe_count=anti_cheat.prefix_probe_count)
    if not dyn.passed:
        return (False, -9.0, -9.0, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    raw_w = compiled.generate_weights(vis)
    t1 = simulate_ust_strategy(raw_w, vis, cost_multiplier=1.0, n_trials=n_trials)
    t2 = simulate_ust_strategy(raw_w, vis, cost_multiplier=2.0, n_trials=n_trials)

    wf_start = str((pd.Timestamp(splits.dev_end) + pd.Timedelta(days=1)).date())

    def _slice_stats(r: pd.Series, nt: int) -> tuple[float, float, float, float, float]:
        r = r.dropna()
        if len(r) < 30:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        eq = (1.0 + r).cumprod()
        yrs = max(len(r) / 250.0, 1e-6)
        cagr = float(max(eq.iloc[-1], 1e-9) ** (1.0 / yrs) - 1.0)
        vol = float(r.std(ddof=1) * math.sqrt(250.0))
        sr = float((r.mean() * 250.0) / vol) if vol > 1e-9 else 0.0
        dd = float((eq / eq.cummax() - 1.0).min())
        dsr = _compute_ust_dsr(r, n_trials=nt)
        return sr, cagr, vol, dd, dsr

    dev_sr, _, _, _, _ = _slice_stats(t1.net_returns.loc[splits.start_date : splits.dev_end], 1)
    wf_sr, wf_cagr, wf_vol, wf_dd, wf_dsr = _slice_stats(t1.net_returns.loc[wf_start : splits.wf_end], n_trials)
    wf_2x_sr, _, _, _, _ = _slice_stats(t2.net_returns.loc[wf_start : splits.wf_end], n_trials)

    # +/-10% plateau stability on Dev+WF
    pert: list[float] = []
    base_sr = wf_sr
    if spec.params and base_sr > 0.10:
        for k, v in list(spec.params.items())[:3]:
            if not isinstance(v, (int, float)) or abs(float(v)) < 1e-6:
                continue
            for mult in (0.90, 1.10):
                pc = dict(spec.params)
                pc[k] = max(3, int(round(v * mult))) if isinstance(v, int) else float(v * mult)
                try:
                    pt = simulate_ust_strategy(compiled.clone_with_params(pc).generate_weights(vis), vis, cost_multiplier=1.0)
                    psr, _, _, _, _ = _slice_stats(pt.net_returns.loc[wf_start : splits.wf_end], 1)
                    pert.append(psr)
                except Exception:
                    pert.append(0.0)
    plateau = float(np.clip(np.median(pert) / max(base_sr, 1e-6), 0.0, 1.2)) if pert else 1.0

    promoted = (wf_sr >= 0.35) and (wf_2x_sr >= 0.25) and (wf_dd > -0.15) and (plateau >= 0.60)
    return (True, dev_sr, wf_sr, wf_2x_sr, wf_cagr, wf_vol, wf_dd, wf_dsr, plateau, promoted)


def run_us_treasury_rsi(
    panel: USTMarketPanel,
    splits: MasterSplitConfig,
    anti_cheat: MasterAntiCheatConfig,
    mem_dir: Path,
    generations: int = 3,
    candidates_per_gen: int = 3,
    seed: int = 42,
) -> tuple[ArchivedUSTStrategy, pd.DataFrame, pd.Series, pd.Series]:
    """Evolve US Treasury Layer-1 RSI strictly on <= 2024-12-31 and return champion + full causal traces."""
    rng = random.Random(seed)
    elites: dict[str, ArchivedUSTStrategy] = {}
    stepping: dict[str, ArchivedUSTStrategy] = {}
    history: list[dict[str, Any]] = []

    def _register(spec: USTStrategySpec) -> ArchivedUSTStrategy | None:
        nt = len(history) + 1
        ok, dev_sr, wf_sr, wf_2x_sr, wf_cagr, wf_vol, wf_dd, wf_dsr, plat, prom = _eval_ust_candidate(
            spec, panel, splits, anti_cheat, nt
        )
        fit = (
            0.40 * wf_sr
            + 0.30 * wf_2x_sr
            + 0.30 * dev_sr
            + 0.20 * plat
            + 0.15 * wf_dsr
            - 0.025 * len(spec.params)
        ) if ok else -99.0
        history.append({"id": spec.strategy_id, "family": spec.family, "ok": ok, "prom": prom, "fit": fit, "wf_sr": wf_sr, "dev_sr": dev_sr})
        if not ok:
            return None
        item = ArchivedUSTStrategy(
            family=spec.family, spec=spec, dev_sharpe=dev_sr, wf_sharpe=wf_sr,
            wf_2x_sharpe=wf_2x_sr, wf_cagr=wf_cagr, wf_vol=wf_vol, wf_max_dd=wf_dd,
            wf_dsr_prob=wf_dsr, plateau_retention=plat, fitness_score=fit, promoted=prom,
        )
        if spec.family not in stepping or fit > stepping[spec.family].fitness_score:
            stepping[spec.family] = item
        if prom and (spec.family not in elites or fit > elites[spec.family].fitness_score + 0.01):
            elites[spec.family] = item
        logger.info("  [UST L1 RSI ] %-28s | Dev=%.2f WF=%.2f (2x=%.2f, CAGR=%+.1f%%, DD=%+.1f%%) | %s",
                    spec.strategy_id, dev_sr, wf_sr, wf_2x_sr, wf_cagr * 100.0, wf_dd * 100.0,
                    "PROMOTED" if prom else "STEPPING")
        return item

    for sp in get_seed_ust_strategies():
        _register(sp)

    existing = {h["id"] for h in history}
    for gen in range(1, generations + 1):
        pool = sorted(list({e.spec.strategy_id: e for e in (*elites.values(), *stepping.values())}.values()), key=lambda x: x.fitness_score, reverse=True)[:4]
        for ci in range(candidates_per_gen):
            parent = pool[ci % len(pool)].spec
            p = dict(parent.params)
            op = rng.choice(["window_tune", "rebal_throttle", "scale_tune", "carry_tilt"])
            if op == "window_tune":
                for k in ("fast_w", "slow_w", "slope_w", "trend_w", "mom_w"):
                    if k in p:
                        p[k] = max(10, int(round(float(p[k]) * rng.uniform(0.75, 1.35))))
            elif op == "rebal_throttle":
                p["rebal_freq"] = min(15, max(3, int(p.get("rebal_freq", 5)) + rng.choice([-2, 2, 4])))
                p["buf"] = round(min(0.24, max(0.08, float(p.get("buf", 0.14)) + rng.choice([-0.03, 0.03, 0.05]))), 3)
            elif op == "scale_tune":
                p["scale"] = round(rng.uniform(0.70, 1.15), 3)
            else:
                if "carry_wt" in p:
                    p["carry_wt"] = round(rng.uniform(0.10, 0.50), 3)
                elif "carry_w" in p:
                    p["carry_w"] = round(rng.uniform(0.15, 0.50), 3)
                else:
                    p["scale"] = round(rng.uniform(0.75, 1.10), 3)
            sid = f"ust_g{gen}_{ci}_{op[:7]}"
            while sid in existing:
                sid += "x"
            existing.add(sid)
            cand = USTStrategySpec(
                strategy_id=sid, name=f"{parent.name} [G{gen}]", family=parent.family,
                hypothesis=f"{parent.hypothesis}；[G{gen}] {op} 调优。",
                code=parent.code, params=p, generation=gen, parent_id=parent.strategy_id, mutation_note=op,
            )
            _register(cand)

    ranked = sorted(elites.values(), key=lambda x: x.fitness_score, reverse=True) or sorted(stepping.values(), key=lambda x: x.fitness_score, reverse=True)
    champ = ranked[0]

    # Save US Treasury Layer-1 archive
    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / "us_treasury_archive.json").write_text(
        json.dumps({"champion": asdict(champ), "elites": [asdict(e) for e in ranked], "history": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Evaluate champion cleanly over full causal timeline (signals at T depend ONLY on <= T)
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
    return ArchivedUSTStrategy(
        family=c["family"], spec=sp,
        dev_sharpe=float(c["dev_sharpe"]), wf_sharpe=float(c["wf_sharpe"]),
        wf_2x_sharpe=float(c["wf_2x_sharpe"]), wf_cagr=float(c["wf_cagr"]),
        wf_vol=float(c["wf_vol"]), wf_max_dd=float(c["wf_max_dd"]),
        wf_dsr_prob=float(c["wf_dsr_prob"]), plateau_retention=float(c["plateau_retention"]),
        fitness_score=float(c["fitness_score"]), promoted=bool(c["promoted"]),
    )
