"""Layer-2 Cross-Sleeve Meta-Allocator Seed Library (6 Sleeves incl. US Treasury), L3 Memory 2.0 & MAP-Elites RSI Loop."""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import MasterSystemConfig
from src.data.bridge import MasterFICCPanel
from src.engine.allocator_backtester import (
    CompiledMetaAllocator,
    MetaAllocatorEvalResult,
    MetaAllocatorSpec,
    evaluate_meta_allocator_for_rsi,
)

logger = logging.getLogger(__name__)

PERMANENT_MASTER_INVARIANTS: list[str] = [
    "[铁律] 跨大类 FICC（中债+美债+黄金+白银+外汇）元配置仅在 <= 2024-12-31 历史窗演进，绝不触碰 >= 2025-01-01 模拟实盘冷库窗。",
    "[铁律] 必须维持中债、美债、黄金、白银、外汇全天候分散风险预算，单子仓上限 <= 65%、下限 >= 5%，严禁赌单一资产。",
    "[铁律] 目标组合年化波动率锚定 6%-8%（均衡全天候 FICC），通过因果滚动波动率缩放控制极端尾部回撤 < 10%。",
    "[铁律] 所有跨仓再平衡必须计入 2× 摩擦压测与真实闲置保证金 DR007 利息，严禁高频抖动配权。",
]

DEFAULT_ALLOCATOR_OPS: dict[str, float] = {
    "rebal_buffer_throttle": 1.0,
    "vol_target_tune": 1.0,
    "macro_regime_tilt": 1.0,
    "drawdown_circuit_breaker": 1.0,
    "sleeve_quality_tilt": 1.0,
}


def get_seed_meta_allocators() -> list[MetaAllocatorSpec]:
    return [
        MetaAllocatorSpec(
            allocator_id="ficc_allweather_erc_parity",
            name="全天候均衡风险平价 (6子仓相关性惩罚 ERC + 7% 目标波动)",
            family="risk_parity",
            hypothesis="按中债、美债、黄金、白银、外汇 6 子仓实现波动率倒数与跨子仓正相关性惩罚分配风险预算，使低波中债、美债与高波贵金属/外汇贡献均衡风险，并缩放到 7% 目标波动率。",
            params={"vol_w": 60, "corr_w": 90, "target_vol": 0.070, "rebal_freq": 10, "buffer_l1": 0.10},
            code='''
def allocate_sleeves(panel, params):
    vw = int(params.get("vol_w", 60))
    cw = int(params.get("corr_w", 90))
    tv = float(params.get("target_vol", 0.070))
    rf = int(params.get("rebal_freq", 10))
    buf = float(params.get("buffer_l1", 0.10))

    base = corr_adjusted_risk_parity(panel.sleeve_returns_cny, vol_window=vw, corr_window=cw)
    scaled = scale_to_target_vol(base, panel.sleeve_returns_cny, target_vol=tv, vol_window=45, max_total=1.90)
    return apply_rebalance_buffer(scaled, rebal_freq=rf, buffer_l1=buf)
''',
        ),
        MetaAllocatorSpec(
            allocator_id="ficc_macro_regime_tilt_rp",
            name="中美宏观体制动态风险平价 (VIX 避险增配中债+美债+黄金 + 资金分层门控)",
            family="macro_regime_rp",
            hypothesis="在 6 子仓相关性惩罚风险平价底盘上叠加中美双宏观门控：当 VIX 飙升时降低白银/外汇权重并增配中债、美债与黄金避险；当国内 R007-DR007 资金分层紧张时适度压降中债杠杆。",
            params={"vol_w": 60, "target_vol": 0.072, "vix_thr": 23.0, "tier_thr": 30.0, "rebal_freq": 10, "buffer_l1": 0.10},
            code='''
def allocate_sleeves(panel, params):
    vw = int(params.get("vol_w", 60))
    tv = float(params.get("target_vol", 0.072))
    vthr = float(params.get("vix_thr", 23.0))
    tthr = float(params.get("tier_thr", 30.0))
    rf = int(params.get("rebal_freq", 10))
    buf = float(params.get("buffer_l1", 0.10))

    base = corr_adjusted_risk_parity(panel.sleeve_returns_cny, vol_window=vw, corr_window=90)
    m = panel.macro
    vix_hi = (m["VIX"] > vthr).astype(float)
    cn_tight = (m["CN_FUNDING_TIER_BP"] > tthr).astype(float)

    tilted = base.copy()
    tilted["cn_bond_pm"] = tilted["cn_bond_pm"] * (1.0 + 0.16 * vix_hi - 0.15 * cn_tight)
    tilted["cn_bond_rv"] = tilted["cn_bond_rv"] * (1.0 - 0.15 * cn_tight)
    tilted["us_treasury"] = tilted["us_treasury"] * (1.0 + 0.22 * vix_hi)
    tilted["gold"] = tilted["gold"] * (1.0 + 0.20 * vix_hi)
    tilted["silver"] = tilted["silver"] * (1.0 - 0.35 * vix_hi)
    tilted["fx"] = tilted["fx"] * (1.0 - 0.25 * vix_hi)

    tilted = tilted.div(tilted.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(1.0 / len(ALL_SLEEVES))
    scaled = scale_to_target_vol(tilted, panel.sleeve_returns_cny, target_vol=tv, vol_window=45, max_total=1.90)
    return apply_rebalance_buffer(scaled, rebal_freq=rf, buffer_l1=buf)
''',
        ),
        MetaAllocatorSpec(
            allocator_id="ficc_adaptive_quality_rp",
            name="6子仓夏普动量质量加权 + 回撤自适应风险平价",
            family="adaptive_momentum_rp",
            hypothesis="用 6 子仓过去 90 日因果夏普表现对风险平价权重做温和顺势倾斜（在中债/美债利率周期错位时动态增配顺风债市与商品），避免长期重仓逆风子仓。",
            params={"vol_w": 60, "qual_w": 90, "tilt_str": 0.30, "target_vol": 0.070, "rebal_freq": 10, "buffer_l1": 0.10},
            code='''
def allocate_sleeves(panel, params):
    vw = int(params.get("vol_w", 60))
    qw = int(params.get("qual_w", 90))
    ts = float(params.get("tilt_str", 0.30))
    tv = float(params.get("target_vol", 0.070))
    rf = int(params.get("rebal_freq", 10))
    buf = float(params.get("buffer_l1", 0.10))

    r = panel.sleeve_returns_cny.fillna(0.0)
    base = corr_adjusted_risk_parity(r, vol_window=vw, corr_window=90)
    mu = r.rolling(qw, min_periods=max(15, qw // 3)).mean() * 250.0
    sd = (r.rolling(qw, min_periods=max(15, qw // 3)).std() * np.sqrt(250.0)).clip(lower=0.02)
    sr = (mu / sd).clip(-2.5, 2.5).fillna(0.0)
    q_mult = 1.0 + ts * np.tanh(sr * 0.7)
    w = base * q_mult
    w = w.div(w.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(1.0 / len(ALL_SLEEVES))
    scaled = scale_to_target_vol(w, r, target_vol=tv, vol_window=45, max_total=1.90)
    return apply_rebalance_buffer(scaled, rebal_freq=rf, buffer_l1=buf)
''',
        ),
        MetaAllocatorSpec(
            allocator_id="ficc_fixed_balanced_anchor",
            name="全天候低换手固定风险锚 (60%中美债 + 28%金银 + 12%外汇)",
            family="fixed_anchor",
            hypothesis="经典 36% 中债底仓 + 12% 中债RV + 12% 美债期货（债券大类合计 60%）+ 19% 黄金 + 9% 白银 + 12% 外汇，按目标波动率温和缩放作为低换手参照锚。",
            params={"target_vol": 0.068, "rebal_freq": 20, "buffer_l1": 0.12},
            code='''
def allocate_sleeves(panel, params):
    tv = float(params.get("target_vol", 0.068))
    rf = int(params.get("rebal_freq", 20))
    buf = float(params.get("buffer_l1", 0.12))
    base = pd.DataFrame({
        "cn_bond_pm": 0.36, "cn_bond_rv": 0.12, "us_treasury": 0.12,
        "gold": 0.19, "silver": 0.09, "fx": 0.12,
    }, index=panel.dates)
    scaled = scale_to_target_vol(base, panel.sleeve_returns_cny, target_vol=tv, vol_window=60, max_total=1.90)
    return apply_rebalance_buffer(scaled, rebal_freq=rf, buffer_l1=buf)
''',
        ),
    ]


@dataclass
class ArchivedMetaAllocator:
    niche_key: str
    family: str
    spec: MetaAllocatorSpec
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


class MasterMetaRSI:
    """Layer-2 Meta-Allocator MAP-Elites Archive + L3 Memory 2.0 Evolver."""

    def __init__(self, config: MasterSystemConfig) -> None:
        self.config = config
        self.rng = random.Random(config.rsi.random_seed)
        self.elites: dict[str, ArchivedMetaAllocator] = {}
        self.stepping_pool: dict[str, ArchivedMetaAllocator] = {}
        self.history: list[dict[str, Any]] = []
        self.op_weights: dict[str, float] = dict(DEFAULT_ALLOCATOR_OPS)
        self.permanent_invariants: list[str] = list(PERMANENT_MASTER_INVARIANTS)
        self.adaptive_rules: list[str] = []

    def register(self, spec: MetaAllocatorSpec, res: MetaAllocatorEvalResult) -> str:
        if not res.passed_audit or res.dev_metrics is None or res.wf_metrics is None or res.wf_2x_metrics is None:
            return "rejected_audit"
        item = ArchivedMetaAllocator(
            niche_key=spec.family,
            family=spec.family,
            spec=spec,
            dev_sharpe=res.dev_metrics.sharpe,
            wf_sharpe=res.wf_metrics.sharpe,
            wf_2x_sharpe=res.wf_2x_metrics.sharpe,
            wf_cagr=res.wf_metrics.cagr,
            wf_vol=res.wf_metrics.annual_vol,
            wf_max_dd=res.wf_metrics.max_drawdown,
            wf_dsr_prob=res.wf_metrics.dsr_prob,
            plateau_retention=res.plateau_retention,
            fitness_score=res.fitness_score,
            promoted=res.promoted,
        )
        cur_s = self.stepping_pool.get(spec.family)
        if cur_s is None or item.fitness_score > cur_s.fitness_score:
            self.stepping_pool[spec.family] = item
        if not res.promoted:
            return "parked_stepping_stone"
        inc = self.elites.get(spec.family)
        if inc is None:
            self.elites[spec.family] = item
            return f"new_elite:{spec.family}"
        if item.fitness_score > inc.fitness_score + 0.01:
            self.elites[spec.family] = item
            return f"replaced_elite:{spec.family}"
        return "dominated_by_incumbent"

    def champion(self) -> ArchivedMetaAllocator | None:
        pool = sorted(self.elites.values(), key=lambda x: x.fitness_score, reverse=True)
        if pool:
            return pool[0]
        sp = sorted(self.stepping_pool.values(), key=lambda x: x.fitness_score, reverse=True)
        return sp[0] if sp else None

    def _propose(self, gen: int, ci: int, parent: MetaAllocatorSpec, existing_ids: set[str]) -> tuple[MetaAllocatorSpec, str]:
        ops = list(self.op_weights.keys())
        op = self.rng.choices(ops, weights=[max(0.1, self.op_weights[o]) for o in ops], k=1)[0]
        p = dict(parent.params)
        code = parent.code
        fam = parent.family

        if op == "rebal_buffer_throttle":
            p["rebal_freq"] = min(25, max(5, int(p.get("rebal_freq", 10)) + self.rng.choice([-3, 3, 5, 8])))
            p["buffer_l1"] = round(min(0.24, max(0.06, float(p.get("buffer_l1", 0.10)) + self.rng.choice([-0.02, 0.03, 0.05]))), 3)
            hyp = f"{parent.hypothesis}；[G{gen}] 调优跨仓再平衡频率 ({p['rebal_freq']}d) 与 L1 缓冲带 ({p['buffer_l1']})。"
        elif op == "vol_target_tune":
            p["target_vol"] = round(self.rng.uniform(0.060, 0.080), 3)
            if "vol_w" in p:
                p["vol_w"] = max(25, int(round(float(p["vol_w"]) * self.rng.uniform(0.75, 1.35))))
            hyp = f"{parent.hypothesis}；[G{gen}] 校准全天候组合目标波动率至 {p['target_vol']:.1%}。"
        elif op == "drawdown_circuit_breaker":
            dd_thr = round(self.rng.uniform(0.035, 0.065), 3)
            p["dd_trigger"] = dd_thr
            if "_dd_shield_wrapped" not in code:
                code = code.rstrip() + '''

_dd_shield_wrapped = allocate_sleeves
def allocate_sleeves(panel, params):
    w = _dd_shield_wrapped(panel, params)
    thr = float(params.get("dd_trigger", 0.045))
    pr = (w.shift(1).fillna(0.0) * panel.sleeve_returns_cny.fillna(0.0)).sum(axis=1)
    eq = (1.0 + pr).cumprod()
    dd = (eq / eq.cummax()) - 1.0
    scale = pd.Series(1.0, index=panel.dates).where(dd > -thr, 0.65)
    return w.mul(scale, axis=0)
'''
            hyp = f"{parent.hypothesis}；[G{gen}] 叠加组合层回撤熔断盾（回撤超 {dd_thr:.1%} 自动降仓至 65%）。"
        elif op == "sleeve_quality_tilt":
            p["q_tilt"] = round(self.rng.uniform(0.15, 0.35), 3)
            if "_q_tilt_wrapped" not in code:
                code = code.rstrip() + '''

_q_tilt_wrapped = allocate_sleeves
def allocate_sleeves(panel, params):
    w = _q_tilt_wrapped(panel, params)
    qt = float(params.get("q_tilt", 0.25))
    r = panel.sleeve_returns_cny.fillna(0.0)
    mu = r.rolling(80, min_periods=25).mean() * 250.0
    sd = (r.rolling(80, min_periods=25).std() * np.sqrt(250.0)).clip(lower=0.02)
    mult = 1.0 + qt * np.tanh((mu / sd).clip(-2.5, 2.5).fillna(0.0) * 0.65)
    out = w * mult
    tot_orig = w.sum(axis=1).clip(lower=1e-6)
    tot_new = out.sum(axis=1).clip(lower=1e-6)
    return apply_rebalance_buffer(out.mul(tot_orig / tot_new, axis=0), rebal_freq=int(params.get("rebal_freq", 10)), buffer_l1=float(params.get("buffer_l1", 0.10)))
'''
                fam = "adaptive_momentum_rp"
            hyp = f"{parent.hypothesis}；[G{gen}] 叠加 80 日 6 子仓因果夏普质量倾斜 ({p['q_tilt']}) 动态增配顺风子仓。"
        else:
            p["vix_boost"] = round(self.rng.uniform(0.15, 0.35), 3)
            if "_macro_tilt_wrapped" not in code:
                code = code.rstrip() + '''

_macro_tilt_wrapped = allocate_sleeves
def allocate_sleeves(panel, params):
    w = _macro_tilt_wrapped(panel, params)
    vb = float(params.get("vix_boost", 0.22))
    v_hi = (panel.macro["VIX"] > 23.0).astype(float)
    out = w.copy()
    out["gold"] = out["gold"] * (1.0 + vb * v_hi)
    out["us_treasury"] = out["us_treasury"] * (1.0 + vb * v_hi)
    out["cn_bond_pm"] = out["cn_bond_pm"] * (1.0 + 0.7 * vb * v_hi)
    out["silver"] = out["silver"] * (1.0 - vb * v_hi)
    out["fx"] = out["fx"] * (1.0 - 0.8 * vb * v_hi)
    return apply_rebalance_buffer(out, rebal_freq=int(params.get("rebal_freq", 10)), buffer_l1=float(params.get("buffer_l1", 0.10)))
'''
                fam = "macro_regime_rp"
            hyp = f"{parent.hypothesis}；[G{gen}] 叠加 VIX 避险体制动态倾斜（危机期自动增配美债+中债+黄金、压降白银+外汇）。"

        if len(p) > 8:
            p = {k: p[k] for k in list(p.keys())[-8:]}
        aid = f"master_g{gen}_{ci}_{op[:8]}"
        while aid in existing_ids:
            aid += "x"
        return MetaAllocatorSpec(aid, f"{parent.name} [G{gen} {op}]", fam, hyp, code, p, gen, parent.allocator_id, op), op

    def _meta_reflect(self, gen: int) -> None:
        decay = self.config.rsi.l3_ema_decay
        op_s: dict[str, float] = {}
        op_d: dict[str, float] = {}
        for rec in self.history:
            op = rec.get("operator")
            if op in self.op_weights:
                w = decay ** max(0, gen - int(rec.get("generation", 0)))
                val = float(rec.get("fitness_delta", 0.0)) + (0.20 if rec.get("promoted") else -0.10)
                op_s[op] = op_s.get(op, 0.0) + w * val
                op_d[op] = op_d.get(op, 0.0) + w
        for op, s in op_s.items():
            avg_g = s / max(op_d[op], 1e-9)
            self.op_weights[op] = round(max(0.25, min(3.5, math.exp(2.2 * avg_g))), 3)

        top_rej: dict[str, int] = {}
        for rec in self.history:
            if not rec.get("promoted"):
                for rs in rec.get("rejection_reasons", []):
                    tag = str(rs).split("(")[0].strip()
                    top_rej[tag] = top_rej.get(tag, 0) + 1
        if top_rej.get("FAILED_2X_STRESS", 0) > 0:
            rule = "2× 跨仓再平衡压测拦截：维持再平衡周期 >= 10d 与 L1 缓冲带 >= 0.10。"
            if rule not in self.adaptive_rules:
                self.adaptive_rules.append(rule)
        self.adaptive_rules = self.adaptive_rules[-6:]

    def run(self, panel: MasterFICCPanel) -> None:
        for sp in get_seed_meta_allocators():
            nt = len(self.history) + 1
            res = evaluate_meta_allocator_for_rsi(
                CompiledMetaAllocator(sp), panel, self.config.splits, self.config.risk, self.config.anti_cheat, nt, sp.code,
            )
            act = self.register(sp, res)
            self.history.append({
                "allocator_id": sp.allocator_id, "family": sp.family, "generation": 0, "operator": "seed",
                "passed_audit": res.passed_audit, "promoted": res.promoted, "fitness_score": res.fitness_score,
                "fitness_delta": 0.0, "rejection_reasons": res.rejection_reasons, "action": act,
            })
            logger.info("  [Seed Alloc ] %-28s | %-22s | %s", sp.allocator_id, act, res.diagnostic_summary)

        existing = {r["allocator_id"] for r in self.history}
        for gen in range(1, self.config.rsi.generations + 1):
            stones = sorted(
                list({e.spec.allocator_id: e for e in (*self.elites.values(), *self.stepping_pool.values())}.values()),
                key=lambda x: x.fitness_score, reverse=True,
            )[:4]
            for ci in range(self.config.rsi.candidates_per_gen):
                parent = stones[ci % len(stones)]
                cand, op = self._propose(gen, ci, parent.spec, existing)
                existing.add(cand.allocator_id)
                nt = len(self.history) + 1
                res = evaluate_meta_allocator_for_rsi(
                    CompiledMetaAllocator(cand), panel, self.config.splits, self.config.risk, self.config.anti_cheat, nt, cand.code,
                )
                act = self.register(cand, res)
                self.history.append({
                    "allocator_id": cand.allocator_id, "family": cand.family, "generation": gen, "operator": op,
                    "parent_id": cand.parent_id, "passed_audit": res.passed_audit, "promoted": res.promoted,
                    "fitness_score": res.fitness_score, "fitness_delta": float(res.fitness_score - parent.fitness_score),
                    "rejection_reasons": res.rejection_reasons, "action": act,
                })
                logger.info("  [Alloc G%d.%d ] %-28s | %-22s | %s", gen, ci, cand.allocator_id, act, res.diagnostic_summary)
            if gen % self.config.rsi.meta_reflection_interval == 0 or gen == self.config.rsi.generations:
                self._meta_reflect(gen)

    def save(self, mem_dir: Path) -> None:
        mem_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "elites": [asdict(e) for e in sorted(self.elites.values(), key=lambda x: x.fitness_score, reverse=True)],
            "stepping_pool": [asdict(e) for e in sorted(self.stepping_pool.values(), key=lambda x: x.fitness_score, reverse=True)],
            "history": self.history,
            "op_weights": self.op_weights,
            "permanent_invariants": self.permanent_invariants,
            "adaptive_rules": self.adaptive_rules,
        }
        (mem_dir / "master_allocator_archive.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        lines = [
            "# 大 FICC（中债 + 美债 + 黄金 + 白银 + 外汇）元配置 RSI 活体手册 (L3 Memory 2.0)",
            "",
            f"_最后更新 (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}_",
            "",
            "## 1. 永久铁律（不可淘汰）",
            *[f"- {r}" for r in self.permanent_invariants],
            "",
            "## 2. 近期体制自适应观察",
            *([f"- {r}" for r in self.adaptive_rules] or ["- 暂无额外警告。"]),
            "",
            "## 3. 算子 EMA 自适应权重",
            *[f"- `{op}`: **{w:.3f}**" for op, w in sorted(self.op_weights.items(), key=lambda kv: kv[1], reverse=True)],
            "",
        ]
        (mem_dir / "research_playbook.md").write_text("\n".join(lines), encoding="utf-8")

    @classmethod
    def load(cls, config: MasterSystemConfig, mem_dir: Path) -> MasterMetaRSI:
        obj = cls(config)
        p = mem_dir / "master_allocator_archive.json"
        if not p.exists():
            return obj
        d = json.loads(p.read_text(encoding="utf-8"))
        for bname, tgt in (("elites", obj.elites), ("stepping_pool", obj.stepping_pool)):
            for item in d.get(bname, []):
                sp = MetaAllocatorSpec(**item["spec"])
                tgt[item["niche_key"]] = ArchivedMetaAllocator(
                    niche_key=item["niche_key"], family=item["family"], spec=sp,
                    dev_sharpe=float(item["dev_sharpe"]), wf_sharpe=float(item["wf_sharpe"]),
                    wf_2x_sharpe=float(item["wf_2x_sharpe"]), wf_cagr=float(item["wf_cagr"]),
                    wf_vol=float(item["wf_vol"]), wf_max_dd=float(item["wf_max_dd"]),
                    wf_dsr_prob=float(item["wf_dsr_prob"]), plateau_retention=float(item["plateau_retention"]),
                    fitness_score=float(item["fitness_score"]), promoted=bool(item["promoted"]),
                )
        obj.history = d.get("history", [])
        obj.op_weights = d.get("op_weights", dict(DEFAULT_ALLOCATOR_OPS))
        obj.permanent_invariants = d.get("permanent_invariants", list(PERMANENT_MASTER_INVARIANTS))
        obj.adaptive_rules = d.get("adaptive_rules", [])
        return obj
