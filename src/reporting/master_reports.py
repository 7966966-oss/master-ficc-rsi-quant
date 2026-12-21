"""Institutional CIO Reports for Unified 6-Sleeve Master FICC RSI (incl. US Treasury) & Shadow Reference Portfolio."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    ALL_SLEEVES,
    MasterRiskConfig,
    MasterSplitConfig,
    REPORT_GROUP_ORDER,
    SLEEVE_CN_NAMES,
    UNFUNDED_EXCESS_SLEEVES,
)
from src.data.bridge import MasterFICCPanel
from src.engine.allocator_backtester import MasterBacktestTrace, compute_master_metrics
from src.engine.metrics import compute_return_stats
from src.portfolio.risk_engine import UnifiedRiskSnapshot
from src.portfolio.shadow_oms import ShadowPortfolioRunResult
from src.portfolio.signal_inspector import IndependentSignalSnapshot, inspect_daily_independent_signals
from src.rsi.meta_rsi import ArchivedMetaAllocator, MasterMetaRSI


def _fmt_pct(val: float, digits: int = 2, signed: bool = True) -> str:
    if not np.isfinite(val):
        return "N/A"
    return f"{val:+.{digits}%}" if signed else f"{val:.{digits}%}"


def _fmt_wan(val_cny: float, signed: bool = True) -> str:
    w = val_cny / 1e4
    return f"{w:+,.2f}万" if signed else f"{w:,.2f}万"


def _fmt_slip_wan(val_wan: float) -> str:
    v = abs(float(val_wan))
    return "0.00" if v < 5e-3 else f"-{v:.2f}"


def _compute_sleeve_period_stats(
    ret_s: pd.Series,
    dr007: pd.Series,
    trading_days: float = 250.0,
    is_excess_return: bool = False,
) -> dict[str, float]:
    st = compute_return_stats(
        returns=ret_s.fillna(0.0),
        dr007_series=None if is_excess_return else dr007,
        is_excess_return=is_excess_return,
        fallback_ppy=trading_days,
    )
    return {
        "cum": st["total_return"],
        "cagr": st["cagr"],
        "vol": st["annual_vol"],
        "sharpe": st["sharpe"],
        "max_dd": st["max_drawdown"],
    }


def _compute_shadow_kpis(shadow: ShadowPortfolioRunResult, dr007: pd.Series, trading_days: float = 250.0) -> dict[str, Any]:
    df = shadow.nav_history.copy()
    df["dt"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["dt"], keep="last").set_index("dt").sort_index()
    r = df["daily_return"].fillna(0.0)
    n = len(r)

    stats = compute_return_stats(r, dr007_series=dr007, is_excess_return=False, fallback_ppy=trading_days)
    cum = float(df["nav"].iloc[-1] - 1.0)
    dd = df["drawdown"]
    max_dd = float(dd.min()) if len(dd) else 0.0
    max_dd_date = str(dd.idxmin().date()) if len(dd) else shadow.end_date
    cur_dd = float(dd.iloc[-1]) if len(dd) else 0.0
    calmar = float(stats["cagr"] / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0

    last_dt = df.index[-1]
    ret_1d = float(r.iloc[-1])
    pnl_1d = float(df["daily_pnl_cny"].iloc[-1])
    ret_5d = float(df["nav"].iloc[-1] / df["nav"].iloc[max(0, n - 6)] - 1.0) if n >= 2 else 0.0

    mtd_mask = (df.index.year == last_dt.year) & (df.index.month == last_dt.month)
    mtd_idx = df.index[mtd_mask]
    if len(mtd_idx) >= 1:
        pos0 = df.index.get_loc(mtd_idx[0])
        base_mtd = float(df["nav"].iloc[pos0 - 1]) if isinstance(pos0, (int, np.integer)) and int(pos0) > 0 else 1.0
        ret_mtd = float(df["nav"].iloc[-1] / base_mtd - 1.0)
    else:
        ret_mtd = 0.0

    ytd_mask = df.index.year == last_dt.year
    ytd_idx = df.index[ytd_mask]
    if len(ytd_idx) >= 1:
        pos0 = df.index.get_loc(ytd_idx[0])
        base_ytd = float(df["nav"].iloc[pos0 - 1]) if isinstance(pos0, (int, np.integer)) and int(pos0) > 0 else 1.0
        ret_ytd = float(df["nav"].iloc[-1] / base_ytd - 1.0)
    else:
        ret_ytd = 0.0

    pos_days = int((r > 0).sum())
    win_day_ratio = pos_days / max(n, 1)

    return {
        "n_days": n,
        "cum_return": cum,
        "cagr": stats["cagr"],
        "annual_vol": stats["annual_vol"],
        "sharpe": stats["sharpe"],
        "sortino": stats["sortino"],
        "calmar": calmar,
        "max_dd": max_dd,
        "max_dd_date": max_dd_date,
        "cur_dd": cur_dd,
        "ret_1d": ret_1d,
        "pnl_1d_cny": pnl_1d,
        "ret_5d": ret_5d,
        "ret_mtd": ret_mtd,
        "ret_ytd": ret_ytd,
        "win_day_ratio": win_day_ratio,
        "avg_gross_leverage": float(df["gross_leverage"].mean()),
    }


def _render_data_provenance_banner(panel: MasterFICCPanel) -> list[str]:
    """Render transparent real-data freshness, provenance & degraded-feed disclosures."""
    lines: list[str] = []
    if panel.domain_last_real_date:
        fresh_str = " | ".join(f"{k}: `{v}`" for k, v in sorted(panel.domain_last_real_date.items()))
        lines.append(f"> **真实市场数据新鲜度**: {fresh_str}  ")
    if panel.degraded_warnings:
        lines.append("> **数据质量/延迟预警**: " + " ; ".join(panel.degraded_warnings) + "  ")
    if panel.proxy_disclosures:
        lines.append("> **曲线来源披露**: " + " ; ".join(panel.proxy_disclosures) + "  ")
    return lines


def _render_category_summary_table(cat_df: pd.DataFrame) -> list[str]:
    lines = [
        "| 资产分类 / 子类 | 持仓笔数 | 净权重 | 总权重 | 净名义本金 (万) | 总名义本金 (万) | 核心风险敏感度 | 浮动盈亏 (万) | 累计 Carry (万) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for _, row in cat_df.iterrows():
        lvl = str(row["level"])
        name = str(row["category_name"])
        bold = lvl in ("asset_class_subtotal", "portfolio_total")
        n_disp = f"**{name}**" if bold else name
        lines.append(
            f"| {n_disp} | {int(row['position_count'])} | "
            f"`{float(row['net_weight_pct']):+.2f}%` | `{float(row['gross_weight_pct']):.2f}%` | "
            f"`{float(row['net_notional_wan']):+,.1f}` | `{float(row['gross_notional_wan']):,.1f}` | "
            f"{row['risk_sensitivity']} | `{float(row['unrealized_pnl_wan']):+,.2f}` | "
            f"`{float(row['carry_accrued_wan']):+,.2f}` |"
        )
    return lines


def _render_grouped_positions_sections(pos_df: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    if len(pos_df) == 0:
        lines.append("- 当前空仓观望，无在途持仓。")
        return lines

    for grp in REPORT_GROUP_ORDER:
        sub = pos_df[pos_df["report_group"] == grp]
        lines.append(f"#### 【{grp}】({len(sub)} 笔持仓)")
        lines.append("")
        if len(sub) == 0:
            lines.append("- 当前该大类无活跃持仓。")
            lines.append("")
            continue
        lines.extend([
            "| 子类 | 子仓 | 品种 | 方向 | 净权重 | 名义本金 (万) | 实盘折算数量 (动态手数/面值) | 核心风险 | 成本均价/YTM | 最新价/YTM | 持仓日 | 浮盈 (万) | 预警 |",
            "|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---|",
        ])
        for _, r in sub.iterrows():
            lvl_disp = f"`{float(r['current_level']):.4f}`"
            if "clean_price" in r.index and pd.notna(r["clean_price"]):
                lvl_disp += f" (净价 `{float(r['clean_price']):.2f}`)"
            lines.append(
                f"| {r['sub_category_cn']} | `{r['sleeve']}` | `{r['code']}` {r['cn_name']} | **{r['direction']}** | "
                f"`{float(r['weight_pct']):+.2f}%` | `{float(r['notional_wan_cny']):+,.1f}` | {r['quantity_desc']} | "
                f"{r['risk_sensitivity']} | `{float(r['avg_entry_level']):.4f}` | {lvl_disp} | "
                f"{int(r['holding_days'])} | `{float(r['unrealized_wan_cny']):+,.2f}` | `{r['stop_alert']}` |"
            )
        lines.append("")
    return lines


def _render_pretrade_blotter_section(pending_df: pd.DataFrame | None, as_of: str) -> list[str]:
    """Render actionable T+1 net-by-contract Pre-Trade Execution Blotter for PM review."""
    lines: list[str] = [
        f"### T+1 实盘盘前净额下单指令单 (基于 `{as_of}` 收盘信号 -> 下一交易日开盘执行参考)",
        "",
    ]
    if pending_df is None or len(pending_df) == 0:
        lines.append("- 当前无跨日待执行调仓指令。")
        return lines

    act_df = pending_df[pending_df["action"] != "HOLD_IN_BUFFER"]
    hold_cnt = int((pending_df["action"] == "HOLD_IN_BUFFER").sum())
    if len(act_df) == 0:
        lines.append(f"- 全部 `{hold_cnt}` 个在途/目标合约均处于稳态缓冲带内，**T+1 无需新增开平仓交易**。")
        return lines

    tot_est_slip = float(act_df["est_slippage_cny"].sum())
    lines.extend([
        f"- **待执行净额指令**: `{len(act_df)}` 笔合约（另有 `{hold_cnt}` 笔处于缓冲带内维持不动，跨子仓同合约已自动净额轧差；预计总冲击成本 `¥{tot_est_slip:,.0f}`）。",
        "",
        "| 分类 | 品种 | 来源子仓 | T+1 动作 | 现净权重 -> 目标净权重 | 净下单额 (万) | 实盘净下单数量 (取整) | 参考价/YTM | 预估滑点 (元) | 说明 |",
        "|---|---|---|---|---|---:|---|---:|---:|---|",
    ])
    for _, r in act_df.iterrows():
        ref_s = f"`{float(r['ref_level']):.4f}`"
        if "clean_price" in r.index and pd.notna(r["clean_price"]):
            ref_s += f" (净价 `{float(r['clean_price']):.2f}`)"
        lines.append(
            f"| {r['report_group']} | `{r['code']}` {r['cn_name']} | `{r['contributing_sleeves']}` | **{r['action']}** | "
            f"`{float(r['current_net_weight_pct']):+.2f}% -> {float(r['target_net_weight_pct']):+.2f}%` | "
            f"`{float(r['order_notional_wan']):+,.1f}` | {r['order_qty_desc']} | {ref_s} | "
            f"`{float(r['est_slippage_cny']):,.0f}` | {r['note']} |"
        )
    return lines


def generate_master_rsi_report(
    panel: MasterFICCPanel,
    rsi: MasterMetaRSI,
    champ_wf_trace: MasterBacktestTrace,
    wf_start: str,
    wf_end: str,
    out_path: Path,
    splits: MasterSplitConfig | None = None,
) -> Path:
    """Write Layer-2 Cross-Sleeve Meta-Allocator RSI evolution report (strictly <= wf_end)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    champ = rsi.champion()
    dr_wf = panel.macro["DR007"].loc[wf_start:wf_end]
    dev_end_s = splits.dev_end if splits else "2022-12-30"
    shadow_start_s = splits.shadow_start if splits else "2025-01-01"

    lines: list[str] = [
        "# 大 FICC 统一元配置 RSI 进化报告 (6子仓: 中债 + 美债 + 黄金 + 白银 + 外汇)",
        "",
        f"> 生成时间 (UTC): `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`  ",
        f"> 数据联邦源: `{panel.source}` (覆盖 `{len(panel.instrument_meta)}` 个交易标的)  ",
        f"> 进化严格隔离窗: **Dev (`<= {dev_end_s}`) + Walk-Forward (`{wf_start} ~ {wf_end}`)**（`>= {shadow_start_s}` 模拟实盘窗物理不可见）",
        "",
        "## 1. 三层联邦大 FICC 架构与底层 6 子仓冠军",
        "",
        "| 资产大类 | 子仓代码 | 业务定位 | 底层引擎 | 活跃冠军策略 ID | Layer-2 保证金/资金占用 |",
        "|---|---|---|---|---|---|",
    ]
    cls_disp = {
        "cn_bond_pm": "债券类 (中债)", "cn_bond_rv": "债券类 (中债)", "us_treasury": "债券类 (美债)",
        "gold": "贵金属-黄金类", "silver": "贵金属-白银类", "fx": "外汇类",
    }
    margin_disp = {
        "cn_bond_pm": "100% (现券本金)", "cn_bond_rv": "100% (含内部现金缓冲)", "us_treasury": "6% (CME美债期货)",
        "gold": "12% (内外盘期货)", "silver": "15% (内外盘期货)", "fx": "8% (机构外汇保证金)",
    }
    engine_disp = {
        "cn_bond_pm": "cn-bond-rsi-quant", "cn_bond_rv": "cn-bond-rsi-quant", "us_treasury": "native src/us_treasury",
        "gold": "global-ficc-rsi-quant", "silver": "global-ficc-rsi-quant", "fx": "global-ficc-rsi-quant",
    }
    for sk in ALL_SLEEVES:
        lines.append(
            f"| {cls_disp[sk]} | `{sk}` | {SLEEVE_CN_NAMES[sk]} | `{engine_disp[sk]}` | "
            f"`{panel.champion_ids.get(sk, 'N/A')}` | {margin_disp[sk]} |"
        )

    lines.extend([
        "",
        f"## 2. 跨资产合成协同效应检验 (Walk-Forward `{wf_start} ~ {wf_end}`)",
        "",
        "> 口径说明：现金全额出资的中债子仓 (`cn_bond_pm`/`cn_bond_rv`) 与组合总收益均按「超 DR007 收益」计算夏普；无本金占用期货/外汇超额收益子仓 (`us_treasury`/`gold`/`silver`/`fx`) 已为纯超额收益，不再重复扣减 DR007。",
        "",
        "| 策略 / 单子仓 | 区间累计收益 | 年化 CAGR | 年化波动率 | 夏普比率 | 最大回撤 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for sk in ALL_SLEEVES:
        st = _compute_sleeve_period_stats(
            panel.sleeve_returns_cny.loc[wf_start:wf_end, sk],
            dr_wf,
            is_excess_return=(sk in UNFUNDED_EXCESS_SLEEVES),
        )
        lines.append(
            f"| 单子仓: {SLEEVE_CN_NAMES[sk]} | {_fmt_pct(st['cum'])} | {_fmt_pct(st['cagr'])} | "
            f"{_fmt_pct(st['vol'], signed=False)} | {st['sharpe']:.2f} | {_fmt_pct(st['max_dd'])} |"
        )
    wf_m = compute_master_metrics(
        champ_wf_trace.net_returns.loc[wf_start:wf_end],
        champ_wf_trace.turnover.loc[wf_start:wf_end],
        champ_wf_trace.sleeve_weights.shift(1).fillna(0.0).sum(axis=1).loc[wf_start:wf_end],
        champ_wf_trace.collateral_carry.loc[wf_start:wf_end],
        champ_wf_trace.rebal_cost.loc[wf_start:wf_end],
        dr_wf,
        n_trials=max(1, len(rsi.history)),
    )
    lines.append(
        f"| **统一大 FICC 6子仓冠军 (`{champ.spec.allocator_id if champ else 'N/A'}`)** | "
        f"**{_fmt_pct(wf_m.total_return)}** | **{_fmt_pct(wf_m.cagr)}** | "
        f"**{_fmt_pct(wf_m.annual_vol, signed=False)}** | **{wf_m.sharpe:.2f}** | **{_fmt_pct(wf_m.max_drawdown)}** |"
    )

    lines.extend([
        "",
        "## 3. Layer-2 元配置 MAP-Elites 生态位冠军榜",
        "",
        "| 生态位家族 | 策略 ID | Dev 夏普 | WF 夏普 (1×) | WF 夏普 (2×压测) | WF CAGR | WF 波动率 | WF 最大回撤 | DSR 置信度 | ±10% 平台稳定性 | 单大类最大MRC | 综合适应度 | 晋升状态 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    all_cands = sorted(
        list({e.family: e for e in (*rsi.stepping_pool.values(), *rsi.elites.values())}.values()),
        key=lambda x: x.fitness_score,
        reverse=True,
    )
    for item in all_cands:
        tag = "PROMOTED (冠军)" if (champ and item.spec.allocator_id == champ.spec.allocator_id) else ("PROMOTED" if item.promoted else "STEPPING_STONE")
        mrc_v = getattr(item, "max_asset_class_mrc_pct", 0.0)
        lines.append(
            f"| `{item.family}` | `{item.spec.allocator_id}` | {item.dev_sharpe:.2f} | {item.wf_sharpe:.2f} | "
            f"{item.wf_2x_sharpe:.2f} | {_fmt_pct(item.wf_cagr)} | {_fmt_pct(item.wf_vol, signed=False)} | "
            f"{_fmt_pct(item.wf_max_dd)} | {item.wf_dsr_prob:.0%} | {item.plateau_retention:.0%} | "
            f"{mrc_v:.1f}% | {item.fitness_score:.3f} | {tag} |"
        )

    if champ is not None:
        lines.extend([
            "",
            "## 4. 当选大 FICC 冠军元配置解析",
            "",
            f"- **冠军 ID**: `{champ.spec.allocator_id}` ({champ.spec.name})",
            f"- **参数向量**: `{champ.spec.params}`",
            f"- **演化假设**: {champ.spec.hypothesis}",
            f"- **闲置保证金 DR007 利息年化贡献 (WF)**: `+{wf_m.collateral_carry_ann_pct:.2f}%`",
            f"- **跨仓再平衡摩擦年化损耗 (WF)**: `{wf_m.rebal_cost_ann_pct:+.2f}%` (年化单边换手 `{wf_m.annual_turnover:.2f}x`)",
        ])

    n_total = len(rsi.history)
    n_prom = sum(1 for r in rsi.history if r.get("promoted"))
    lines.extend([
        "",
        "## 5. L3 跨代研究记忆 2.0（防衰减结构化反思）",
        "",
        f"- 本轮共验证候选元配置 **{n_total}** 个，其中通过全部防过拟合/2×压测/DSR/平台/分散度门控晋升 **{n_prom}** 个。",
        "- **永久铁律（不可被压缩覆盖）**:",
        *[f"  - {r}" for r in rsi.permanent_invariants],
        "- **算子 EMA 自适应权重**:",
        *[f"  - `{op}`: `{w:.3f}`" for op, w in sorted(rsi.op_weights.items(), key=lambda kv: kv[1], reverse=True)],
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def generate_shadow_portfolio_report(
    panel: MasterFICCPanel,
    champ: ArchivedMetaAllocator,
    shadow: ShadowPortfolioRunResult,
    risk_snap: UnifiedRiskSnapshot,
    master_weights: pd.DataFrame,
    risk_cfg: MasterRiskConfig,
    out_path: Path,
    pending_orders_df: pd.DataFrame | None = None,
) -> Path:
    """Write full institutional CNY 100M Shadow Reference Portfolio report with categorized holdings & daily changes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dr_sim = panel.macro["DR007"].loc[shadow.start_date:shadow.end_date]
    kpi = _compute_shadow_kpis(shadow, dr_sim, trading_days=risk_cfg.trading_days_per_year)
    final_usd = shadow.final_equity_cny / max(shadow.final_usdcny, 1e-6)
    tot_pnl = shadow.final_equity_cny - shadow.initial_capital_cny
    n_inst = len(panel.instrument_meta)
    tv_lo = max(0.02, risk_cfg.target_annual_vol - 0.008)
    tv_hi = risk_cfg.target_annual_vol + 0.012
    margin_note = (
        "剩余闲置现金持续享受银行间 DR007 利息保护"
        if risk_snap.margin_utilization_pct <= 100.0
        else "超额现券资金占用部分按银行间 R007 回购利率计提融资成本"
    )

    lines: list[str] = [
        "# 大 FICC 统一模拟参照组合报告 (中债 + 美债 + 黄金 + 白银 + 外汇)",
        "",
        f"> 模拟区间 (100% 样本外冷库实盘演练): **`{shadow.start_date}` 至 `{shadow.end_date}`** ({kpi['n_days']} 个交易日)  ",
        f"> 基准货币与初始本金: **¥{shadow.initial_capital_cny/1e8:.2f} 亿元人民币** (折合 USD 等值参照)  ",
        f"> 驱动元配置冠军: `{champ.spec.allocator_id}` (`{champ.family}`，目标年化波动率 `{risk_cfg.target_annual_vol:.1%}`)  ",
        f"> 严格执行机制: **T-1 收盘生成 6 子仓 + {n_inst} 标的信号 -> T 日开盘模拟 OMS 净额执行与复式记账，零前视泄漏；T 日收盘产出 T+1 实盘下单指令单**  ",
        *_render_data_provenance_banner(panel),
        "",
        "## 1. 核心净值与风险调整绩效 (100% Out-of-Sample)",
        "",
        "| 核心指标 | 模拟参照组合实绩 | 说明 |",
        "|---|---:|---|",
        f"| 期末总权益 (CNY) | **¥{shadow.final_equity_cny/1e8:.4f} 亿** ({_fmt_wan(tot_pnl)} 净盈亏) | 折合 `USD {final_usd/1e6:,.2f}M` (按 USDCNY `{shadow.final_usdcny:.4f}`) |",
        f"| 期末单位净值 (NAV) | **{shadow.final_nav:.4f}** | 成立日 `{shadow.start_date}` 锚定 `1.0000` |",
        f"| 区间累计收益率 | **{_fmt_pct(kpi['cum_return'])}** | 今日 `{_fmt_pct(kpi['ret_1d'])}` / 近 5 日 `{_fmt_pct(kpi['ret_5d'])}` / MTD `{_fmt_pct(kpi['ret_mtd'])}` / YTD `{_fmt_pct(kpi['ret_ytd'])}` |",
        f"| 年化收益率 (CAGR) | **{_fmt_pct(kpi['cagr'])}** | 按自然日历精确折算；扣除全部滑点、展期成本与回购融资并计入 DR007 利息 |",
        f"| 年化实现波动率 | **{_fmt_pct(kpi['annual_vol'], signed=False)}** | 锚定全天候均衡 FICC 风险预算 (`{tv_lo:.1%} ~ {tv_hi:.1%}`) |",
        f"| 年化夏普比率 (超 DR007) | **{kpi['sharpe']:.2f}** | 索提诺比率 `{kpi['sortino']:.2f}` / 卡玛比率 `{kpi['calmar']:.2f}` |",
        f"| 区间最大回撤 (MaxDD) | **{_fmt_pct(kpi['max_dd'])}** | 发生于 `{kpi['max_dd_date']}`；当前动态回撤 `{_fmt_pct(kpi['cur_dd'])}` |",
        f"| 日度胜率 / 平均总杠杆 | `{kpi['win_day_ratio']:.1%}` / `{kpi['avg_gross_leverage']:.2f}x` | 当前总杠杆 `{risk_snap.gross_leverage:.2f}x`，保证金/本金占用 `{risk_snap.margin_utilization_pct:.1f}%` |",
        "",
        "## 2. 独立资产负债表与流量复式损益核对 (Double-Entry Reconciliation)",
        "",
        "| 会计科目 | 累计金额 (万元 CNY) | 占期初本金比例 | 会计勾稽说明 |",
        "|---|---:|---:|---|",
        f"| 期初投入本金 | `{shadow.initial_capital_cny/1e4:,.2f}万` | `100.00%` | 人民币本位币初始资本 |",
        f"| `+` 累计已实现交易盈亏 | `{_fmt_wan(shadow.cum_realized_pnl_cny)}` | `{_fmt_pct(shadow.cum_realized_pnl_cny / shadow.initial_capital_cny)}` | 平仓、反手与减仓兑现的价差、票息与展期损益 |",
        f"| `+` 当前在途持仓浮动盈亏 | `{_fmt_wan(shadow.open_unrealized_pnl_cny)}` | `{_fmt_pct(shadow.open_unrealized_pnl_cny / shadow.initial_capital_cny)}` | 按 `{shadow.end_date}` 最新市值/收益率盯市 |",
        f"| ` ` *(附注: 期间累计票息/展期 Carry)* | *`{_fmt_wan(shadow.cum_carry_accrued_cny)}`* | *`{_fmt_pct(shadow.cum_carry_accrued_cny / shadow.initial_capital_cny)}`* | *已包含在上述已实现与浮动盈亏中（不重复加计）* |",
        f"| `+` 闲置保证金 DR007 利息收入 | `{_fmt_wan(shadow.cum_collateral_interest_cny)}` | `{_fmt_pct(shadow.cum_collateral_interest_cny / shadow.initial_capital_cny)}` | 扣除本金与期货保证金后的闲置现金按 ACT/365 `DR007 - 20bp` 计息 |",
        f"| `-` 现券回购融资与融券成本 (R007) | `-{((shadow.cum_repo_funding_cny + shadow.cum_short_borrow_cny)/1e4):,.2f}万` | `-{(shadow.cum_repo_funding_cny + shadow.cum_short_borrow_cny)/shadow.initial_capital_cny:.2%}` | 资金缺口按 R007 计息（与 DR007 严格互斥）；空现券加计融券费 |",
        f"| `-` 累计交易滑点与冲击成本 | `-{shadow.cum_slippage_cny/1e4:,.2f}万` | `-{shadow.cum_slippage_cny/shadow.initial_capital_cny:.2%}` | 按 {n_inst} 个品种跨子仓净额轧差后的真实单边买卖点差/久期冲击扣减 |",
        f"| **期末净资产总权益 (资产负债表)** | **`{shadow.final_equity_cny/1e4:,.2f}万`** | **`{shadow.final_nav:.2%}`** | **现金余额 `¥{shadow.cash_balance_cny/1e4:,.1f}万` + 现券市值；BS vs Flow 残差 `¥{shadow.accounting_residual_cny:.4f}` (历史最大 `¥{shadow.max_daily_residual_cny:.4f}`)** |",
        "",
        "## 3. 模拟 OMS 开关仓执行质量统计 (净滑点后口径)",
        "",
    ]
    cs = shadow.closed_trade_stats
    action_counts = shadow.trades_df["action"].value_counts().to_dict() if len(shadow.trades_df) else {}
    act_summary = " / ".join(f"{k}: {v}笔" for k, v in action_counts.items()) if action_counts else "无交易"
    lines.extend([
        f"- **总模拟成交指令单**: `{int(cs['total_tickets'])}` 笔（明细分布: {act_summary}）",
        f"- **已平仓/大幅减仓兑现事件 (扣滑点后)**: `{int(cs['n_closed_events'])}` 次 | **胜率**: **`{cs['win_rate']:.1%}`** | **盈亏比 (Profit Factor)**: **`{cs['profit_factor']:.2f}`**",
        f"- **平均持仓周期**: `{cs['avg_holding_days']:.1f}` 个交易日 | **平均盈利**: `+{cs['avg_win_wan_cny']:,.2f}万` | **平均亏损**: `{cs['avg_loss_wan_cny']:,.2f}万`",
        "",
        f"## 4. 六大子仓业绩归因、持仓边际风险贡献与样本外相关性 (`{shadow.start_date} ~ {shadow.end_date}`)",
        "",
        "| 子仓 | 当前目标权重 | 持仓边际风险贡献 (MRC%) | 模拟累计盈亏 (万元) | 同期单子仓 CAGR | 同期单子仓夏普 | 同期单子仓最大回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    latest_w = master_weights.reindex(panel.dates).ffill().iloc[-1]
    for sk in ALL_SLEEVES:
        pnl_col = f"pnl_{sk}"
        s_pnl = float(shadow.nav_history[pnl_col].sum()) if pnl_col in shadow.nav_history.columns else 0.0
        st = _compute_sleeve_period_stats(
            panel.sleeve_returns_cny.loc[shadow.start_date:shadow.end_date, sk],
            dr_sim,
            is_excess_return=(sk in UNFUNDED_EXCESS_SLEEVES),
        )
        lines.append(
            f"| {SLEEVE_CN_NAMES[sk]} | `{float(latest_w[sk]):.1%}` | `{risk_snap.sleeve_risk_contrib_pct.get(sk, 0.0):.1f}%` | "
            f"`{_fmt_wan(s_pnl)}` | `{_fmt_pct(st['cagr'])}` | `{st['sharpe']:.2f}` | `{_fmt_pct(st['max_dd'])}` |"
        )

    lines.extend([
        "",
        "### 6×6 跨子仓日收益实现相关系数矩阵 (样本外)",
        "",
        "| 子仓 | " + " | ".join(f"`{sk}`" for sk in ALL_SLEEVES) + " |",
        "|---|" + "---:|" * len(ALL_SLEEVES),
    ])
    for r_sk in ALL_SLEEVES:
        row_vals = " | ".join(f"{float(risk_snap.sleeve_corr_matrix.loc[r_sk, c_sk]):+.2f}" for c_sk in ALL_SLEEVES)
        lines.append(f"| `{r_sk}` | {row_vals} |")

    lines.extend([
        "",
        "## 5. 跨大类 FICC 统一风险仪表盘与因子希腊字母",
        "",
        "| 风险维度 | 数值 | 资金 / 敞口尺度解释 |",
        "|---|---:|---|",
        f"| 95% 日度持仓模拟 VaR | **{_fmt_pct(risk_snap.var95_daily_pct, signed=False)}** (`{risk_snap.var95_daily_wan_cny:,.2f}万 CNY`) | 基于当前实际持仓的 250 日历史模拟前瞻 VaR（参考: 历史实现 95% VaR `{risk_snap.realized_var95_daily_pct:.2%}`） |",
        f"| 95% 日度尾部 CVaR (ES) | **{_fmt_pct(risk_snap.cvar95_daily_pct, signed=False)}** (`{risk_snap.cvar95_daily_wan_cny:,.2f}万 CNY`) | 击穿 95% VaR 后的条件平均单日亏损 |",
        f"| 99% 日度极端 VaR | **{_fmt_pct(risk_snap.var99_daily_pct, signed=False)}** (`{risk_snap.var99_daily_wan_cny:,.2f}万 CNY`) | 约每百个交易日一遇的极端波动日损失 |",
        f"| 中债组合 DV01 / 组合贡献久期 | **`{risk_snap.bond_dv01_wan_per_bp:+,.2f}万 / bp`** (`{risk_snap.bond_portfolio_duration:.2f} 年`) | 中债曲线平行下行 1bp 的估值变动 |",
        f"| **美债组合 DV01 / 组合贡献久期** | **`{risk_snap.ust_dv01_wan_per_bp:+,.2f}万 / bp`** (`{risk_snap.ust_portfolio_duration:.2f} 年`) | **美国国债曲线平行下行 1bp 的估值变动** |",
        f"| 中美债券合并总 DV01 / 总贡献久期 | **`{risk_snap.total_bond_dv01_wan_per_bp:+,.2f}万 / bp`** (`{risk_snap.total_bond_portfolio_duration:.2f} 年`) | 债券大类整体利率风险敞口 |",
        f"| 黄金净 Delta (内外盘合计) | **`{risk_snap.gold_net_delta_wan_per_1pct:+,.2f}万 / 1%`** | 黄金价格每上涨 1% 带来的组合净盈亏 |",
        f"| 白银净 Delta (内外盘合计) | **`{risk_snap.silver_net_delta_wan_per_1pct:+,.2f}万 / 1%`** | 白银价格每上涨 1% 带来的组合净盈亏 |",
        f"| 外汇全篮子美元净 Delta (含 G10) | **`{risk_snap.fx_net_usd_delta_wan_per_1pct:+,.2f}万 / 1%`** | 按精确美元方向符号汇总（其中 USDCNY/CNH 腿 `{risk_snap.fx_net_usdcny_delta_wan_per_1pct:+,.2f}万/1%`） |",
        f"| G10 交叉外汇总敞口 | **`{risk_snap.fx_g10_gross_wan:,.2f}万 CNY`** | EUR/JPY/GBP/AUD/CAD/CHF 活跃名义敞口绝对值之和 |",
        f"| 保证金与本金占用率 / 总杠杆 | **`{risk_snap.margin_utilization_pct:.1f}%`** / **`{risk_snap.gross_leverage:.2f}x`** | {margin_note} |",
        "",
        "## 6. 跨 FICC 联合极端压力测试 (含债券二阶凸性与汇兑联动，覆盖历史 + 对抗情景)",
        "",
        "| 极端联合压力情景 | 冲击设定 | 中债盈亏 | 美债盈亏 | 贵金属盈亏 | 外汇盈亏 | 组合合计盈亏 | 占净值比 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for st in risk_snap.stress_scenarios:
        lines.append(
            f"| {st.name} | {st.description} | `{st.cn_bond_pnl_wan:+,.1f}万` | `{st.ust_pnl_wan:+,.1f}万` | "
            f"`{st.metal_pnl_wan:+,.1f}万` | `{st.fx_pnl_wan:+,.1f}万` | **`{st.pnl_wan_cny:+,.1f}万`** | **`{_fmt_pct(st.pnl_pct)}`** |"
        )

    lines.extend([
        "",
        f"## 7. 分类持仓汇总、分组在途明细与 T+1 实盘下单指令单 (截至 `{shadow.end_date}`, 共 `{len(shadow.open_positions)}` 笔)",
        "",
        "### 7A. 资产大类与子类持仓汇总",
        "",
        *_render_category_summary_table(shadow.category_summary_df),
        "",
        "### 7B. 按大类分组的在途持仓明细",
        "",
        *_render_grouped_positions_sections(shadow.positions_df),
        *_render_pretrade_blotter_section(pending_orders_df, shadow.end_date),
        "",
        "## 8. 每日变化明细 (分类每日变动 + 最新日逐标的盯市变化)",
        "",
        "### 8A. 最近 5 个交易日大类每日变化明细",
        "",
        "| 日期 | 分类 | 昨日净权重 -> 今日净权重 | 净权重变动 | 净成交额 (万) | 当日盯市盈亏 (万) | 当日滑点 (万) | 当日净盈亏 (万) | 调仓笔数 | 在途笔数 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    last_5_dates = set(shadow.nav_history["date"].tail(5).tolist())
    cat_5 = shadow.daily_category_changes_df[shadow.daily_category_changes_df["date"].isin(last_5_dates)]
    if len(cat_5):
        for dt_v in sorted(last_5_dates, reverse=True):
            sub_c = cat_5[cat_5["date"] == dt_v]
            for _, cr in sub_c.iterrows():
                rg = str(cr["report_group"])
                is_tot = any(k in rg for k in ("合计", "资金融资", "融资净损益"))
                rg_disp = f"**{rg}**" if is_tot else rg
                lines.append(
                    f"| {cr['date']} | {rg_disp} | "
                    f"`{float(cr['prev_net_weight_pct']):+.2f}% -> {float(cr['new_net_weight_pct']):+.2f}%` | "
                    f"`{float(cr['delta_net_weight_pct']):+.2f}%` | `{float(cr['net_trade_wan']):+,.1f}` | "
                    f"`{float(cr['daily_mtm_pnl_wan']):+,.2f}` | `{_fmt_slip_wan(float(cr['daily_slippage_wan']))}` | "
                    f"`{float(cr['net_daily_pnl_wan']):+,.2f}` | {int(cr['trades_count'])} | {int(cr['active_positions'])} |"
                )

    lines.extend([
        "",
        f"### 8B. 最新交易日 (`{shadow.end_date}`) 逐标的持仓变化与盯市明细",
        "",
        "| 分类 | 子仓 | 品种 | 动作 | 昨日权重 -> 今日权重 | 净变幅 | 交易额 (万) | 昨日价/YTM -> 今日价/YTM | 当日 MTM (万) | 当日净盈亏 (万) | 原因 |",
        "|---|---|---|---|---|---:|---:|---|---:|---:|---|",
    ])
    today_pos = shadow.daily_position_changes_df[shadow.daily_position_changes_df["date"] == shadow.end_date].copy()
    if len(today_pos):
        today_pos["_is_hold"] = (today_pos["action"] == "HOLD").astype(int)
        today_pos = today_pos.sort_values(by=["_is_hold", "action", "daily_mtm_pnl_wan"], ascending=[True, True, False])
        for _, pr in today_pos.iterrows():
            act_s = f"**{pr['action']}**" if pr["action"] != "HOLD" else "HOLD"
            lines.append(
                f"| {pr['report_group']} | `{pr['sleeve']}` | `{pr['code']}` {pr['cn_name']} | {act_s} | "
                f"`{float(pr['prev_weight_pct']):+.2f}% -> {float(pr['new_weight_pct']):+.2f}%` | "
                f"`{float(pr['delta_weight_pct']):+.2f}%` | `{float(pr['trade_notional_wan']):+,.1f}` | "
                f"`{float(pr['prev_level']):.4f} -> {float(pr['new_level']):.4f}` | "
                f"`{float(pr['daily_mtm_pnl_wan']):+,.2f}` | `{float(pr['net_daily_pnl_wan']):+,.2f}` | {pr['reason']} |"
            )

    lines.extend([
        "",
        "## 9. 最近 25 笔模拟 OMS 开关仓与调仓流水",
        "",
        "| 单号 | 日期 | 分类 | 子仓 | 品种 | 动作 | 原权重 -> 目标权重 | 交易额 (万 CNY) | 折算数量 | 成交价/YTM | 滑点 (元) | 已实现盈亏 (万) | 触发原因 |",
        "|---:|---|---|---|---|---|---|---:|---|---:|---:|---:|---|",
    ])
    if len(shadow.trades_df):
        tail_t = shadow.trades_df.tail(25).iloc[::-1]
        for _, tr in tail_t.iterrows():
            q_d = str(tr["quantity_desc"]) if ("quantity_desc" in tr.index and pd.notna(tr["quantity_desc"])) else "-"
            lines.append(
                f"| #{int(tr['ticket_id'])} | {tr['date']} | {tr['report_group']} | `{tr['sleeve']}` | `{tr['code']}` | **{tr['action']}** | "
                f"`{float(tr['prev_weight']):+.1%} -> {float(tr['target_weight']):+.1%}` | "
                f"`{float(tr['trade_notional_cny'])/1e4:+,.1f}` | {q_d} | `{float(tr['exec_level']):.4f}` | "
                f"`{float(tr['slippage_cny']):,.0f}` | `{float(tr['realized_pnl_cny'])/1e4:+,.2f}` | {tr['reason']} |"
            )
    else:
        lines.append("| - | - | - | - | - | 无成交记录 | - | - | - | - | - | - | - |")

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _render_independent_signals_section(sig: IndependentSignalSnapshot) -> list[str]:
    """Render Section 2: Daily Independent Layer-1 RSI Signals & Yield Curve Term-Structure Adjustments."""
    lines: list[str] = [
        f"## 2. 当日各标的独立 RSI 策略信号与利率曲线期限结构调整 ({sig.as_of_date} 收盘产出 -> T+1 执行参考)",
        "",
        "> 说明：以下为 6 大底层独立 RSI 引擎按最新收盘价/收益率各自独立产出的**原始策略信号**（及经 Layer-2 元配置缩放后的组合目标权重对照），覆盖全部品种的「做多 / 做空 / 不操作」及中债、美债期限结构调整。",
        "",
        "### 2A. 六大独立 RSI 策略引擎方向与结构调整总览",
        "",
        "| 独立引擎 | 活跃冠军策略 | 当日总体方向 | 引擎净/总信号 | 多/空/观望统计 | 当日变动品种数 | 期限结构 / 跨市场套利核心部署 |",
        "|---|---|---|---:|---|---:|---|",
    ]
    for _, r in sig.engine_summary_df.iterrows():
        lines.append(
            f"| `{r['sleeve']}` {r['sleeve_cn']} | `{r['champion_id']}` | **{r['overall_signal']}** | "
            f"`{float(r['net_signal_pct']):+.1f}%` / `{float(r['gross_signal_pct']):.1f}%` | "
            f"{r['counts_desc']} | `{int(r['changed_today'])}` | {r['structure_and_stance']} |"
        )

    lines.extend([
        "",
        "### 2B. 中债 & 美债收益率曲线期限结构调整面板",
        "",
        "**中债曲线关键期限结构 (`1Y / 2-3Y / 5Y / 7Y / 10Y / 30Y`)**",
        "",
        "| 期限段 | 基准券 | 最新 YTM | 近 5 日变动 | PM 纯多头权重 (变动) | RV 相对价值权重 (变动) | 当日具体期限结构部署 |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for _, r in sig.cn_curve_panel_df.iterrows():
        ytm_s = f"`{float(r['ytm_pct']):.3f}%`" if pd.notna(r["ytm_pct"]) else "N/A"
        lines.append(
            f"| {r['tenor_bucket']} | `{r['ref_code']}` | {ytm_s} | `{float(r['chg_5d_bp']):+.1f}bp` | "
            f"`{float(r['pm_weight_pct']):+.1f}%` (`{float(r['pm_delta_pct']):+.1f}%`) | "
            f"`{float(r['rv_weight_pct']):+.1f}%` (`{float(r['rv_delta_pct']):+.1f}%`) | {r['term_structure_action']} |"
        )

    lines.extend([
        "",
        "**美债曲线关键期限结构 (`2Y / 5Y / 10Y / 30Y` CME 期货)**",
        "",
        "| 期限段 | 品种 | 最新 YTM | 近 5 日变动 | 信号方向 | 独立目标权重 (变动) | 等效久期贡献 | 信号状态 |",
        "|---|---|---:|---:|---|---:|---:|---|",
    ])
    for _, r in sig.us_curve_panel_df.iterrows():
        ytm_s = f"`{float(r['ytm_pct']):.3f}%`" if pd.notna(r["ytm_pct"]) else "N/A"
        lines.append(
            f"| {r['tenor_bucket']} | `{r['code']}` | {ytm_s} | `{float(r['chg_5d_bp']):+.1f}bp` | "
            f"**{r['signal_direction']}** | `{float(r['ust_weight_pct']):+.1f}%` (`{float(r['ust_delta_pct']):+.1f}%`) | "
            f"`{float(r['dv01_contrib_dur']):+.2f}y` | {r['signal_status']} |"
        )

    has_port_cols = "portfolio_target_weight_pct" in sig.all_signals_df.columns and sig.all_signals_df["portfolio_target_weight_pct"].notna().any()
    lines.extend([
        "",
        f"### 2C. 全部标的独立 RSI 策略信号清单（共 `{len(sig.all_signals_df)}` 项，含做多 / 做空 / 不操作）",
        "",
    ])
    if has_port_cols:
        lines.extend([
            "| 分类 | 引擎 | 品种 | 最新价/YTM | 当日方向 | 独立目标权重 (昨 -> 今) | 组合目标 / 当前实持 | 信号变动状态 | 期限结构 / 策略逻辑 |",
            "|---|---|---|---:|---|---|---|---|---|",
        ])
        for _, r in sig.all_signals_df.iterrows():
            d_txt = f"**{r['signal_direction']}**" if r["signal_direction"] != "不操作" else "不操作"
            lvl_s = f"`{float(r['latest_level']):.4f}`" if pd.notna(r["latest_level"]) else "N/A"
            pt = f"{float(r['portfolio_target_weight_pct']):+.2f}%" if pd.notna(r["portfolio_target_weight_pct"]) else "N/A"
            co = f"{float(r['current_oms_weight_pct']):+.2f}%" if pd.notna(r["current_oms_weight_pct"]) else "N/A"
            lines.append(
                f"| {r['report_group']} | `{r['sleeve']}` | `{r['code']}` {r['cn_name']} | {lvl_s} | {d_txt} | "
                f"`{float(r['prev_signal_pct']):+.1f}% -> {float(r['curr_signal_pct']):+.1f}%` | "
                f"`{pt}` / `{co}` | {r['signal_status']} | {r['role_and_curve_note']} |"
            )
    else:
        lines.extend([
            "| 分类 | 引擎 | 品种 | 最新价/YTM | 当日方向 | 独立目标权重 (昨 -> 今) | 信号变动状态 | 期限结构 / 策略逻辑 |",
            "|---|---|---|---:|---|---|---|---|",
        ])
        for _, r in sig.all_signals_df.iterrows():
            d_txt = f"**{r['signal_direction']}**" if r["signal_direction"] != "不操作" else "不操作"
            lvl_s = f"`{float(r['latest_level']):.4f}`" if pd.notna(r["latest_level"]) else "N/A"
            lines.append(
                f"| {r['report_group']} | `{r['sleeve']}` | `{r['code']}` {r['cn_name']} | {lvl_s} | {d_txt} | "
                f"`{float(r['prev_signal_pct']):+.1f}% -> {float(r['curr_signal_pct']):+.1f}%` | "
                f"{r['signal_status']} | {r['role_and_curve_note']} |"
            )
    return lines


def generate_master_daily_brief(
    panel: MasterFICCPanel,
    champ: ArchivedMetaAllocator,
    shadow: ShadowPortfolioRunResult,
    risk_snap: UnifiedRiskSnapshot,
    master_weights: pd.DataFrame,
    risk_cfg: MasterRiskConfig,
    daily_path: Path,
    latest_path: Path,
    sig_snap: IndependentSignalSnapshot | None = None,
    pending_orders_df: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    """Write institutional CIO Daily EOD Brief (Macro -> Independent RSI Signals -> Shadow Portfolio -> T+1 Blotter)."""
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.parent.mkdir(parents=True, exist_ok=True)

    latest_w = master_weights.reindex(panel.dates).ffill().iloc[-1]
    sig = sig_snap or inspect_daily_independent_signals(panel, master_weights_latest=latest_w, shadow_res=shadow, risk=risk_cfg)
    dr_sim = panel.macro["DR007"].loc[shadow.start_date:shadow.end_date]
    kpi = _compute_shadow_kpis(shadow, dr_sim, trading_days=risk_cfg.trading_days_per_year)
    m_last = panel.macro.iloc[-1]
    as_of = shadow.end_date

    def _mget(col: str, fmt: str = "{:.2f}") -> str:
        if col not in m_last.index or pd.isna(m_last[col]):
            return "N/A"
        return fmt.format(float(m_last[col]))

    vix_val = float(m_last.get("VIX", 18.0)) if pd.notna(m_last.get("VIX", np.nan)) else 18.0
    tier_bp = float(m_last.get("CN_FUNDING_TIER_BP", 15.0)) if pd.notna(m_last.get("CN_FUNDING_TIER_BP", np.nan)) else 15.0
    if vix_val >= 25.0 or tier_bp >= 40.0:
        lamp = "红色预警 (防御避险模式: 增配中债/美债/黄金，压降白银/外汇杠杆)"
    elif vix_val >= 20.0 or tier_bp >= 25.0:
        lamp = "黄色警戒 (均衡防守: 严控单品种止损与回撤)"
    else:
        lamp = "绿色平稳 (全天候风险平价正常运行，积极捕捉跨资产 Carry 与趋势)"

    margin_tail = (
        "（未借钱透支，闲置现金享 DR007 利息）"
        if risk_snap.margin_utilization_pct <= 100.0
        else "（超额现券资金占用按银行间 R007 计提回购成本）"
    )

    last_5_dates = set(shadow.nav_history["date"].tail(5).tolist())
    recent_tickets = shadow.trades_df[shadow.trades_df["date"].isin(last_5_dates)] if len(shadow.trades_df) else pd.DataFrame()
    today_tickets = shadow.trades_df[shadow.trades_df["date"] == as_of] if len(shadow.trades_df) else pd.DataFrame()
    today_cat = shadow.daily_category_changes_df[shadow.daily_category_changes_df["date"] == as_of]
    alerts = [p for p in shadow.open_positions if p.stop_alert != "ON_TRACK"]

    lines: list[str] = [
        f"# 大 FICC 统一策略与模拟参照组合日终简报 ({as_of})",
        "",
        f"> **中美宏观风险灯**: {lamp}  ",
        f"> **模拟组合净值 (¥{shadow.initial_capital_cny/1e8:.2f} 亿参照基准)**: **`{shadow.final_nav:.4f}`** (`¥{shadow.final_equity_cny/1e8:.4f} 亿` | 成立以来 **`{_fmt_pct(kpi['cum_return'])}`** | 年化 **`{_fmt_pct(kpi['cagr'])}`** | 夏普 **`{kpi['sharpe']:.2f}`** | 最大回撤 **`{_fmt_pct(kpi['max_dd'])}`**)  ",
        f"> **区间动态盈亏**: 今日 **`{_fmt_pct(kpi['ret_1d'])}`** (`{_fmt_wan(kpi['pnl_1d_cny'])}`) | 近 5 日 `{_fmt_pct(kpi['ret_5d'])}` | MTD `{_fmt_pct(kpi['ret_mtd'])}` | YTD `{_fmt_pct(kpi['ret_ytd'])}` | 当前回撤 `{_fmt_pct(kpi['cur_dd'])}` | 独立复式核对残差 `¥{shadow.accounting_residual_cny:.4f}`  ",
        *_render_data_provenance_banner(panel),
        "",
        "## 1. 中美大 FICC 统一宏观仪表盘",
        "",
        "| 维度 | 核心指标 | 最新读数 | 维度 | 核心指标 | 最新读数 |",
        "|---|---|---:|---|---|---:|",
        f"| 中国利率 | 10Y / 30Y 国债 | `{_mget('CGB_10Y')}%` / `{_mget('CGB_30Y')}%` | 美国国债 | 2Y / 10Y / 30Y 美债 | `{_mget('UST_2Y')}%` / `{_mget('UST_10Y')}%` / `{_mget('UST_30Y')}%` |",
        f"| 中国资金 | DR007 / R007-DR007 分层 | `{_mget('DR007')}%` / `{_mget('CN_FUNDING_TIER_BP', '{:+.1f}')}bp` | 美债曲线与中美差 | 美债 2s10s / 中美 10Y 利差 | `{_mget('US_2S10S_BP', '{:+.0f}')}bp` / `{_mget('CN_US_10Y_SPREAD_BP', '{:+.0f}')}bp` |",
        f"| 全球美元/恐慌 | DXY / VIX / 10Y TIPS | `{_mget('DXY')}` / `{_mget('VIX')}` / `{_mget('US_REAL_10Y')}%` | 人民币汇率 | USDCNY / 离在岸价差 | `{_mget('USDCNY', '{:.4f}')}` / `{_mget('CNH_CNY_BASIS_BPS', '{:+.1f}')}bp` |",
        f"| 黄金内外盘 | 沪金因果溢价 (CNY/g / bps) | `{_mget('AU_PREMIUM_CNY_G', '{:+.2f}')}` / `{_mget('AU_PREMIUM_BPS', '{:+.0f}')}bp` | 白银与比价 | 沪银13%税后溢价 / 金银比 GSR | `{_mget('AG_PREMIUM_BPS', '{:+.0f}')}bp` / `{_mget('GSR', '{:.1f}')}` |",
        "",
        *_render_independent_signals_section(sig),
        "",
        "## 3. 模拟参照组合分类持仓汇总与统一风险敞口",
        "",
        *_render_category_summary_table(shadow.category_summary_df),
        "",
        f"> 口径说明：**净权重** = 多空方向性净敞口（外汇类按精确美元符号 `FX_USD_SIGN` 汇总）；**总权重** = 多空名义绝对值之和。总权重超 100% 源于美债/金银/外汇期货的**低保证金衍生品叠加杠杆**，当前真实本金+保证金占用率为 **`{risk_snap.margin_utilization_pct:.1f}%`**{margin_tail}。",
        "",
        f"- **全组合统一风险指标**: 95% 持仓模拟日 VaR = **`{risk_snap.var95_daily_wan_cny:,.1f}万`** (`{risk_snap.var95_daily_pct:.2%}`) | "
        f"中债 DV01 = **`{risk_snap.bond_dv01_wan_per_bp:+,.2f}万/bp`** (贡献久期 `{risk_snap.bond_portfolio_duration:.2f}y`) | "
        f"**美债 DV01 = `{risk_snap.ust_dv01_wan_per_bp:+,.2f}万/bp`** (贡献久期 `{risk_snap.ust_portfolio_duration:.2f}y`) | "
        f"黄金 Delta = **`{risk_snap.gold_net_delta_wan_per_1pct:+,.1f}万/1%`** | "
        f"白银 Delta = **`{risk_snap.silver_net_delta_wan_per_1pct:+,.1f}万/1%`** | "
        f"外汇美元净 Delta = **`{risk_snap.fx_net_usd_delta_wan_per_1pct:+,.1f}万/1%`** (USDCNY `{risk_snap.fx_net_usdcny_delta_wan_per_1pct:+,.1f}万/1%`) | "
        f"保证金占用 = **`{risk_snap.margin_utilization_pct:.1f}%`**",
        "",
        f"## 4. 当日 ({as_of}) 分类变化、已执行开关仓与 T+1 实盘下单指令单",
        "",
        "### 4A. 当日各大类持仓与盈亏变化（含资金融资净损益，与日净值严格勾稽）",
        "",
        "| 资产分类 | 昨日净权重 -> 今日净权重 | 权重变动 | 净成交额 (万) | 当日 MTM 盈亏 (万) | 当日滑点 (万) | 当日净盈亏 (万) | 调仓笔数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, cr in today_cat.iterrows():
        rg = str(cr["report_group"])
        is_tot = any(k in rg for k in ("合计", "资金融资", "融资净损益"))
        rg_disp = f"**{rg}**" if is_tot else rg
        lines.append(
            f"| {rg_disp} | `{float(cr['prev_net_weight_pct']):+.2f}% -> {float(cr['new_net_weight_pct']):+.2f}%` | "
            f"`{float(cr['delta_net_weight_pct']):+.2f}%` | `{float(cr['net_trade_wan']):+,.1f}` | "
            f"`{float(cr['daily_mtm_pnl_wan']):+,.2f}` | `{_fmt_slip_wan(float(cr['daily_slippage_wan']))}` | "
            f"`{float(cr['net_daily_pnl_wan']):+,.2f}` | {int(cr['trades_count'])} |"
        )

    lines.extend([
        "",
        *_render_pretrade_blotter_section(pending_orders_df, as_of),
        "",
        f"### 4B. 模拟 OMS 已执行开关仓/调仓流水 (当日 `{len(today_tickets)}` 笔 / 近 5 日 `{len(recent_tickets)}` 笔)",
        "",
    ])
    if len(recent_tickets):
        lines.extend([
            "| 单号 | 日期 | 分类 | 品种 | 指令动作 | 权重变化 | 交易额 (万) | 折算数量 | 成交价/YTM | 原因 |",
            "|---:|---|---|---|---|---|---:|---|---:|---|",
        ])
        for _, tr in recent_tickets.tail(18).iloc[::-1].iterrows():
            q_d = str(tr["quantity_desc"]) if ("quantity_desc" in tr.index and pd.notna(tr["quantity_desc"])) else "-"
            lines.append(
                f"| #{int(tr['ticket_id'])} | {tr['date']} | {tr['report_group']} | `{tr['code']}` | **{tr['action']}** | "
                f"`{float(tr['prev_weight']):+.1%} -> {float(tr['target_weight']):+.1%}` | "
                f"`{float(tr['trade_notional_cny'])/1e4:+,.1f}` | {q_d} | `{float(tr['exec_level']):.4f}` | {tr['reason']} |"
            )
    else:
        lines.append("- 近 5 个交易日均处于稳态缓冲带内，无新增调仓指令。")

    lines.extend([
        "",
        "## 5. 持仓止盈止损预警（投资经理参考提醒，不自动强平）与实盘对照指引",
        "",
    ])
    if alerts:
        for p in alerts:
            lines.append(
                f"- **[{p.stop_alert}]** `{p.report_group}` | `{p.sleeve}:{p.code}` ({p.cn_name}, {p.direction}) | "
                f"成本均价 `{p.avg_entry_level:.4f}` -> 现价 `{p.current_level:.4f}` | 浮盈 `{_fmt_wan(p.unrealized_pnl_cny)}` (历史峰值 `{_fmt_wan(p.peak_unrealized_pnl_cny)}`, 持有 {p.holding_days} 日)"
            )
    else:
        lines.append("- 当前所有在途持仓均处于 `ON_TRACK` 正常风控区间，无触发滚动回撤止损或总回报止盈预警。")

    lines.extend([
        "",
        "- **账本、盘前指令与信号明细**:",
        "  - T+1 实盘净额下单指令单: `outputs/portfolio/pending_orders_next_day.csv`",
        "  - 当日全品种独立信号: `outputs/portfolio/daily_independent_signals.csv` | 中美债曲线期限结构: `outputs/portfolio/cn_yield_curve_term_structure.csv` & `us_yield_curve_term_structure.csv`",
        "  - 分类持仓汇总: `outputs/portfolio/categorized_positions_summary.csv` | 分组明细: `outputs/portfolio/positions_snapshot.csv`",
        "  - 每日变化明细: `outputs/portfolio/daily_category_changes.csv` (大类逐日) | `outputs/portfolio/daily_position_changes.csv` (标的逐日)",
        "  - 实盘对标命令: `.venv/bin/python src/cli.py compare-real --real-nav-csv templates/real_portfolio_nav_template.csv`",
        "",
    ])

    text = "\n".join(lines)
    daily_path.write_text(text, encoding="utf-8")
    latest_path.write_text(text, encoding="utf-8")
    return daily_path, latest_path


def generate_real_vs_shadow_report(
    stats: dict[str, Any],
    shadow_nav_csv: Path,
    real_nav_csv: Path,
    out_path: Path,
) -> Path:
    """Write Real-Portfolio vs Shadow-Reference-Portfolio attribution & tracking report."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    alpha_bps = float(stats["active_cum_alpha_bps"])
    verdict = (
        "实盘组合领先模拟参照系，主动择时或执行成本控制产生正超额收益。"
        if alpha_bps >= 0
        else "实盘组合阶段性落后于模拟参照系，建议复核滑点/执行延迟、仓位偏离度或人工干预对纪律性的损耗。"
    )
    dropped = int(stats.get("dropped_real_dates", 0))
    drop_note = f"（已自动剔除 `{dropped}` 条缺失或非正净值记录）" if dropped > 0 else ""
    lines = [
        "# 实盘交易组合 vs 大 FICC 模拟参照组合对标诊断报告",
        "",
        f"> 模拟参照净值文件: `{shadow_nav_csv}`  ",
        f"> 实盘净值输入文件: `{real_nav_csv}`  ",
        f"> 重合比对区间: **`{stats['start_date']}` 至 `{stats['end_date']}`** (共 `{stats['overlap_days']}` 个重合观测日){drop_note}",
        "",
        "| 对标诊断指标 | 实测读数 | 投委会解读 |",
        "|---|---:|---|",
        f"| 模拟参照组合区间收益 | **`{stats['shadow_cum_return_pct']:+.3f}%`** | 严格按策略信号机械执行的基准参照系 |",
        f"| 实盘交易组合区间收益 | **`{stats['real_cum_return_pct']:+.3f}%`** | 实际成交净值表现 |",
        f"| 区间累计主动超额 (Active Alpha) | **`{stats['active_cum_alpha_bps']:+.1f} bps`** | 实盘相对模拟参照系的累计收益差 |",
        f"| 年化主动超额收益率 | **`{stats['annualized_active_alpha_pct']:+.3f}%`** | 按不规则观测间隔精确时间折算的主动增厚/拖累 |",
        f"| 年化跟踪误差 (Tracking Error) | **`{stats['annualized_tracking_error_pct']:.3f}%`** | 实盘相对模型信号的偏离波动度 |",
        f"| 信息比率 (Information Ratio) | **`{stats['information_ratio']:.3f}`** | 单位主动偏离风险换取的超额收益效率 |",
        f"| 最大相对回撤 (Real / Shadow) | **`{stats['max_relative_drawdown_pct']:+.3f}%`** | 实盘跑输模拟参照系的最大阶段性落差 |",
        "",
        "## 诊断结论",
        "",
        f"- {verdict}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
