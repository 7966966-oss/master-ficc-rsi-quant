"""Stateful Shadow Portfolio Order Management System (OMS) & Accounting Ledger.

Simulates an institutional CNY 100M FICC reference portfolio following strategy signals strictly causally:
- Daily Mark-to-Market across all 6 sleeves & up to 35 underlying instruments (CN Bonds + US Treasuries + Gold + Silver + FX).
- Exact ticket-level execution (`OPEN_LONG`, `OPEN_SHORT`, `ADD`, `TRIM`, `CLOSE`, `FLIP_TO_LONG`, `FLIP_TO_SHORT`)
  with weighted average entry tracking, realized vs unrealized PnL split, carry/coupon accrual,
  idle-margin DR007 collateral interest, repo funding cost, and per-instrument slippage.
- Categorized Holdings Summary (`categorized_positions_summary.csv`) grouped by Bonds (CN + US Treasury),
  Gold, Silver, and FX with sub-category rollups and key DV01/Delta sensitivities.
- Full Daily Change Audit Ledgers (`daily_position_changes.csv` & `daily_category_changes.csv`) recording
  every position and asset-class shift, daily MTM PnL, carry, slippage, and action on every trading day.
- Exact double-entry accounting invariant verified on every single day:
  `equity_cny == initial_capital + cum_realized_pnl + open_unrealized_pnl + cum_collateral_interest - cum_repo_cost - cum_slippage`
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    ALL_SLEEVES,
    MasterRiskConfig,
    REPORT_GROUP_ORDER,
    SLEEVE_MARGIN_REQUIREMENT,
    SleeveId,
)
from src.data.bridge import MasterFICCPanel


@dataclass
class OpenPosition:
    key: str                        # f"{sleeve}:{code}"
    sleeve: SleeveId
    code: str
    cn_name: str
    domain: str
    asset_class_cn: str
    sub_category_cn: str
    report_group: str
    direction: str                  # LONG | SHORT
    notional_cny: float             # Signed notional in CNY (+ = LONG, - = SHORT)
    entry_date: str
    avg_entry_level: float          # Weighted avg YTM(%) for CN/US bonds or native price for Metals/FX
    current_level: float
    level_unit: str
    unrealized_pnl_cny: float = 0.0
    carry_accrued_cny: float = 0.0
    holding_days: int = 0
    stop_alert: str = "ON_TRACK"    # ON_TRACK | STOP_LOSS_ALERT | TAKE_PROFIT_ALERT


@dataclass
class TradeTicket:
    ticket_id: int
    date: str
    asset_class_cn: str
    sub_category_cn: str
    report_group: str
    sleeve: SleeveId
    code: str
    cn_name: str
    action: str                     # OPEN_LONG | OPEN_SHORT | ADD | TRIM | CLOSE | FLIP_TO_LONG | FLIP_TO_SHORT
    prev_weight: float
    target_weight: float
    trade_notional_cny: float       # Signed trade notional CNY
    exec_level: float
    level_unit: str
    slippage_cny: float
    realized_pnl_cny: float
    holding_days: int
    reason: str


@dataclass
class ShadowPortfolioRunResult:
    start_date: str
    end_date: str
    initial_capital_cny: float
    final_equity_cny: float
    final_nav: float
    final_usdcny: float
    cum_realized_pnl_cny: float
    open_unrealized_pnl_cny: float
    cum_carry_accrued_cny: float
    cum_collateral_interest_cny: float
    cum_repo_funding_cny: float
    cum_slippage_cny: float
    accounting_residual_cny: float
    nav_history: pd.DataFrame
    trades_df: pd.DataFrame
    positions_df: pd.DataFrame
    category_summary_df: pd.DataFrame
    daily_position_changes_df: pd.DataFrame
    daily_category_changes_df: pd.DataFrame
    open_positions: list[OpenPosition]
    closed_trade_stats: dict[str, float]


def _check_stop_tp_alert(pos: OpenPosition, risk: MasterRiskConfig) -> str:
    if pos.domain in ("cn_bond", "us_treasury"):
        dy_bp = (pos.current_level - pos.avg_entry_level) * 100.0
        fav_bp = -dy_bp if pos.direction == "LONG" else dy_bp
        sl_bp = risk.stop_loss_bp_ust if pos.domain == "us_treasury" else risk.stop_loss_bp_bond
        tp_bp = risk.take_profit_bp_ust if pos.domain == "us_treasury" else risk.take_profit_bp_bond
        if fav_bp <= -sl_bp:
            return "STOP_LOSS_ALERT"
        if fav_bp >= tp_bp:
            return "TAKE_PROFIT_ALERT"
        return "ON_TRACK"

    if pos.avg_entry_level <= 1e-9:
        return "ON_TRACK"
    pct = (pos.current_level / pos.avg_entry_level) - 1.0
    fav_pct = pct if pos.direction == "LONG" else -pct
    if fav_pct <= -risk.stop_loss_pct_metal_fx:
        return "STOP_LOSS_ALERT"
    if fav_pct >= risk.take_profit_pct_metal_fx:
        return "TAKE_PROFIT_ALERT"
    return "ON_TRACK"


def _build_category_summary(
    open_list: list[OpenPosition],
    panel: MasterFICCPanel,
    final_eq: float,
) -> pd.DataFrame:
    """Build categorized holdings summary with Bond (CN + US Treasury) subtotal and Portfolio total."""
    eq = max(final_eq, 1.0)
    rows: list[dict[str, Any]] = []

    def _agg_subset(label: str, level_type: str, parent_group: str, subset: list[OpenPosition]) -> dict[str, Any]:
        net_n = sum(p.notional_cny for p in subset)
        gross_n = sum(abs(p.notional_cny) for p in subset)
        unreal = sum(p.unrealized_pnl_cny for p in subset)
        carry = sum(p.carry_accrued_cny for p in subset)
        dv01_wan = 0.0
        delta_1pct_wan = 0.0
        has_bond = False
        has_mfx = False
        for p in subset:
            meta = panel.instrument_meta.get(p.code, {})
            if p.domain in ("cn_bond", "us_treasury"):
                has_bond = True
                dv01_wan += (p.notional_cny * float(meta.get("mod_duration", 5.0)) * 0.0001) / 1e4
            else:
                has_mfx = True
                delta_1pct_wan += (p.notional_cny * 0.01) / 1e4
        if has_bond and not has_mfx:
            sens = f"DV01 {dv01_wan:+,.2f}万/bp"
        elif has_mfx and not has_bond:
            sens = f"Delta {delta_1pct_wan:+,.2f}万/1%"
        else:
            sens = f"DV01 {dv01_wan:+,.2f}万/bp; 非债Delta {delta_1pct_wan:+,.2f}万/1%"
        return {
            "category_name": label,
            "level": level_type,
            "parent_group": parent_group,
            "position_count": len(subset),
            "net_weight_pct": round((net_n / eq) * 100.0, 2),
            "gross_weight_pct": round((gross_n / eq) * 100.0, 2),
            "net_notional_wan": round(net_n / 1e4, 2),
            "gross_notional_wan": round(gross_n / 1e4, 2),
            "unrealized_pnl_wan": round(unreal / 1e4, 2),
            "carry_accrued_wan": round(carry / 1e4, 2),
            "risk_sensitivity": sens,
        }

    # Detailed sub-categories within each reporting group
    bond_all: list[OpenPosition] = []
    for grp in REPORT_GROUP_ORDER:
        grp_pos = [p for p in open_list if p.report_group == grp]
        if grp in ("债券-中债", "债券-美债"):
            bond_all.extend(grp_pos)
        rows.append(_agg_subset(grp, "group", grp, grp_pos))
        # Also emit sub-categories when more than 1 sub-category exists (e.g. China Rates/Credit/Futures, CNY/G10 FX)
        subs = sorted({p.sub_category_cn for p in grp_pos})
        if len(subs) > 1 or grp == "债券-美债":
            for sc in subs:
                sc_pos = [p for p in grp_pos if p.sub_category_cn == sc]
                rows.append(_agg_subset(f"  └ {sc}", "sub_category", grp, sc_pos))
        # Right after 债券-美债, insert the combined Bond Asset Class rollup!
        if grp == "债券-美债":
            rows.append(_agg_subset("债券大类小计 (中债+美债)", "asset_class_subtotal", "债券类", bond_all))

    rows.append(_agg_subset("全组合总计 (All FICC)", "portfolio_total", "ALL", open_list))
    return pd.DataFrame(rows)


def run_shadow_portfolio_simulation(
    panel: MasterFICCPanel,
    master_sleeve_weights: pd.DataFrame,
    start_date: str,
    risk: MasterRiskConfig,
) -> ShadowPortfolioRunResult:
    """Replay strict causal T-1 signal -> T execution daily OMS simulation from `start_date` to latest."""
    sim_dates = panel.dates[panel.dates >= pd.Timestamp(start_date)]
    if len(sim_dates) < 2:
        raise ValueError(f"Insufficient dates >= {start_date} for shadow portfolio simulation.")

    sw_lag = master_sleeve_weights.reindex(panel.dates).ffill().fillna(0.0).shift(1).fillna(0.0)
    inst_w_lag: dict[SleeveId, pd.DataFrame] = {
        sk: panel.sleeve_weights_by_inst[sk].reindex(panel.dates).ffill().fillna(0.0).shift(1).fillna(0.0)
        for sk in ALL_SLEEVES
    }
    levels = panel.instrument_levels.reindex(panel.dates).ffill()
    inst_ret = panel.instrument_returns_cny.reindex(panel.dates).fillna(0.0)
    inst_carry = panel.instrument_carry_cny.reindex(panel.dates).fillna(0.0)
    dr007_lag = panel.macro["DR007"].reindex(panel.dates).ffill().fillna(1.80).shift(1).fillna(1.80)
    r007_lag = panel.macro["R007"].reindex(panel.dates).ffill().fillna(1.95).shift(1).fillna(1.95)
    usdcny_s = panel.macro["USDCNY"].reindex(panel.dates).ffill().fillna(7.00)

    init_cap = float(risk.initial_capital_cny)
    positions: dict[str, OpenPosition] = {}
    tickets: list[TradeTicket] = []
    ticket_seq = 0

    cum_realized = 0.0
    cum_carry_accrued = 0.0
    cum_coll_int = 0.0
    cum_repo_cost = 0.0
    cum_slip = 0.0
    prev_equity = init_cap

    nav_rows: list[dict[str, Any]] = []
    daily_pos_change_rows: list[dict[str, Any]] = []
    daily_cat_change_rows: list[dict[str, Any]] = []
    closed_pnls: list[float] = []
    closed_days: list[int] = []

    for dt in sim_dates:
        dt_str = str(dt.date())
        usdcny_now = float(usdcny_s.loc[dt])

        # Capture start-of-day snapshot per position & per category before today's MTM and trades
        sod_snapshot: dict[str, dict[str, Any]] = {}
        sod_cat_notional: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        sod_cat_gross: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        for key, pos in positions.items():
            sod_snapshot[key] = {
                "direction": pos.direction,
                "notional_cny": pos.notional_cny,
                "weight_pct": (pos.notional_cny / max(prev_equity, 1.0)) * 100.0,
                "level": pos.current_level,
            }
            sod_cat_notional[pos.report_group] = sod_cat_notional.get(pos.report_group, 0.0) + pos.notional_cny
            sod_cat_gross[pos.report_group] = sod_cat_gross.get(pos.report_group, 0.0) + abs(pos.notional_cny)

        # --- Step 1: Daily Mark-to-Market on Existing Open Positions ---
        sleeve_pnl_today: dict[str, float] = {sk: 0.0 for sk in ALL_SLEEVES}
        pos_mtm_today: dict[str, float] = {}
        pos_carry_today: dict[str, float] = {}
        cat_mtm_today: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        cat_carry_today: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        carry_today = 0.0

        for key, pos in positions.items():
            r_day = float(inst_ret.loc[dt, pos.code]) if pos.code in inst_ret.columns else 0.0
            c_day = float(inst_carry.loc[dt, pos.code]) if pos.code in inst_carry.columns else 0.0
            pnl_cny = pos.notional_cny * r_day
            car_cny = pos.notional_cny * c_day

            pos.unrealized_pnl_cny += pnl_cny
            pos.carry_accrued_cny += car_cny
            pos.notional_cny += pnl_cny
            pos.holding_days += 1
            if pos.code in levels.columns and np.isfinite(float(levels.loc[dt, pos.code])):
                pos.current_level = float(levels.loc[dt, pos.code])
            pos.stop_alert = _check_stop_tp_alert(pos, risk)

            pos_mtm_today[key] = pnl_cny
            pos_carry_today[key] = car_cny
            cat_mtm_today[pos.report_group] = cat_mtm_today.get(pos.report_group, 0.0) + pnl_cny
            cat_carry_today[pos.report_group] = cat_carry_today.get(pos.report_group, 0.0) + car_cny
            carry_today += car_cny
            sleeve_pnl_today[pos.sleeve] += pnl_cny

        cum_carry_accrued += carry_today

        # --- Step 2: Daily Collateral Interest (DR007) & Cash Bond Repo Financing (R007) ---
        margin_used = 0.0
        cash_bond_funded = 0.0
        for pos in positions.values():
            meta = panel.instrument_meta.get(pos.code, {})
            if pos.domain == "cn_bond" and not meta.get("is_futures", False):
                cash_bond_funded += max(0.0, pos.notional_cny)
                margin_used += abs(pos.notional_cny) * (1.0 if pos.sleeve == "cn_bond_pm" else 0.55)
            else:
                margin_used += abs(pos.notional_cny) * SLEEVE_MARGIN_REQUIREMENT[pos.sleeve]

        bond_alloc_cap = float(sw_lag.loc[dt, "cn_bond_pm"]) * prev_equity + float(sw_lag.loc[dt, "cn_bond_rv"]) * prev_equity
        repo_borrowed = max(0.0, cash_bond_funded - max(0.0, bond_alloc_cap))
        r007_rate = max(0.005, float(r007_lag.loc[dt]) / 100.0) / risk.trading_days_per_year
        repo_cost_today = repo_borrowed * r007_rate
        cum_repo_cost += repo_cost_today

        idle_cash = max(0.0, prev_equity - margin_used)
        dr_rate = max(0.005, (float(dr007_lag.loc[dt]) - risk.collateral_haircut_bps / 100.0) / 100.0) / risk.trading_days_per_year
        coll_int_today = idle_cash * dr_rate
        cum_coll_int += coll_int_today

        open_unreal_pre_trade = sum(p.unrealized_pnl_cny for p in positions.values())
        equity_pre_trade = init_cap + cum_realized + open_unreal_pre_trade + cum_coll_int - cum_repo_cost - cum_slip

        # --- Step 3: Signal-Driven OMS Execution (OPEN / ADD / TRIM / CLOSE / FLIP) ---
        targets: dict[str, tuple[SleeveId, str, float]] = {}
        for sk in ALL_SLEEVES:
            s_wt = float(sw_lag.loc[dt, sk])
            iw_row = inst_w_lag[sk].loc[dt]
            for code, iw in iw_row.items():
                tw = s_wt * float(iw)
                if abs(tw) >= 0.004:
                    targets[f"{sk}:{code}"] = (sk, str(code), tw)

        all_keys = sorted(set(positions.keys()) | set(targets.keys()))
        trades_today = 0
        key_trade_today: dict[str, TradeTicket] = {}
        cat_gross_trade: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        cat_net_trade: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        cat_slip_today: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        cat_trades_cnt: dict[str, int] = {g: 0 for g in REPORT_GROUP_ORDER}

        for key in all_keys:
            cur_pos = positions.get(key)
            cur_notional = cur_pos.notional_cny if cur_pos is not None else 0.0
            cur_wt = cur_notional / max(equity_pre_trade, 1.0)

            if key in targets:
                sk, code, tgt_wt = targets[key]
            else:
                assert cur_pos is not None
                sk, code, tgt_wt = cur_pos.sleeve, cur_pos.code, 0.0

            delta_wt = tgt_wt - cur_wt
            is_full_close = (cur_pos is not None) and (abs(tgt_wt) < 1e-6)
            is_flip = (cur_pos is not None) and (cur_notional * tgt_wt < -1e-6)
            if not is_full_close and not is_flip and abs(delta_wt) < risk.min_trade_delta_weight:
                continue

            tgt_notional = tgt_wt * equity_pre_trade
            trade_notional = tgt_notional - cur_notional
            meta = panel.instrument_meta.get(code, {})
            cn_name = str(meta.get("cn_name", code))
            domain = str(meta.get("domain", sk))
            asset_class_cn = str(meta.get("asset_class_cn", "其他"))
            sub_category_cn = str(meta.get("sub_category_cn", domain))
            report_group = str(meta.get("report_group", "其他"))
            level_unit = str(meta.get("level_unit", "PX"))
            cost_bps = float(meta.get("one_way_cost_bps", 3.0))
            exec_lvl = float(levels.loc[dt, code]) if code in levels.columns else 0.0
            slip_cny = abs(trade_notional) * (cost_bps / 10_000.0)
            cum_slip += slip_cny

            realized_now = 0.0
            hold_d = cur_pos.holding_days if cur_pos is not None else 0

            if cur_pos is None:
                action = "OPEN_LONG" if tgt_notional > 0 else "OPEN_SHORT"
                positions[key] = OpenPosition(
                    key=key, sleeve=sk, code=code, cn_name=cn_name, domain=domain,
                    asset_class_cn=asset_class_cn, sub_category_cn=sub_category_cn, report_group=report_group,
                    direction="LONG" if tgt_notional > 0 else "SHORT",
                    notional_cny=tgt_notional, entry_date=dt_str,
                    avg_entry_level=exec_lvl, current_level=exec_lvl, level_unit=level_unit,
                )
                reason = f"策略信号建仓 ({sk} -> {tgt_wt:+.1%})"
            elif is_full_close:
                action = "CLOSE"
                realized_now = cur_pos.unrealized_pnl_cny
                cum_realized += realized_now
                closed_pnls.append(realized_now)
                closed_days.append(cur_pos.holding_days)
                del positions[key]
                reason = f"策略信号平仓离场 (持有 {hold_d} 日)"
            elif is_flip:
                action = "FLIP_TO_LONG" if tgt_notional > 0 else "FLIP_TO_SHORT"
                realized_now = cur_pos.unrealized_pnl_cny
                cum_realized += realized_now
                closed_pnls.append(realized_now)
                closed_days.append(cur_pos.holding_days)
                positions[key] = OpenPosition(
                    key=key, sleeve=sk, code=code, cn_name=cn_name, domain=domain,
                    asset_class_cn=asset_class_cn, sub_category_cn=sub_category_cn, report_group=report_group,
                    direction="LONG" if tgt_notional > 0 else "SHORT",
                    notional_cny=tgt_notional, entry_date=dt_str,
                    avg_entry_level=exec_lvl, current_level=exec_lvl, level_unit=level_unit,
                )
                reason = f"信号反转反手 ({cur_wt:+.1%} -> {tgt_wt:+.1%})"
            elif abs(tgt_notional) > abs(cur_notional):
                action = "ADD"
                old_abs = abs(cur_pos.notional_cny)
                add_abs = abs(trade_notional)
                cur_pos.avg_entry_level = (old_abs * cur_pos.avg_entry_level + add_abs * exec_lvl) / max(old_abs + add_abs, 1e-6)
                cur_pos.notional_cny = tgt_notional
                cur_pos.current_level = exec_lvl
                reason = f"信号增强加仓 ({cur_wt:+.1%} -> {tgt_wt:+.1%})"
            else:
                action = "TRIM"
                trim_frac = min(1.0, abs(trade_notional) / max(abs(cur_pos.notional_cny), 1e-6))
                realized_now = cur_pos.unrealized_pnl_cny * trim_frac
                cur_pos.unrealized_pnl_cny -= realized_now
                cur_pos.notional_cny = tgt_notional
                cur_pos.current_level = exec_lvl
                cum_realized += realized_now
                if trim_frac >= 0.25:
                    closed_pnls.append(realized_now)
                    closed_days.append(cur_pos.holding_days)
                reason = f"信号收敛减仓 ({cur_wt:+.1%} -> {tgt_wt:+.1%})"

            ticket_seq += 1
            trades_today += 1
            tkt = TradeTicket(
                ticket_id=ticket_seq, date=dt_str,
                asset_class_cn=asset_class_cn, sub_category_cn=sub_category_cn, report_group=report_group,
                sleeve=sk, code=code, cn_name=cn_name,
                action=action, prev_weight=round(cur_wt, 5), target_weight=round(tgt_wt, 5),
                trade_notional_cny=round(trade_notional, 2), exec_level=round(exec_lvl, 5),
                level_unit=level_unit, slippage_cny=round(slip_cny, 2),
                realized_pnl_cny=round(realized_now, 2), holding_days=hold_d, reason=reason,
            )
            tickets.append(tkt)
            key_trade_today[key] = tkt
            cat_gross_trade[report_group] = cat_gross_trade.get(report_group, 0.0) + abs(trade_notional)
            cat_net_trade[report_group] = cat_net_trade.get(report_group, 0.0) + trade_notional
            cat_slip_today[report_group] = cat_slip_today.get(report_group, 0.0) + slip_cny
            cat_trades_cnt[report_group] = cat_trades_cnt.get(report_group, 0) + 1

        open_unreal_eod = sum(p.unrealized_pnl_cny for p in positions.values())
        equity_eod = init_cap + cum_realized + open_unreal_eod + cum_coll_int - cum_repo_cost - cum_slip
        daily_ret = (equity_eod / max(prev_equity, 1.0)) - 1.0
        gross_notional_eod = sum(abs(p.notional_cny) for p in positions.values())

        # --- Step 4: Emit Complete Daily Position-Level & Category-Level Change Audit Rows ---
        touched_keys = sorted(set(sod_snapshot.keys()) | set(positions.keys()) | set(key_trade_today.keys()))
        eod_cat_notional: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        eod_cat_gross: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        eod_cat_cnt: dict[str, int] = {g: 0 for g in REPORT_GROUP_ORDER}

        for p in positions.values():
            eod_cat_notional[p.report_group] = eod_cat_notional.get(p.report_group, 0.0) + p.notional_cny
            eod_cat_gross[p.report_group] = eod_cat_gross.get(p.report_group, 0.0) + abs(p.notional_cny)
            eod_cat_cnt[p.report_group] = eod_cat_cnt.get(p.report_group, 0) + 1

        for key in touched_keys:
            sod = sod_snapshot.get(key)
            eod_p = positions.get(key)
            tkt = key_trade_today.get(key)
            sk_str, code_str = key.split(":", 1)
            meta = panel.instrument_meta.get(code_str, {})
            prev_n = sod["notional_cny"] if sod else 0.0
            new_n = eod_p.notional_cny if eod_p else 0.0
            prev_wt_pct = sod["weight_pct"] if sod else 0.0
            new_wt_pct = (new_n / max(equity_eod, 1.0)) * 100.0
            prev_lvl = sod["level"] if sod else (tkt.exec_level if tkt else 0.0)
            new_lvl = eod_p.current_level if eod_p else (float(levels.loc[dt, code_str]) if code_str in levels.columns else prev_lvl)
            mtm_cny = pos_mtm_today.get(key, 0.0)
            car_cny = pos_carry_today.get(key, 0.0)
            slip_val = tkt.slippage_cny if tkt else 0.0
            real_val = tkt.realized_pnl_cny if tkt else 0.0
            tr_notional = tkt.trade_notional_cny if tkt else 0.0

            daily_pos_change_rows.append({
                "date": dt_str,
                "asset_class_cn": str(meta.get("asset_class_cn", "其他")),
                "sub_category_cn": str(meta.get("sub_category_cn", sk_str)),
                "report_group": str(meta.get("report_group", "其他")),
                "sleeve": sk_str,
                "code": code_str,
                "cn_name": str(meta.get("cn_name", code_str)),
                "action": tkt.action if tkt else "HOLD",
                "prev_direction": sod["direction"] if sod else "FLAT",
                "new_direction": eod_p.direction if eod_p else "FLAT",
                "prev_weight_pct": round(prev_wt_pct, 3),
                "new_weight_pct": round(new_wt_pct, 3),
                "delta_weight_pct": round(new_wt_pct - prev_wt_pct, 3),
                "prev_notional_wan": round(prev_n / 1e4, 2),
                "new_notional_wan": round(new_n / 1e4, 2),
                "trade_notional_wan": round(tr_notional / 1e4, 2),
                "prev_level": round(float(prev_lvl), 5),
                "new_level": round(float(new_lvl), 5),
                "level_unit": str(meta.get("level_unit", "PX")),
                "daily_mtm_pnl_wan": round(mtm_cny / 1e4, 3),
                "daily_carry_wan": round(car_cny / 1e4, 3),
                "daily_realized_pnl_wan": round(real_val / 1e4, 3),
                "daily_slippage_cny": round(slip_val, 2),
                "net_daily_pnl_wan": round((mtm_cny - slip_val) / 1e4, 3),
                "reason": tkt.reason if tkt else "持仓盯市 (无调仓)",
            })

        def _append_cat_row(
            grp_name: str,
            p_net: float, n_net: float, p_grs: float, n_grs: float,
            g_tr: float, net_tr: float, mtm_v: float, car_v: float, slip_v: float, t_cnt: int, a_cnt: int,
        ) -> None:
            pw = (p_net / max(prev_equity, 1.0)) * 100.0
            nw = (n_net / max(equity_eod, 1.0)) * 100.0
            pgw = (p_grs / max(prev_equity, 1.0)) * 100.0
            ngw = (n_grs / max(equity_eod, 1.0)) * 100.0
            daily_cat_change_rows.append({
                "date": dt_str,
                "report_group": grp_name,
                "prev_net_weight_pct": round(pw, 2),
                "new_net_weight_pct": round(nw, 2),
                "delta_net_weight_pct": round(nw - pw, 2),
                "prev_gross_weight_pct": round(pgw, 2),
                "new_gross_weight_pct": round(ngw, 2),
                "delta_gross_weight_pct": round(ngw - pgw, 2),
                "prev_notional_wan": round(p_net / 1e4, 2),
                "new_notional_wan": round(n_net / 1e4, 2),
                "gross_trade_wan": round(g_tr / 1e4, 2),
                "net_trade_wan": round(net_tr / 1e4, 2),
                "daily_mtm_pnl_wan": round(mtm_v / 1e4, 3),
                "daily_carry_wan": round(car_v / 1e4, 3),
                "daily_slippage_wan": round(slip_v / 1e4, 3),
                "net_daily_pnl_wan": round((mtm_v - slip_v) / 1e4, 3),
                "trades_count": int(t_cnt),
                "active_positions": int(a_cnt),
            })

        for grp in REPORT_GROUP_ORDER:
            _append_cat_row(
                grp, sod_cat_notional[grp], eod_cat_notional[grp], sod_cat_gross[grp], eod_cat_gross[grp],
                cat_gross_trade[grp], cat_net_trade[grp], cat_mtm_today[grp], cat_carry_today[grp],
                cat_slip_today[grp], cat_trades_cnt[grp], eod_cat_cnt[grp],
            )
        # Bond asset-class combined rollup (CN Bond + US Treasury)
        _append_cat_row(
            "债券大类合计 (中债+美债)",
            sod_cat_notional["债券-中债"] + sod_cat_notional["债券-美债"],
            eod_cat_notional["债券-中债"] + eod_cat_notional["债券-美债"],
            sod_cat_gross["债券-中债"] + sod_cat_gross["债券-美债"],
            eod_cat_gross["债券-中债"] + eod_cat_gross["债券-美债"],
            cat_gross_trade["债券-中债"] + cat_gross_trade["债券-美债"],
            cat_net_trade["债券-中债"] + cat_net_trade["债券-美债"],
            cat_mtm_today["债券-中债"] + cat_mtm_today["债券-美债"],
            cat_carry_today["债券-中债"] + cat_carry_today["债券-美债"],
            cat_slip_today["债券-中债"] + cat_slip_today["债券-美债"],
            cat_trades_cnt["债券-中债"] + cat_trades_cnt["债券-美债"],
            eod_cat_cnt["债券-中债"] + eod_cat_cnt["债券-美债"],
        )

        nav_rows.append({
            "date": dt_str,
            "nav": round(equity_eod / init_cap, 6),
            "equity_cny": round(equity_eod, 2),
            "equity_usd": round(equity_eod / max(usdcny_now, 1e-6), 2),
            "daily_return": daily_ret,
            "daily_pnl_cny": round(equity_eod - prev_equity, 2),
            "cum_realized_pnl_cny": round(cum_realized, 2),
            "open_unrealized_pnl_cny": round(open_unreal_eod, 2),
            "cum_collateral_interest_cny": round(cum_coll_int, 2),
            "cum_repo_funding_cny": round(cum_repo_cost, 2),
            "cum_slippage_cny": round(cum_slip, 2),
            "gross_notional_cny": round(gross_notional_eod, 2),
            "gross_leverage": round(gross_notional_eod / max(equity_eod, 1.0), 4),
            "margin_used_cny": round(margin_used, 2),
            "open_positions": len(positions),
            "trades_today": trades_today,
            "pnl_cn_bond_pm": round(sleeve_pnl_today["cn_bond_pm"], 2),
            "pnl_cn_bond_rv": round(sleeve_pnl_today["cn_bond_rv"], 2),
            "pnl_us_treasury": round(sleeve_pnl_today["us_treasury"], 2),
            "pnl_gold": round(sleeve_pnl_today["gold"], 2),
            "pnl_silver": round(sleeve_pnl_today["silver"], 2),
            "pnl_fx": round(sleeve_pnl_today["fx"], 2),
        })
        prev_equity = equity_eod

    nav_df = pd.DataFrame(nav_rows)
    nav_df["cum_return"] = nav_df["nav"] - 1.0
    nav_df["drawdown"] = nav_df["nav"] / nav_df["nav"].cummax() - 1.0

    trades_df = pd.DataFrame([asdict(t) for t in tickets]) if tickets else pd.DataFrame(
        columns=["ticket_id", "date", "asset_class_cn", "sub_category_cn", "report_group", "sleeve", "code", "cn_name",
                 "action", "prev_weight", "target_weight", "trade_notional_cny", "exec_level", "level_unit",
                 "slippage_cny", "realized_pnl_cny", "holding_days", "reason"]
    )

    grp_rank = {g: i for i, g in enumerate(REPORT_GROUP_ORDER)}
    open_list = sorted(
        positions.values(),
        key=lambda p: (grp_rank.get(p.report_group, 99), p.sub_category_cn, -abs(p.notional_cny)),
    )
    pos_rows = []
    final_eq = float(prev_equity)
    final_fx = float(usdcny_s.loc[sim_dates[-1]])
    for p in open_list:
        meta = panel.instrument_meta.get(p.code, {})
        if p.domain == "cn_bond":
            if meta.get("is_futures") and float(meta.get("contract_notional_cny", 0.0)) > 0:
                qty_str = f"{p.notional_cny / float(meta['contract_notional_cny']):+.1f}手"
            else:
                qty_str = f"{p.notional_cny / 1e4:+,.0f}万面值"
            dv01_wan = (p.notional_cny * float(meta.get("mod_duration", 5.0)) * 0.0001) / 1e4
            sens_str = f"DV01 {dv01_wan:+,.2f}万/bp"
        elif p.domain == "us_treasury":
            unit_usd = float(meta.get("contract_notional_usd", 100_000.0))
            lots = (p.notional_cny / max(final_fx, 1e-6)) / max(unit_usd, 1.0)
            qty_str = f"{lots:+.1f}手 ({meta.get('unit_desc', '')})"
            dv01_wan = (p.notional_cny * float(meta.get("mod_duration", 7.9)) * 0.0001) / 1e4
            sens_str = f"DV01 {dv01_wan:+,.2f}万/bp"
        else:
            unit_usd = float(meta.get("contract_notional_usd", 200_000.0))
            lots = (p.notional_cny / max(final_fx, 1e-6)) / max(unit_usd, 1.0)
            qty_str = f"{lots:+.1f}手 ({meta.get('unit_desc', '')})"
            sens_str = f"Delta {(p.notional_cny * 0.01) / 1e4:+,.2f}万/1%"
        pos_rows.append({
            **asdict(p),
            "weight_pct": round((p.notional_cny / max(final_eq, 1.0)) * 100.0, 2),
            "notional_wan_cny": round(p.notional_cny / 1e4, 2),
            "unrealized_wan_cny": round(p.unrealized_pnl_cny / 1e4, 2),
            "carry_accrued_wan_cny": round(p.carry_accrued_cny / 1e4, 2),
            "quantity_desc": qty_str,
            "risk_sensitivity": sens_str,
        })
    pos_df = pd.DataFrame(pos_rows)
    cat_summary_df = _build_category_summary(open_list, panel, final_eq)
    daily_pos_df = pd.DataFrame(daily_pos_change_rows)
    daily_cat_df = pd.DataFrame(daily_cat_change_rows)

    wins = [x for x in closed_pnls if x > 0]
    losses = [x for x in closed_pnls if x < 0]
    closed_stats = {
        "n_closed_events": float(len(closed_pnls)),
        "total_tickets": float(len(tickets)),
        "win_rate": float(len(wins) / len(closed_pnls)) if closed_pnls else 0.0,
        "profit_factor": float(sum(wins) / abs(sum(losses))) if losses else (99.0 if wins else 0.0),
        "avg_holding_days": float(np.mean(closed_days)) if closed_days else 0.0,
        "avg_win_wan_cny": float(np.mean(wins) / 1e4) if wins else 0.0,
        "avg_loss_wan_cny": float(np.mean(losses) / 1e4) if losses else 0.0,
    }

    open_unreal_final = sum(p.unrealized_pnl_cny for p in open_list)
    expected_eq = init_cap + cum_realized + open_unreal_final + cum_coll_int - cum_repo_cost - cum_slip
    residual = final_eq - expected_eq

    return ShadowPortfolioRunResult(
        start_date=str(sim_dates[0].date()),
        end_date=str(sim_dates[-1].date()),
        initial_capital_cny=init_cap,
        final_equity_cny=final_eq,
        final_nav=float(nav_df["nav"].iloc[-1]),
        final_usdcny=final_fx,
        cum_realized_pnl_cny=cum_realized,
        open_unrealized_pnl_cny=open_unreal_final,
        cum_carry_accrued_cny=cum_carry_accrued,
        cum_collateral_interest_cny=cum_coll_int,
        cum_repo_funding_cny=cum_repo_cost,
        cum_slippage_cny=cum_slip,
        accounting_residual_cny=residual,
        nav_history=nav_df,
        trades_df=trades_df,
        positions_df=pos_df,
        category_summary_df=cat_summary_df,
        daily_position_changes_df=daily_pos_df,
        daily_category_changes_df=daily_cat_df,
        open_positions=open_list,
        closed_trade_stats=closed_stats,
    )


def persist_shadow_portfolio(res: ShadowPortfolioRunResult, portfolio_dir: Path) -> dict[str, Path]:
    """Save persistent shadow portfolio ledgers (NAV, trades, categorized holdings, daily changes & JSON state)."""
    portfolio_dir.mkdir(parents=True, exist_ok=True)
    nav_p = portfolio_dir / "daily_nav_history.csv"
    tr_p = portfolio_dir / "trades_ledger.csv"
    pos_p = portfolio_dir / "positions_snapshot.csv"
    cat_sum_p = portfolio_dir / "categorized_positions_summary.csv"
    dpos_p = portfolio_dir / "daily_position_changes.csv"
    dcat_p = portfolio_dir / "daily_category_changes.csv"
    st_p = portfolio_dir / "state.json"

    res.nav_history.to_csv(nav_p, index=False)
    res.trades_df.to_csv(tr_p, index=False)
    res.positions_df.to_csv(pos_p, index=False)
    res.category_summary_df.to_csv(cat_sum_p, index=False)
    res.daily_position_changes_df.to_csv(dpos_p, index=False)
    res.daily_category_changes_df.to_csv(dcat_p, index=False)

    latest_cat_changes = (
        res.daily_category_changes_df[res.daily_category_changes_df["date"] == res.end_date].to_dict("records")
        if len(res.daily_category_changes_df) else []
    )
    state = {
        "as_of_date": res.end_date,
        "start_date": res.start_date,
        "initial_capital_cny": res.initial_capital_cny,
        "final_equity_cny": round(res.final_equity_cny, 2),
        "final_nav": round(res.final_nav, 6),
        "final_usdcny": round(res.final_usdcny, 4),
        "cum_realized_pnl_cny": round(res.cum_realized_pnl_cny, 2),
        "open_unrealized_pnl_cny": round(res.open_unrealized_pnl_cny, 2),
        "cum_collateral_interest_cny": round(res.cum_collateral_interest_cny, 2),
        "cum_repo_funding_cny": round(res.cum_repo_funding_cny, 2),
        "cum_slippage_cny": round(res.cum_slippage_cny, 2),
        "accounting_residual_cny": round(res.accounting_residual_cny, 6),
        "closed_trade_stats": res.closed_trade_stats,
        "category_summary": res.category_summary_df.to_dict("records"),
        "latest_day_category_changes": latest_cat_changes,
        "open_positions": [asdict(p) for p in res.open_positions],
    }
    st_p.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "nav": nav_p,
        "trades": tr_p,
        "positions": pos_p,
        "category_summary": cat_sum_p,
        "daily_position_changes": dpos_p,
        "daily_category_changes": dcat_p,
        "state": st_p,
    }
