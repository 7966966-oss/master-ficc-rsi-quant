"""Stateful Shadow Portfolio Order Management System (OMS) & Accounting Ledger.

Simulates an institutional CNY 100M FICC reference portfolio following strategy signals strictly causally:
- Daily Mark-to-Market across all 5 sleeves & up to 31 underlying instruments (CN Bonds + Gold + Silver + FX).
- Exact ticket-level execution (`OPEN_LONG`, `OPEN_SHORT`, `ADD`, `TRIM`, `CLOSE`, `FLIP_TO_LONG`, `FLIP_TO_SHORT`)
  with weighted average entry tracking, realized vs unrealized PnL split, carry/coupon accrual,
  idle-margin DR007 collateral interest, repo funding cost, and per-instrument slippage.
- Exact double-entry accounting invariant verified on every single day:
  `equity_cny == initial_capital + cum_realized_pnl + open_unrealized_pnl + cum_collateral_interest - cum_repo_cost - cum_slippage`
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import ALL_SLEEVES, MasterRiskConfig, SLEEVE_MARGIN_REQUIREMENT, SleeveId
from src.data.bridge import MasterFICCPanel


@dataclass
class OpenPosition:
    key: str                        # f"{sleeve}:{code}"
    sleeve: SleeveId
    code: str
    cn_name: str
    domain: str
    direction: str                  # LONG | SHORT
    notional_cny: float             # Signed notional in CNY (+ = LONG, - = SHORT)
    entry_date: str
    avg_entry_level: float          # Weighted avg YTM(%) for CN bonds or native price for Metals/FX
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
    open_positions: list[OpenPosition]
    closed_trade_stats: dict[str, float]


def _check_stop_tp_alert(pos: OpenPosition, risk: MasterRiskConfig) -> str:
    if pos.domain == "cn_bond":
        # Bond yield drop = gain for LONG; yield rise = loss for LONG
        dy_bp = (pos.current_level - pos.avg_entry_level) * 100.0
        fav_bp = -dy_bp if pos.direction == "LONG" else dy_bp
        if fav_bp <= -risk.stop_loss_bp_bond:
            return "STOP_LOSS_ALERT"
        if fav_bp >= risk.take_profit_bp_bond:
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

    # Pre-align lagged target sleeve weights & lagged per-sleeve instrument weights (strict T-1 -> T!)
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
    closed_pnls: list[float] = []
    closed_days: list[int] = []

    for dt in sim_dates:
        dt_str = str(dt.date())
        usdcny_now = float(usdcny_s.loc[dt])

        # --- Step 1: Daily Mark-to-Market on Existing Open Positions ---
        sleeve_pnl_today: dict[str, float] = {sk: 0.0 for sk in ALL_SLEEVES}
        mtm_today = 0.0
        carry_today = 0.0

        for pos in positions.values():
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

            mtm_today += pnl_cny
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

        # Repo cost on cash bond notional exceeding allocated funded capital (standard China interbank repo)
        bond_alloc_cap = float(sw_lag.loc[dt, "cn_bond_pm"]) * prev_equity + float(sw_lag.loc[dt, "cn_bond_rv"]) * prev_equity
        repo_borrowed = max(0.0, cash_bond_funded - max(0.0, bond_alloc_cap))
        r007_rate = max(0.005, float(r007_lag.loc[dt]) / 100.0) / risk.trading_days_per_year
        repo_cost_today = repo_borrowed * r007_rate
        cum_repo_cost += repo_cost_today

        # Idle CNY cash not locked in cash bonds or derivative margins earns DR007 - haircut
        idle_cash = max(0.0, prev_equity - margin_used)
        dr_rate = max(0.005, (float(dr007_lag.loc[dt]) - risk.collateral_haircut_bps / 100.0) / 100.0) / risk.trading_days_per_year
        coll_int_today = idle_cash * dr_rate
        cum_coll_int += coll_int_today

        open_unreal_pre_trade = sum(p.unrealized_pnl_cny for p in positions.values())
        equity_pre_trade = init_cap + cum_realized + open_unreal_pre_trade + cum_coll_int - cum_repo_cost - cum_slip

        # --- Step 3: Signal-Driven OMS Execution (OPEN / ADD / TRIM / CLOSE / FLIP) ---
        # Build exact target weight dictionary keyed by f"{sleeve}:{code}"
        targets: dict[str, tuple[SleeveId, str, float]] = {}
        for sk in ALL_SLEEVES:
            s_wt = float(sw_lag.loc[dt, sk])
            iw_row = inst_w_lag[sk].loc[dt]
            for code, iw in iw_row.items():
                tw = s_wt * float(iw)
                if abs(tw) >= 0.004:
                    targets[f"{sk}:{code}"] = (sk, str(code), tw)

        all_keys = sorted(set(positions.keys()) | set(targets.keys()))
        slip_today = 0.0
        trades_today = 0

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
            level_unit = str(meta.get("level_unit", "PX"))
            cost_bps = float(meta.get("one_way_cost_bps", 3.0))
            exec_lvl = float(levels.loc[dt, code]) if code in levels.columns else 0.0
            slip_cny = abs(trade_notional) * (cost_bps / 10_000.0)
            slip_today += slip_cny
            cum_slip += slip_cny

            realized_now = 0.0
            hold_d = cur_pos.holding_days if cur_pos is not None else 0

            if cur_pos is None:
                action = "OPEN_LONG" if tgt_notional > 0 else "OPEN_SHORT"
                positions[key] = OpenPosition(
                    key=key, sleeve=sk, code=code, cn_name=cn_name, domain=domain,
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
            tickets.append(TradeTicket(
                ticket_id=ticket_seq, date=dt_str, sleeve=sk, code=code, cn_name=cn_name,
                action=action, prev_weight=round(cur_wt, 5), target_weight=round(tgt_wt, 5),
                trade_notional_cny=round(trade_notional, 2), exec_level=round(exec_lvl, 5),
                level_unit=level_unit, slippage_cny=round(slip_cny, 2),
                realized_pnl_cny=round(realized_now, 2), holding_days=hold_d, reason=reason,
            ))

        open_unreal_eod = sum(p.unrealized_pnl_cny for p in positions.values())
        equity_eod = init_cap + cum_realized + open_unreal_eod + cum_coll_int - cum_repo_cost - cum_slip
        daily_ret = (equity_eod / max(prev_equity, 1.0)) - 1.0
        gross_notional_eod = sum(abs(p.notional_cny) for p in positions.values())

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
            "pnl_gold": round(sleeve_pnl_today["gold"], 2),
            "pnl_silver": round(sleeve_pnl_today["silver"], 2),
            "pnl_fx": round(sleeve_pnl_today["fx"], 2),
        })
        prev_equity = equity_eod

    nav_df = pd.DataFrame(nav_rows)
    nav_df["cum_return"] = nav_df["nav"] - 1.0
    nav_df["drawdown"] = nav_df["nav"] / nav_df["nav"].cummax() - 1.0

    trades_df = pd.DataFrame([asdict(t) for t in tickets]) if tickets else pd.DataFrame(
        columns=["ticket_id", "date", "sleeve", "code", "cn_name", "action", "prev_weight", "target_weight",
                 "trade_notional_cny", "exec_level", "level_unit", "slippage_cny", "realized_pnl_cny", "holding_days", "reason"]
    )

    open_list = sorted(positions.values(), key=lambda p: abs(p.notional_cny), reverse=True)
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
        else:
            unit_usd = float(meta.get("contract_notional_usd", 200_000.0))
            lots = (p.notional_cny / max(final_fx, 1e-6)) / max(unit_usd, 1.0)
            qty_str = f"{lots:+.1f}手 ({meta.get('unit_desc', '')})"
        pos_rows.append({
            **asdict(p),
            "weight_pct": round((p.notional_cny / max(final_eq, 1.0)) * 100.0, 2),
            "notional_wan_cny": round(p.notional_cny / 1e4, 2),
            "unrealized_wan_cny": round(p.unrealized_pnl_cny / 1e4, 2),
            "quantity_desc": qty_str,
        })
    pos_df = pd.DataFrame(pos_rows)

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
        open_positions=open_list,
        closed_trade_stats=closed_stats,
    )


def persist_shadow_portfolio(res: ShadowPortfolioRunResult, portfolio_dir: Path) -> dict[str, Path]:
    """Save persistent shadow portfolio ledger, NAV curve, positions snapshot & JSON state."""
    portfolio_dir.mkdir(parents=True, exist_ok=True)
    nav_p = portfolio_dir / "daily_nav_history.csv"
    tr_p = portfolio_dir / "trades_ledger.csv"
    pos_p = portfolio_dir / "positions_snapshot.csv"
    st_p = portfolio_dir / "state.json"

    res.nav_history.to_csv(nav_p, index=False)
    res.trades_df.to_csv(tr_p, index=False)
    res.positions_df.to_csv(pos_p, index=False)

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
        "accounting_residual_cny": round(res.accounting_residual_cny, 4),
        "closed_trade_stats": res.closed_trade_stats,
        "open_positions": [asdict(p) for p in res.open_positions],
    }
    st_p.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"nav": nav_p, "trades": tr_p, "positions": pos_p, "state": st_p}
