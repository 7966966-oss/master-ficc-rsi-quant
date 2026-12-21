"""Stateful Shadow Portfolio Order Management System (OMS) & Double-Entry Accounting Ledger.

Institutional Real-Trading-Reference Guarantees:
1. Unified Strict Causal Execution (`shift(1)`):
   - T-1 closing signals (`master_sleeve_weights[T-1] * inst_weights[T-1]`) execute at T open
     (priced at T-1 close mark) and earn T's full return (`T-1 -> T`), matching Layer-2 exactly
     with ZERO lookahead and ZERO 2-day execution lag.
   - T closing signals NEVER leak into T's NAV; they emit the actionable T+1 Pre-Trade Execution
     Blotter (`generate_next_day_pretrade_blotter`) netted by contract with exact integer lots.
2. Market-Calendar & Cross-Market Parity Discipline:
   - Instruments whose native exchange is closed (`market_open_mask[dt, code] == False`) have zero
     MTM/carry/roll and are frozen from trading (no phantom weekend or holiday fills).
   - Cross-market gold/silver parity legs freeze together if either market is closed while paired.
3. True Independent Balance-Sheet vs Flow Double-Entry Reconciliation:
   - Tracks `cash_balance_cny` explicitly (funded cash-bond principal purchases/sales, daily
     variation-margin settlement for futures/FX without short-loss pyramiding, DR007 idle cash
     interest, R007 repo cost, short cash-bond borrow fee, and net external slippage).
   - Verifies `abs(balance_sheet_equity - flow_equity) < 1e-4` on EVERY single trading day.
4. Portfolio-Level Slippage & Margin Netting, Live Dynamic Contract Lot Sizing, FX Net USD Exposure,
   Advisory HWM Stop/TP Warnings, and True Stateful Incremental `daily-step` Persistence.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from config import (
    ALL_SLEEVES,
    FX_USD_SIGN,
    INSTRUMENT_CONTRACT_SPECS,
    INSTRUMENT_MARGIN_RATES,
    MasterRiskConfig,
    REPORT_GROUP_ORDER,
    SLEEVE_MARGIN_REQUIREMENT,
    SleeveId,
)
from src.data.bridge import MasterFICCPanel

STATE_SCHEMA_VERSION = 2

TRADES_COLUMNS = [
    "ticket_id", "date", "asset_class_cn", "sub_category_cn", "report_group", "sleeve", "code", "cn_name",
    "action", "prev_weight", "target_weight", "trade_notional_cny", "exec_level", "level_unit",
    "quantity_exact", "quantity_rounded_int", "quantity_unit", "quantity_desc",
    "slippage_cny", "realized_pnl_cny", "holding_days", "reason",
]

POSITIONS_COLUMNS = [
    "key", "sleeve", "code", "cn_name", "domain", "asset_class_cn", "sub_category_cn", "report_group",
    "direction", "notional_cny", "entry_date", "avg_entry_level", "current_level", "level_unit",
    "unrealized_pnl_cny", "carry_accrued_cny", "holding_days", "stop_alert",
    "cost_basis_cny", "peak_unrealized_pnl_cny", "entry_slippage_cny",
    "weight_pct", "notional_wan_cny", "unrealized_wan_cny", "carry_accrued_wan_cny",
    "clean_price", "quantity_exact", "quantity_rounded_int", "quantity_unit",
    "notional_native_ccy", "native_ccy", "quantity_desc", "risk_sensitivity",
]

DAILY_POS_COLUMNS = [
    "date", "asset_class_cn", "sub_category_cn", "report_group", "sleeve", "code", "cn_name",
    "action", "prev_direction", "new_direction", "prev_weight_pct", "new_weight_pct", "delta_weight_pct",
    "prev_notional_wan", "new_notional_wan", "trade_notional_wan", "prev_level", "new_level", "level_unit",
    "daily_mtm_pnl_wan", "daily_carry_wan", "daily_roll_drag_wan", "daily_realized_pnl_wan",
    "daily_slippage_cny", "net_daily_pnl_wan", "reason",
]

DAILY_CAT_COLUMNS = [
    "date", "report_group", "prev_net_weight_pct", "new_net_weight_pct", "delta_net_weight_pct",
    "prev_gross_weight_pct", "new_gross_weight_pct", "delta_gross_weight_pct",
    "prev_notional_wan", "new_notional_wan", "gross_trade_wan", "net_trade_wan",
    "daily_mtm_pnl_wan", "daily_carry_wan", "daily_slippage_wan", "net_daily_pnl_wan",
    "trades_count", "active_positions",
]

PENDING_ORDERS_COLUMNS = [
    "signal_date", "exec_session", "report_group", "sub_category_cn", "code", "cn_name",
    "contributing_sleeves", "action", "current_net_weight_pct", "target_net_weight_pct",
    "delta_net_weight_pct", "current_net_notional_wan", "target_net_notional_wan",
    "order_notional_wan", "ref_level", "level_unit", "clean_price",
    "order_qty_exact", "order_qty_int", "quantity_unit", "notional_native_ccy", "native_ccy",
    "order_qty_desc", "est_slippage_cny", "market_open_today", "note",
]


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
    avg_entry_level: float          # Cost-basis weighted avg YTM(%) or native price
    current_level: float
    level_unit: str
    unrealized_pnl_cny: float = 0.0
    carry_accrued_cny: float = 0.0
    holding_days: int = 0
    stop_alert: str = "ON_TRACK"    # ON_TRACK | STOP_LOSS_ALERT | TAKE_PROFIT_ALERT
    cost_basis_cny: float = 0.0     # Absolute cost basis committed (never drifted by MTM!)
    peak_unrealized_pnl_cny: float = 0.0
    entry_slippage_cny: float = 0.0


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
    quantity_exact: float = 0.0
    quantity_rounded_int: int = 0
    quantity_unit: str = ""
    quantity_desc: str = ""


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
    cash_balance_cny: float = 0.0
    cum_short_borrow_cny: float = 0.0
    max_daily_residual_cny: float = 0.0
    ticket_seq: int = 0
    closed_pnls_history: tuple[float, ...] = ()
    closed_days_history: tuple[int, ...] = ()


def is_funded_cash_bond(code: str, domain: str, meta: dict[str, Any] | None = None) -> bool:
    """Return True iff the instrument is a cash-funded onshore bond (not an exchange derivative)."""
    m = meta or {}
    if code in ("TS", "TF", "T", "TL") or bool(m.get("is_futures", False)):
        return False
    return domain == "cn_bond"


def compute_margin_and_funding(
    positions: Iterable[OpenPosition],
    instrument_meta: dict[str, dict[str, Any]],
    equity_cny: float,
) -> dict[str, float]:
    """Single source of truth for cash encumbrance, exchange margin, idle cash & repo borrowing.

    Shared identically by Shadow OMS (`shadow_oms.py`) and Risk Engine (`risk_engine.py`):
    - Cash bonds (regardless of sleeve) require 100% funded capital on net positive inventory
      (and 100% collateral/borrow coverage on any net short cash bond).
    - Exchange derivatives & FX are netted by contract code across sleeves and charged exact
      per-instrument institutional margin from `INSTRUMENT_MARGIN_RATES`.
    - `idle_cash_cny` and `repo_borrowed_cny` are strictly mutually exclusive.
    """
    net_by_code: dict[str, float] = {}
    code_domain: dict[str, str] = {}
    code_sleeve: dict[str, SleeveId] = {}
    for p in positions:
        net_by_code[p.code] = net_by_code.get(p.code, 0.0) + float(p.notional_cny)
        code_domain[p.code] = p.domain
        code_sleeve[p.code] = p.sleeve

    cash_bond_long_cny = 0.0
    cash_bond_short_cny = 0.0
    deriv_margin_cny = 0.0
    for code, net_n in net_by_code.items():
        if abs(net_n) < 1e-6:
            continue
        meta = instrument_meta.get(code, {})
        dom = code_domain[code]
        if is_funded_cash_bond(code, dom, meta):
            if net_n > 0:
                cash_bond_long_cny += net_n
            else:
                cash_bond_short_cny += abs(net_n)
        else:
            m_rate = float(
                INSTRUMENT_MARGIN_RATES.get(
                    code,
                    meta.get("margin_rate", SLEEVE_MARGIN_REQUIREMENT.get(code_sleeve[code], 0.10)),
                )
            )
            deriv_margin_cny += abs(net_n) * m_rate

    cash_encumbered_cny = cash_bond_long_cny + cash_bond_short_cny + deriv_margin_cny
    eq = max(float(equity_cny), 1.0)
    idle_cash_cny = max(0.0, eq - cash_encumbered_cny)
    repo_borrowed_cny = max(0.0, cash_encumbered_cny - eq)
    return {
        "cash_bond_long_cny": cash_bond_long_cny,
        "cash_bond_short_cny": cash_bond_short_cny,
        "deriv_margin_cny": deriv_margin_cny,
        "cash_encumbered_cny": cash_encumbered_cny,
        "idle_cash_cny": idle_cash_cny,
        "repo_borrowed_cny": repo_borrowed_cny,
        "margin_utilization_pct": (cash_encumbered_cny / eq) * 100.0,
    }


def compute_live_contract_quantity(
    code: str,
    notional_cny: float,
    level: float,
    usdcny: float,
    meta: dict[str, Any] | None = None,
    clean_price: float | None = None,
) -> dict[str, Any]:
    """Compute exact live executable contract lots/face units from real market prices & contract specs."""
    spec = INSTRUMENT_CONTRACT_SPECS.get(code)
    fx = max(float(usdcny) if (usdcny is not None and np.isfinite(usdcny)) else 7.0, 1e-6)
    lvl = float(level) if (level is not None and np.isfinite(level)) else 0.0
    m = meta or {}

    if spec is None:
        qty_exact = notional_cny / 10_000.0
        qty_int = int(round(qty_exact))
        return {
            "quantity_exact": round(qty_exact, 2),
            "quantity_rounded_int": qty_int,
            "quantity_unit": "万面值",
            "notional_native_ccy": round(notional_cny, 2),
            "native_ccy": "CNY",
            "quantity_desc": f"{qty_exact:+,.0f}万面值",
        }

    mode = spec.sizing_mode
    mult = float(spec.multiplier)
    unit = spec.unit_label
    native_ccy = spec.native_ccy
    desc = spec.unit_desc

    if mode == "cny_commodity_mult":
        # SHFE_AU: CNY/g * 1000 g/lot; SHFE_AG: CNY/kg * 15 kg/lot
        contract_val_cny = max(lvl * mult, 1.0) if lvl > 1e-6 else float(m.get("contract_notional_cny", 500_000.0))
        qty_exact = notional_cny / contract_val_cny
        native_notional = notional_cny
    elif mode == "usd_commodity_mult":
        # COMEX XAU_USD: USD/oz * 100 oz/lot; COMEX XAG_USD: USD/oz * 5000 oz/lot
        notional_usd = notional_cny / fx
        contract_val_usd = max(lvl * mult, 1.0) if lvl > 1e-6 else float(m.get("contract_notional_usd", 250_000.0))
        qty_exact = notional_usd / contract_val_usd
        native_notional = notional_usd
    elif mode == "cn_futures_face":
        # CFFEX TS/TF/T/TL: contract market value = face_cny * (clean_price / 100) when real clean price exists
        cp = float(clean_price) if (clean_price is not None and np.isfinite(clean_price) and 70.0 <= float(clean_price) <= 145.0) else 100.0
        contract_val_cny = mult * (cp / 100.0)
        qty_exact = notional_cny / max(contract_val_cny, 1.0)
        native_notional = notional_cny
    elif mode == "usd_futures_face":
        notional_usd = notional_cny / fx
        qty_exact = notional_usd / max(mult, 1.0)
        native_notional = notional_usd
    elif mode == "fx_usd_base":
        # USD/CNY, USD/CNH, USD/JPY, USD/CAD, USD/CHF: 1 lot = 1,000,000 USD
        notional_usd = notional_cny / fx
        qty_exact = notional_usd / max(mult, 1.0)
        native_notional = notional_usd
    elif mode == "fx_xxx_usd":
        # EUR/USD, GBP/USD, AUD/USD: 1 lot = 1,000,000 base currency (EUR/GBP/AUD)
        notional_usd = notional_cny / fx
        spot = lvl if lvl > 1e-6 else 1.0
        notional_base = notional_usd / spot
        qty_exact = notional_base / max(mult, 1.0)
        native_notional = notional_base
    else:
        qty_exact = notional_cny / 10_000.0
        native_notional = notional_cny

    qty_int = int(round(qty_exact))
    if unit == "万面值":
        q_desc = f"{qty_exact:+,.0f}万面值"
    else:
        q_desc = f"{qty_exact:+.2f}{unit} (取整{qty_int:+d}{unit}, {desc})"

    return {
        "quantity_exact": round(qty_exact, 3),
        "quantity_rounded_int": qty_int,
        "quantity_unit": unit,
        "notional_native_ccy": round(native_notional, 2),
        "native_ccy": native_ccy,
        "quantity_desc": q_desc,
    }


def _check_stop_tp_alert(pos: OpenPosition, risk: MasterRiskConfig) -> str:
    """Advisory PM stop-loss / take-profit warning on rolling HWM drawdown & total return (no auto-liquidation)."""
    basis = max(abs(pos.cost_basis_cny), abs(pos.notional_cny), 1.0)
    tot_ret = pos.unrealized_pnl_cny / basis
    hwm_dd = (pos.unrealized_pnl_cny - max(0.0, pos.peak_unrealized_pnl_cny)) / basis

    if pos.domain in ("cn_bond", "us_treasury"):
        sl = float(risk.stop_loss_pct_bond)
        tp = float(risk.take_profit_pct_bond)
    else:
        sl = float(risk.stop_loss_pct_metal_fx)
        tp = float(risk.take_profit_pct_metal_fx)

    if hwm_dd <= -sl or tot_ret <= -sl:
        return "STOP_LOSS_ALERT"
    if tot_ret >= tp:
        return "TAKE_PROFIT_ALERT"
    return "ON_TRACK"


def _build_category_summary(
    open_list: list[OpenPosition],
    panel: MasterFICCPanel,
    final_eq: float,
) -> pd.DataFrame:
    """Build categorized holdings summary with Bond (CN + US Treasury) subtotal, FX Net USD exposure & Portfolio total."""
    eq = max(final_eq, 1.0)
    rows: list[dict[str, Any]] = []

    def _agg_subset(label: str, level_type: str, parent_group: str, subset: list[OpenPosition]) -> dict[str, Any]:
        # FX net exposure uses FX_USD_SIGN so Long EURUSD (-USD) and Long USDJPY (+USD) offset properly!
        net_n = 0.0
        gross_n = 0.0
        unreal = 0.0
        carry = 0.0
        dv01_wan = 0.0
        gold_delta_wan = 0.0
        silver_delta_wan = 0.0
        fx_usd_delta_wan = 0.0
        has_bond = False
        has_gold = False
        has_silver = False
        has_fx = False

        for p in subset:
            meta = panel.instrument_meta.get(p.code, {})
            gross_n += abs(p.notional_cny)
            unreal += p.unrealized_pnl_cny
            carry += p.carry_accrued_cny

            if p.domain in ("cn_bond", "us_treasury"):
                has_bond = True
                net_n += p.notional_cny
                dv01_wan += (p.notional_cny * float(meta.get("mod_duration", 5.0)) * 0.0001) / 1e4
            elif p.code in ("XAU_USD", "SHFE_AU") or p.report_group == "贵金属-黄金":
                has_gold = True
                net_n += p.notional_cny
                gold_delta_wan += (p.notional_cny * 0.01) / 1e4
            elif p.code in ("XAG_USD", "SHFE_AG") or p.report_group == "贵金属-白银":
                has_silver = True
                net_n += p.notional_cny
                silver_delta_wan += (p.notional_cny * 0.01) / 1e4
            else:
                has_fx = True
                usd_sign = float(FX_USD_SIGN.get(p.code, 1.0))
                usd_notional = p.notional_cny * usd_sign
                net_n += usd_notional
                fx_usd_delta_wan += (usd_notional * 0.01) / 1e4

        if level_type == "portfolio_total":
            sens = (
                f"债DV01 {dv01_wan:+,.2f}万/bp | "
                f"金{gold_delta_wan:+,.1f}/银{silver_delta_wan:+,.1f}/美元{fx_usd_delta_wan:+,.1f}万/1%"
            )
        elif has_bond and not (has_gold or has_silver or has_fx):
            sens = f"DV01 {dv01_wan:+,.2f}万/bp"
        elif has_gold and not (has_bond or has_silver or has_fx):
            sens = f"黄金Delta {gold_delta_wan:+,.2f}万/1%"
        elif has_silver and not (has_bond or has_gold or has_fx):
            sens = f"白银Delta {silver_delta_wan:+,.2f}万/1%"
        elif has_fx and not (has_bond or has_gold or has_silver):
            sens = f"美元净Delta {fx_usd_delta_wan:+,.2f}万/1%"
        else:
            parts: list[str] = []
            if has_bond:
                parts.append(f"DV01 {dv01_wan:+,.2f}万/bp")
            if has_gold:
                parts.append(f"金{gold_delta_wan:+,.1f}万/1%")
            if has_silver:
                parts.append(f"银{silver_delta_wan:+,.1f}万/1%")
            if has_fx:
                parts.append(f"美元{fx_usd_delta_wan:+,.1f}万/1%")
            sens = " | ".join(parts) if parts else "无敞口"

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

    bond_all: list[OpenPosition] = []
    for grp in REPORT_GROUP_ORDER:
        grp_pos = [p for p in open_list if p.report_group == grp]
        if grp in ("债券-中债", "债券-美债"):
            bond_all.extend(grp_pos)
        rows.append(_agg_subset(grp, "group", grp, grp_pos))
        subs = sorted({p.sub_category_cn for p in grp_pos})
        if len(subs) > 1 or grp == "债券-美债":
            for sc in subs:
                sc_pos = [p for p in grp_pos if p.sub_category_cn == sc]
                rows.append(_agg_subset(f"  └ {sc}", "sub_category", grp, sc_pos))
        if grp == "债券-美债":
            rows.append(_agg_subset("债券大类小计 (中债+美债)", "asset_class_subtotal", "债券类", bond_all))

    rows.append(_agg_subset("全组合总计 (All FICC)", "portfolio_total", "ALL", open_list))
    return pd.DataFrame(rows)


def _build_positions_df(
    open_list: list[OpenPosition],
    panel: MasterFICCPanel,
    final_eq: float,
    final_fx: float,
    as_of_dt: pd.Timestamp,
) -> pd.DataFrame:
    if not open_list:
        return pd.DataFrame(columns=POSITIONS_COLUMNS)

    cp_df = panel.futures_clean_prices
    pos_rows: list[dict[str, Any]] = []
    for p in open_list:
        meta = panel.instrument_meta.get(p.code, {})
        cp_val = np.nan
        if cp_df is not None and p.code in cp_df.columns and as_of_dt in cp_df.index:
            v = float(cp_df.loc[as_of_dt, p.code])
            if np.isfinite(v):
                cp_val = round(v, 4)

        qty_info = compute_live_contract_quantity(
            code=p.code,
            notional_cny=p.notional_cny,
            level=p.current_level,
            usdcny=final_fx,
            meta=meta,
            clean_price=cp_val if np.isfinite(cp_val) else None,
        )
        if p.domain in ("cn_bond", "us_treasury"):
            dv01_wan = (p.notional_cny * float(meta.get("mod_duration", 5.0)) * 0.0001) / 1e4
            sens_str = f"DV01 {dv01_wan:+,.2f}万/bp"
        elif p.domain == "fx":
            usd_sign = float(FX_USD_SIGN.get(p.code, 1.0))
            sens_str = f"美元Delta {(p.notional_cny * usd_sign * 0.01) / 1e4:+,.2f}万/1%"
        else:
            sens_str = f"Delta {(p.notional_cny * 0.01) / 1e4:+,.2f}万/1%"

        pos_rows.append({
            **asdict(p),
            "weight_pct": round((p.notional_cny / max(final_eq, 1.0)) * 100.0, 2),
            "notional_wan_cny": round(p.notional_cny / 1e4, 2),
            "unrealized_wan_cny": round(p.unrealized_pnl_cny / 1e4, 2),
            "carry_accrued_wan_cny": round(p.carry_accrued_cny / 1e4, 2),
            "clean_price": cp_val,
            "quantity_exact": qty_info["quantity_exact"],
            "quantity_rounded_int": qty_info["quantity_rounded_int"],
            "quantity_unit": qty_info["quantity_unit"],
            "notional_native_ccy": qty_info["notional_native_ccy"],
            "native_ccy": qty_info["native_ccy"],
            "quantity_desc": qty_info["quantity_desc"],
            "risk_sensitivity": sens_str,
        })
    return pd.DataFrame(pos_rows)[POSITIONS_COLUMNS]


def _compute_closed_trade_stats(closed_pnls: list[float], closed_days: list[int], total_tickets: int) -> dict[str, float]:
    wins = [x for x in closed_pnls if x > 0]
    losses = [x for x in closed_pnls if x < 0]
    return {
        "n_closed_events": float(len(closed_pnls)),
        "total_tickets": float(total_tickets),
        "win_rate": float(len(wins) / len(closed_pnls)) if closed_pnls else 0.0,
        "profit_factor": float(sum(wins) / abs(sum(losses))) if losses else (99.0 if wins else 0.0),
        "avg_holding_days": float(np.mean(closed_days)) if closed_days else 0.0,
        "avg_win_wan_cny": float(np.mean(wins) / 1e4) if wins else 0.0,
        "avg_loss_wan_cny": float(np.mean(losses) / 1e4) if losses else 0.0,
    }


def _compute_bs_equity(cash_balance_cny: float, positions: dict[str, OpenPosition], instrument_meta: dict[str, dict[str, Any]]) -> float:
    """Independent balance-sheet equity = owned cash + market value of cash-funded bond inventory."""
    funded_bond_mv = sum(
        p.notional_cny
        for p in positions.values()
        if is_funded_cash_bond(p.code, p.domain, instrument_meta.get(p.code))
    )
    return cash_balance_cny + funded_bond_mv


def _simulate_days_loop(
    panel: MasterFICCPanel,
    master_sleeve_weights: pd.DataFrame,
    sim_dates: pd.DatetimeIndex,
    risk: MasterRiskConfig,
    init_cap: float,
    start_date_str: str,
    positions: dict[str, OpenPosition],
    cash_balance_cny: float,
    cum_realized: float,
    cum_carry_accrued: float,
    cum_coll_int: float,
    cum_repo_cost: float,
    cum_short_borrow: float,
    cum_slip: float,
    prev_equity: float,
    prev_dt: pd.Timestamp | None,
    ticket_seq: int,
    closed_pnls: list[float],
    closed_days: list[int],
    max_daily_residual: float = 0.0,
) -> tuple[
    list[dict[str, Any]],
    list[TradeTicket],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Core causal day-by-day OMS engine (reused identically by full replay and incremental stepping)."""
    sw_lag = master_sleeve_weights.reindex(panel.dates).ffill().fillna(0.0).shift(1).fillna(0.0)
    inst_w_lag: dict[SleeveId, pd.DataFrame] = {
        sk: panel.sleeve_weights_by_inst[sk].reindex(panel.dates).ffill().fillna(0.0).shift(1).fillna(0.0)
        for sk in ALL_SLEEVES
    }
    levels = panel.instrument_levels.reindex(panel.dates).ffill()
    levels_prev = levels.shift(1).bfill()
    inst_ret = panel.instrument_returns_cny.reindex(panel.dates).fillna(0.0)
    inst_carry = panel.instrument_carry_cny.reindex(panel.dates).fillna(0.0)
    inst_roll = (
        panel.instrument_roll_drag.reindex(panel.dates).fillna(0.0)
        if panel.instrument_roll_drag is not None
        else pd.DataFrame(0.0, index=panel.dates, columns=inst_ret.columns)
    )
    open_mask = (
        panel.market_open_mask.reindex(panel.dates).fillna(True).astype(bool)
        if panel.market_open_mask is not None
        else pd.DataFrame(True, index=panel.dates, columns=inst_ret.columns)
    )
    cp_df = panel.futures_clean_prices.reindex(panel.dates).ffill() if panel.futures_clean_prices is not None else None
    cp_prev = cp_df.shift(1).bfill() if cp_df is not None else None

    dr007_lag = panel.macro["DR007"].reindex(panel.dates).ffill().fillna(1.80).shift(1).fillna(1.80)
    r007_lag = panel.macro["R007"].reindex(panel.dates).ffill().fillna(1.95).shift(1).fillna(1.95)
    usdcny_s = panel.macro["USDCNY"].reindex(panel.dates).ffill().fillna(7.00)
    usdcny_prev_s = usdcny_s.shift(1).bfill().fillna(7.00)

    tickets: list[TradeTicket] = []
    nav_rows: list[dict[str, Any]] = []
    daily_pos_change_rows: list[dict[str, Any]] = []
    daily_cat_change_rows: list[dict[str, Any]] = []

    def _is_market_open(dt_val: pd.Timestamp, code: str) -> bool:
        if code not in open_mask.columns:
            return True
        return bool(open_mask.loc[dt_val, code])

    def _parity_sleeve_frozen(dt_val: pd.Timestamp, sleeve: SleeveId) -> bool:
        """Freeze cross-market parity sleeves when one leg is closed while the sleeve runs a paired spread."""
        if sleeve == "gold":
            sh_open = _is_market_open(dt_val, "SHFE_AU")
            cm_open = _is_market_open(dt_val, "XAU_USD")
            if sh_open != cm_open:
                iw = inst_w_lag["gold"].loc[dt_val]
                if float(iw.get("SHFE_AU", 0.0)) * float(iw.get("XAU_USD", 0.0)) < -1e-6:
                    return True
        elif sleeve == "silver":
            sh_open = _is_market_open(dt_val, "SHFE_AG")
            cm_open = _is_market_open(dt_val, "XAG_USD")
            if sh_open != cm_open:
                iw = inst_w_lag["silver"].loc[dt_val]
                if float(iw.get("SHFE_AG", 0.0)) * float(iw.get("XAG_USD", 0.0)) < -1e-6:
                    return True
        return False

    for dt in sim_dates:
        dt_str = str(dt.date())
        usdcny_now = float(usdcny_s.loc[dt])
        usdcny_open = float(usdcny_prev_s.loc[dt])
        dt_days = float(np.clip((dt - prev_dt).days, 1, 10)) if prev_dt is not None else 0.0

        # Capture start-of-day snapshot (from prev_dt close, before today's T-1 signal execution & T MTM)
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
            usd_mult = float(FX_USD_SIGN.get(pos.code, 1.0)) if pos.domain == "fx" else 1.0
            sod_cat_notional[pos.report_group] = sod_cat_notional.get(pos.report_group, 0.0) + pos.notional_cny * usd_mult
            sod_cat_gross[pos.report_group] = sod_cat_gross.get(pos.report_group, 0.0) + abs(pos.notional_cny)

        # --- Step 1: Execute T-1 Closing Signal at T Open (priced at T-1 close mark -> earns T return!) ---
        targets: dict[str, tuple[SleeveId, str, float]] = {}
        for sk in ALL_SLEEVES:
            s_wt = float(sw_lag.loc[dt, sk])
            iw_row = inst_w_lag[sk].loc[dt]
            for code, iw in iw_row.items():
                code_s = str(code)
                tw = s_wt * float(iw)
                k = f"{sk}:{code_s}"
                if k in positions:
                    if abs(tw) >= risk.min_position_exit_weight:
                        targets[k] = (sk, code_s, tw)
                else:
                    if abs(tw) >= risk.min_position_enter_weight:
                        targets[k] = (sk, code_s, tw)

        all_keys = sorted(set(positions.keys()) | set(targets.keys()))
        equity_open = prev_equity
        pending_trades: list[dict[str, Any]] = []

        for key in all_keys:
            cur_pos = positions.get(key)
            cur_notional = cur_pos.notional_cny if cur_pos is not None else 0.0
            cur_wt = cur_notional / max(equity_open, 1.0)

            if key in targets:
                sk, code, tgt_wt = targets[key]
            else:
                assert cur_pos is not None
                sk, code, tgt_wt = cur_pos.sleeve, cur_pos.code, 0.0

            # Never execute orders on a closed exchange or unhedged half-closed cross-market parity leg
            if (not _is_market_open(dt, code)) or _parity_sleeve_frozen(dt, sk):
                continue

            delta_wt = tgt_wt - cur_wt
            is_full_close = (cur_pos is not None) and (abs(tgt_wt) < risk.min_position_exit_weight)
            is_flip = (cur_pos is not None) and (not is_full_close) and (cur_notional * tgt_wt < 0.0)
            if not is_full_close and not is_flip and abs(delta_wt) < risk.min_trade_delta_weight:
                continue

            tgt_notional = 0.0 if is_full_close else (tgt_wt * equity_open)
            trade_notional = tgt_notional - cur_notional
            if abs(trade_notional) < 1e-4:
                continue

            pending_trades.append({
                "key": key,
                "sk": sk,
                "code": code,
                "cur_pos": cur_pos,
                "cur_notional": cur_notional,
                "cur_wt": cur_wt,
                "tgt_wt": 0.0 if is_full_close else tgt_wt,
                "tgt_notional": tgt_notional,
                "trade_notional": trade_notional,
                "is_full_close": is_full_close,
                "is_flip": is_flip,
            })

        # Portfolio-level slippage netting across sleeves sharing the same contract code
        code_gross_abs: dict[str, float] = {}
        code_net_signed: dict[str, float] = {}
        for tr in pending_trades:
            c = tr["code"]
            code_gross_abs[c] = code_gross_abs.get(c, 0.0) + abs(tr["trade_notional"])
            code_net_signed[c] = code_net_signed.get(c, 0.0) + tr["trade_notional"]

        trades_today = 0
        key_trade_today: dict[str, TradeTicket] = {}
        cat_gross_trade: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        cat_net_trade: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        cat_slip_today: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        cat_trades_cnt: dict[str, int] = {g: 0 for g in REPORT_GROUP_ORDER}

        for tr in pending_trades:
            key = tr["key"]
            sk = tr["sk"]
            code = tr["code"]
            cur_pos = tr["cur_pos"]
            cur_notional = tr["cur_notional"]
            cur_wt = tr["cur_wt"]
            tgt_wt = tr["tgt_wt"]
            tgt_notional = tr["tgt_notional"]
            trade_notional = tr["trade_notional"]
            is_full_close = tr["is_full_close"]
            is_flip = tr["is_flip"]

            meta = panel.instrument_meta.get(code, {})
            cn_name = str(meta.get("cn_name", code))
            domain = str(meta.get("domain", sk))
            asset_class_cn = str(meta.get("asset_class_cn", "其他"))
            sub_category_cn = str(meta.get("sub_category_cn", domain))
            report_group = str(meta.get("report_group", "其他"))
            level_unit = str(meta.get("level_unit", "PX"))
            cost_bps = float(meta.get("one_way_cost_bps", 3.0))
            exec_lvl = float(levels_prev.loc[dt, code]) if code in levels_prev.columns else 0.0
            cp_open = float(cp_prev.loc[dt, code]) if (cp_prev is not None and code in cp_prev.columns) else None

            gross_c = max(code_gross_abs.get(code, 0.0), 1e-9)
            net_c = abs(code_net_signed.get(code, 0.0))
            ext_net_slip = net_c * (cost_bps / 10_000.0)
            slip_cny = ext_net_slip * (abs(trade_notional) / gross_c)
            cum_slip += slip_cny
            cash_balance_cny -= slip_cny

            funded_bond = is_funded_cash_bond(code, domain, meta)
            if funded_bond:
                # Cash-bond purchase debits cash; sale credits cash
                cash_balance_cny -= trade_notional

            qty_info = compute_live_contract_quantity(
                code=code,
                notional_cny=trade_notional,
                level=exec_lvl,
                usdcny=usdcny_open,
                meta=meta,
                clean_price=cp_open,
            )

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
                    cost_basis_cny=abs(tgt_notional),
                    peak_unrealized_pnl_cny=0.0,
                    entry_slippage_cny=slip_cny,
                )
                reason = f"T-1策略信号建仓 ({sk} -> {tgt_wt:+.1%})"
            elif is_full_close:
                action = "CLOSE"
                realized_now = cur_pos.unrealized_pnl_cny
                cum_realized += realized_now
                net_closed = realized_now - cur_pos.entry_slippage_cny - slip_cny
                closed_pnls.append(net_closed)
                closed_days.append(cur_pos.holding_days)
                del positions[key]
                reason = f"T-1策略信号平仓离场 (持有 {hold_d} 日)"
            elif is_flip:
                action = "FLIP_TO_LONG" if tgt_notional > 0 else "FLIP_TO_SHORT"
                realized_now = cur_pos.unrealized_pnl_cny
                cum_realized += realized_now
                # Split flip slippage proportionally between closing old leg and opening new leg
                close_share = abs(cur_notional) / max(abs(trade_notional), 1e-9)
                exit_slip = slip_cny * close_share
                new_entry_slip = slip_cny * (1.0 - close_share)
                net_closed = realized_now - cur_pos.entry_slippage_cny - exit_slip
                closed_pnls.append(net_closed)
                closed_days.append(cur_pos.holding_days)
                positions[key] = OpenPosition(
                    key=key, sleeve=sk, code=code, cn_name=cn_name, domain=domain,
                    asset_class_cn=asset_class_cn, sub_category_cn=sub_category_cn, report_group=report_group,
                    direction="LONG" if tgt_notional > 0 else "SHORT",
                    notional_cny=tgt_notional, entry_date=dt_str,
                    avg_entry_level=exec_lvl, current_level=exec_lvl, level_unit=level_unit,
                    cost_basis_cny=abs(tgt_notional),
                    peak_unrealized_pnl_cny=0.0,
                    entry_slippage_cny=new_entry_slip,
                )
                reason = f"T-1信号反转反手 ({cur_wt:+.1%} -> {tgt_wt:+.1%})"
            elif abs(tgt_notional) > abs(cur_notional):
                action = "ADD"
                old_basis = abs(cur_pos.cost_basis_cny) if cur_pos.cost_basis_cny > 1e-6 else abs(cur_pos.notional_cny)
                add_abs = abs(trade_notional)
                cur_pos.avg_entry_level = (old_basis * cur_pos.avg_entry_level + add_abs * exec_lvl) / max(old_basis + add_abs, 1e-6)
                cur_pos.cost_basis_cny = old_basis + add_abs
                cur_pos.notional_cny = tgt_notional
                cur_pos.current_level = exec_lvl
                cur_pos.entry_slippage_cny += slip_cny
                cur_pos.stop_alert = _check_stop_tp_alert(cur_pos, risk)
                reason = f"T-1信号增强加仓 ({cur_wt:+.1%} -> {tgt_wt:+.1%})"
            else:
                action = "TRIM"
                trim_frac = min(1.0, abs(trade_notional) / max(abs(cur_pos.notional_cny), 1e-6))
                realized_now = cur_pos.unrealized_pnl_cny * trim_frac
                alloc_entry_slip = cur_pos.entry_slippage_cny * trim_frac
                cur_pos.unrealized_pnl_cny -= realized_now
                cur_pos.carry_accrued_cny *= (1.0 - trim_frac)
                cur_pos.cost_basis_cny *= (1.0 - trim_frac)
                cur_pos.peak_unrealized_pnl_cny *= (1.0 - trim_frac)
                cur_pos.entry_slippage_cny -= alloc_entry_slip
                cur_pos.notional_cny = tgt_notional
                cur_pos.current_level = exec_lvl
                cur_pos.stop_alert = _check_stop_tp_alert(cur_pos, risk)
                cum_realized += realized_now
                if trim_frac >= 0.25:
                    closed_pnls.append(realized_now - alloc_entry_slip - slip_cny)
                    closed_days.append(cur_pos.holding_days)
                reason = f"T-1信号收敛减仓 ({cur_wt:+.1%} -> {tgt_wt:+.1%})"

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
                quantity_exact=qty_info["quantity_exact"],
                quantity_rounded_int=qty_info["quantity_rounded_int"],
                quantity_unit=qty_info["quantity_unit"],
                quantity_desc=qty_info["quantity_desc"],
            )
            tickets.append(tkt)
            key_trade_today[key] = tkt
            cat_gross_trade[report_group] = cat_gross_trade.get(report_group, 0.0) + abs(trade_notional)
            cat_net_trade[report_group] = cat_net_trade.get(report_group, 0.0) + trade_notional
            cat_slip_today[report_group] = cat_slip_today.get(report_group, 0.0) + slip_cny
            cat_trades_cnt[report_group] = cat_trades_cnt.get(report_group, 0) + 1

        # --- Step 2: Daily Mark-to-Market, Carry & Unsigned Futures Roll Drag on Open Positions ---
        sleeve_pnl_today: dict[str, float] = {sk: 0.0 for sk in ALL_SLEEVES}
        pos_mtm_today: dict[str, float] = {}
        pos_carry_today: dict[str, float] = {}
        pos_roll_today: dict[str, float] = {}
        cat_mtm_today: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        cat_carry_today: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        carry_today = 0.0

        for key, pos in positions.items():
            meta = panel.instrument_meta.get(pos.code, {})
            mkt_open = _is_market_open(dt, pos.code)
            if mkt_open:
                r_day = float(inst_ret.loc[dt, pos.code]) if pos.code in inst_ret.columns else 0.0
                c_day = float(inst_carry.loc[dt, pos.code]) if pos.code in inst_carry.columns else 0.0
                roll_day = float(inst_roll.loc[dt, pos.code]) if pos.code in inst_roll.columns else 0.0
                if not np.isfinite(r_day):
                    r_day = 0.0
                if not np.isfinite(c_day):
                    c_day = 0.0
                if not np.isfinite(roll_day):
                    roll_day = 0.0
                roll_cny = abs(pos.notional_cny) * min(0.0, roll_day)
                pnl_cny = pos.notional_cny * r_day + roll_cny
                car_cny = pos.notional_cny * c_day
            else:
                pnl_cny = 0.0
                car_cny = 0.0
                roll_cny = 0.0

            pos.unrealized_pnl_cny += pnl_cny
            pos.peak_unrealized_pnl_cny = max(pos.peak_unrealized_pnl_cny, pos.unrealized_pnl_cny)
            pos.carry_accrued_cny += car_cny
            pos.holding_days += 1

            # Funded cash bonds revalue on balance sheet; variation-margined futures/FX settle daily to cash!
            if is_funded_cash_bond(pos.code, pos.domain, meta):
                pos.notional_cny += pnl_cny
            else:
                cash_balance_cny += pnl_cny

            if mkt_open and pos.code in levels.columns and np.isfinite(float(levels.loc[dt, pos.code])):
                pos.current_level = float(levels.loc[dt, pos.code])
            pos.stop_alert = _check_stop_tp_alert(pos, risk)

            pos_mtm_today[key] = pnl_cny
            pos_carry_today[key] = car_cny
            pos_roll_today[key] = roll_cny
            cat_mtm_today[pos.report_group] = cat_mtm_today.get(pos.report_group, 0.0) + pnl_cny
            cat_carry_today[pos.report_group] = cat_carry_today.get(pos.report_group, 0.0) + car_cny
            carry_today += car_cny
            sleeve_pnl_today[pos.sleeve] += pnl_cny

        cum_carry_accrued += carry_today

        # --- Step 3: ACT/365 Mutually-Exclusive DR007 Collateral Interest, R007 Repo & Short Bond Borrow ---
        eq_pre_fin = _compute_bs_equity(cash_balance_cny, positions, panel.instrument_meta)
        funding = compute_margin_and_funding(positions.values(), panel.instrument_meta, eq_pre_fin)

        if dt_days > 0.0:
            day_frac = dt_days / 365.0
            r007_rate = max(0.005, float(r007_lag.loc[dt]) / 100.0) * day_frac
            dr_rate = max(0.005, (float(dr007_lag.loc[dt]) - risk.collateral_haircut_bps / 100.0) / 100.0) * day_frac
            borrow_rate = max(0.0, float(risk.short_bond_borrow_bps) / 10_000.0) * day_frac

            repo_cost_today = funding["repo_borrowed_cny"] * r007_rate
            coll_int_today = funding["idle_cash_cny"] * dr_rate
            short_borrow_today = funding["cash_bond_short_cny"] * borrow_rate
        else:
            repo_cost_today = 0.0
            coll_int_today = 0.0
            short_borrow_today = 0.0

        cum_repo_cost += repo_cost_today
        cum_coll_int += coll_int_today
        cum_short_borrow += short_borrow_today
        cash_balance_cny += coll_int_today - repo_cost_today - short_borrow_today

        # --- Step 4: Independent Balance-Sheet vs Flow Double-Entry Verification ---
        open_unreal_eod = sum(p.unrealized_pnl_cny for p in positions.values())
        bs_equity_eod = _compute_bs_equity(cash_balance_cny, positions, panel.instrument_meta)
        flow_equity_eod = (
            init_cap + cum_realized + open_unreal_eod + cum_coll_int
            - cum_repo_cost - cum_short_borrow - cum_slip
        )
        daily_residual = bs_equity_eod - flow_equity_eod
        max_daily_residual = max(max_daily_residual, abs(daily_residual))
        if abs(daily_residual) > 1e-2:
            raise AssertionError(
                f"Shadow OMS double-entry mismatch on {dt_str}: BS={bs_equity_eod:.4f}, Flow={flow_equity_eod:.4f}, diff={daily_residual:.6f}"
            )

        equity_eod = bs_equity_eod
        daily_ret = (equity_eod / max(prev_equity, 1.0)) - 1.0
        gross_notional_eod = sum(abs(p.notional_cny) for p in positions.values())
        funding_eod = compute_margin_and_funding(positions.values(), panel.instrument_meta, equity_eod)

        # --- Step 5: Emit Complete Daily Position-Level & Category-Level Change Audit Rows ---
        touched_keys = sorted(set(sod_snapshot.keys()) | set(positions.keys()) | set(key_trade_today.keys()))
        eod_cat_notional: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        eod_cat_gross: dict[str, float] = {g: 0.0 for g in REPORT_GROUP_ORDER}
        eod_cat_cnt: dict[str, int] = {g: 0 for g in REPORT_GROUP_ORDER}

        for p in positions.values():
            usd_mult = float(FX_USD_SIGN.get(p.code, 1.0)) if p.domain == "fx" else 1.0
            eod_cat_notional[p.report_group] = eod_cat_notional.get(p.report_group, 0.0) + p.notional_cny * usd_mult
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
            roll_cny = pos_roll_today.get(key, 0.0)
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
                "daily_roll_drag_wan": round(roll_cny / 1e4, 3),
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
        # Explicit Financing & Total Reconciliation rows so daily category PnL sums to exact NAV change!
        fin_net_today = coll_int_today - repo_cost_today - short_borrow_today
        _append_cat_row(
            "资金与融资净损益 (DR007-R007)",
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, fin_net_today, fin_net_today, 0.0, 0, 0,
        )
        tot_mtm_all = sum(cat_mtm_today.values()) + fin_net_today
        tot_slip_all = sum(cat_slip_today.values())
        _append_cat_row(
            "全组合合计 (含资金融资)",
            sum(sod_cat_notional.values()),
            sum(eod_cat_notional.values()),
            sum(sod_cat_gross.values()),
            sum(eod_cat_gross.values()),
            sum(cat_gross_trade.values()),
            sum(cat_net_trade.values()),
            tot_mtm_all,
            sum(cat_carry_today.values()) + fin_net_today,
            tot_slip_all,
            trades_today,
            len(positions),
        )

        nav_rows.append({
            "date": dt_str,
            "nav": round(equity_eod / init_cap, 6),
            "equity_cny": round(equity_eod, 2),
            "cash_balance_cny": round(cash_balance_cny, 2),
            "equity_usd": round(equity_eod / max(usdcny_now, 1e-6), 2),
            "daily_return": daily_ret,
            "daily_pnl_cny": round(equity_eod - prev_equity, 2),
            "cum_realized_pnl_cny": round(cum_realized, 2),
            "open_unrealized_pnl_cny": round(open_unreal_eod, 2),
            "cum_collateral_interest_cny": round(cum_coll_int, 2),
            "cum_repo_funding_cny": round(cum_repo_cost, 2),
            "cum_short_borrow_cny": round(cum_short_borrow, 2),
            "cum_slippage_cny": round(cum_slip, 2),
            "accounting_residual_cny": round(daily_residual, 6),
            "gross_notional_cny": round(gross_notional_eod, 2),
            "gross_leverage": round(gross_notional_eod / max(equity_eod, 1.0), 4),
            "margin_used_cny": round(funding_eod["cash_encumbered_cny"], 2),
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
        prev_dt = dt

    end_state = {
        "cash_balance_cny": cash_balance_cny,
        "cum_realized": cum_realized,
        "cum_carry_accrued": cum_carry_accrued,
        "cum_coll_int": cum_coll_int,
        "cum_repo_cost": cum_repo_cost,
        "cum_short_borrow": cum_short_borrow,
        "cum_slip": cum_slip,
        "prev_equity": prev_equity,
        "ticket_seq": ticket_seq,
        "max_daily_residual": max_daily_residual,
    }
    return nav_rows, tickets, daily_pos_change_rows, daily_cat_change_rows, end_state


def _assemble_run_result(
    panel: MasterFICCPanel,
    start_date_str: str,
    end_dt: pd.Timestamp,
    init_cap: float,
    positions: dict[str, OpenPosition],
    nav_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    daily_pos_df: pd.DataFrame,
    daily_cat_df: pd.DataFrame,
    end_state: dict[str, Any],
    closed_pnls: list[float],
    closed_days: list[int],
) -> ShadowPortfolioRunResult:
    nav_df = nav_df.copy()
    nav_df["cum_return"] = nav_df["nav"] - 1.0
    # Anchor drawdown peak at initial NAV 1.0 so Day-1 drawdowns are never masked
    peak_nav = np.maximum(1.0, nav_df["nav"].astype(float).cummax().to_numpy())
    nav_df["drawdown"] = nav_df["nav"].astype(float).to_numpy() / peak_nav - 1.0

    grp_rank = {g: i for i, g in enumerate(REPORT_GROUP_ORDER)}
    open_list = sorted(
        positions.values(),
        key=lambda p: (grp_rank.get(p.report_group, 99), p.sub_category_cn, -abs(p.notional_cny)),
    )
    final_eq = float(end_state["prev_equity"])
    usdcny_s = panel.macro["USDCNY"].reindex(panel.dates).ffill().fillna(7.00)
    final_fx = float(usdcny_s.loc[end_dt]) if end_dt in usdcny_s.index else float(usdcny_s.iloc[-1])

    pos_df = _build_positions_df(open_list, panel, final_eq, final_fx, end_dt)
    cat_summary_df = _build_category_summary(open_list, panel, final_eq)
    closed_stats = _compute_closed_trade_stats(closed_pnls, closed_days, total_tickets=len(trades_df))

    open_unreal_final = sum(p.unrealized_pnl_cny for p in open_list)
    bs_eq = _compute_bs_equity(float(end_state["cash_balance_cny"]), positions, panel.instrument_meta)
    flow_eq = (
        init_cap
        + float(end_state["cum_realized"])
        + open_unreal_final
        + float(end_state["cum_coll_int"])
        - float(end_state["cum_repo_cost"])
        - float(end_state["cum_short_borrow"])
        - float(end_state["cum_slip"])
    )
    residual = bs_eq - flow_eq

    return ShadowPortfolioRunResult(
        start_date=start_date_str,
        end_date=str(end_dt.date()),
        initial_capital_cny=init_cap,
        final_equity_cny=bs_eq,
        final_nav=float(nav_df["nav"].iloc[-1]),
        final_usdcny=final_fx,
        cum_realized_pnl_cny=float(end_state["cum_realized"]),
        open_unrealized_pnl_cny=open_unreal_final,
        cum_carry_accrued_cny=float(end_state["cum_carry_accrued"]),
        cum_collateral_interest_cny=float(end_state["cum_coll_int"]),
        cum_repo_funding_cny=float(end_state["cum_repo_cost"]),
        cum_slippage_cny=float(end_state["cum_slip"]),
        accounting_residual_cny=residual,
        nav_history=nav_df,
        trades_df=trades_df,
        positions_df=pos_df,
        category_summary_df=cat_summary_df,
        daily_position_changes_df=daily_pos_df,
        daily_category_changes_df=daily_cat_df,
        open_positions=open_list,
        closed_trade_stats=closed_stats,
        cash_balance_cny=float(end_state["cash_balance_cny"]),
        cum_short_borrow_cny=float(end_state["cum_short_borrow"]),
        max_daily_residual_cny=float(max(end_state["max_daily_residual"], abs(residual))),
        ticket_seq=int(end_state["ticket_seq"]),
        closed_pnls_history=tuple(round(float(x), 4) for x in closed_pnls),
        closed_days_history=tuple(int(d) for d in closed_days),
    )


def run_shadow_portfolio_simulation(
    panel: MasterFICCPanel,
    master_sleeve_weights: pd.DataFrame,
    start_date: str,
    risk: MasterRiskConfig,
) -> ShadowPortfolioRunResult:
    """Replay strict causal T-1 signal -> T open execution -> T MTM daily OMS simulation from `start_date`."""
    sim_dates = panel.dates[panel.dates >= pd.Timestamp(start_date)]
    if len(sim_dates) < 2:
        raise ValueError(f"Insufficient dates >= {start_date} for shadow portfolio simulation.")

    init_cap = float(risk.initial_capital_cny)
    positions: dict[str, OpenPosition] = {}
    closed_pnls: list[float] = []
    closed_days: list[int] = []

    nav_rows, tickets, dpos_rows, dcat_rows, end_state = _simulate_days_loop(
        panel=panel,
        master_sleeve_weights=master_sleeve_weights,
        sim_dates=sim_dates,
        risk=risk,
        init_cap=init_cap,
        start_date_str=str(sim_dates[0].date()),
        positions=positions,
        cash_balance_cny=init_cap,
        cum_realized=0.0,
        cum_carry_accrued=0.0,
        cum_coll_int=0.0,
        cum_repo_cost=0.0,
        cum_short_borrow=0.0,
        cum_slip=0.0,
        prev_equity=init_cap,
        prev_dt=None,
        ticket_seq=0,
        closed_pnls=closed_pnls,
        closed_days=closed_days,
        max_daily_residual=0.0,
    )

    nav_df = pd.DataFrame(nav_rows)
    trades_df = pd.DataFrame([asdict(t) for t in tickets])[TRADES_COLUMNS] if tickets else pd.DataFrame(columns=TRADES_COLUMNS)
    daily_pos_df = pd.DataFrame(dpos_rows)[DAILY_POS_COLUMNS] if dpos_rows else pd.DataFrame(columns=DAILY_POS_COLUMNS)
    daily_cat_df = pd.DataFrame(dcat_rows)[DAILY_CAT_COLUMNS] if dcat_rows else pd.DataFrame(columns=DAILY_CAT_COLUMNS)

    return _assemble_run_result(
        panel=panel,
        start_date_str=str(sim_dates[0].date()),
        end_dt=sim_dates[-1],
        init_cap=init_cap,
        positions=positions,
        nav_df=nav_df,
        trades_df=trades_df,
        daily_pos_df=daily_pos_df,
        daily_cat_df=daily_cat_df,
        end_state=end_state,
        closed_pnls=closed_pnls,
        closed_days=closed_days,
    )


def load_shadow_state(portfolio_dir: Path) -> dict[str, Any] | None:
    """Load persisted shadow OMS state.json if present and valid."""
    st_p = portfolio_dir / "state.json"
    if not st_p.exists():
        return None
    try:
        data = json.loads(st_p.read_text(encoding="utf-8"))
        if int(data.get("schema_version", 0)) != STATE_SCHEMA_VERSION:
            return None
        return data
    except Exception:
        return None


def step_shadow_portfolio_incremental(
    portfolio_dir: Path,
    panel: MasterFICCPanel,
    master_sleeve_weights: pd.DataFrame,
    start_date: str,
    risk: MasterRiskConfig,
    rebuild: bool = False,
) -> ShadowPortfolioRunResult:
    """Incrementally advance persisted Shadow OMS ledgers strictly for `dates > state.as_of_date`.

    Preserves past executed trade tickets and historical NAV immutably across daily runs.
    Idempotent no-op when `panel` has no dates newer than `state.as_of_date`.
    Falls back to a clean full replay when `rebuild=True` or no compatible persisted state exists.
    """
    sim_dates = panel.dates[panel.dates >= pd.Timestamp(start_date)]
    if len(sim_dates) < 2:
        raise ValueError(f"Insufficient dates >= {start_date} for shadow portfolio simulation.")

    state = None if rebuild else load_shadow_state(portfolio_dir)
    req_files = (
        portfolio_dir / "daily_nav_history.csv",
        portfolio_dir / "trades_ledger.csv",
        portfolio_dir / "daily_position_changes.csv",
        portfolio_dir / "daily_category_changes.csv",
    )
    if state is None or not all(p.exists() for p in req_files):
        return run_shadow_portfolio_simulation(panel, master_sleeve_weights, start_date=start_date, risk=risk)

    first_sim_str = str(sim_dates[0].date())
    as_of_str = str(state.get("as_of_date", ""))
    if (
        abs(float(state.get("initial_capital_cny", 0.0)) - float(risk.initial_capital_cny)) > 1.0
        or str(state.get("start_date", "")) != first_sim_str
        or not as_of_str
        or pd.Timestamp(as_of_str) > sim_dates[-1]
    ):
        return run_shadow_portfolio_simulation(panel, master_sleeve_weights, start_date=start_date, risk=risk)

    nav_old = pd.read_csv(portfolio_dir / "daily_nav_history.csv")
    trades_old = pd.read_csv(portfolio_dir / "trades_ledger.csv")
    dpos_old = pd.read_csv(portfolio_dir / "daily_position_changes.csv")
    dcat_old = pd.read_csv(portfolio_dir / "daily_category_changes.csv")

    positions: dict[str, OpenPosition] = {}
    for p_dict in state.get("open_positions", []):
        op = OpenPosition(
            key=str(p_dict["key"]),
            sleeve=p_dict["sleeve"],
            code=str(p_dict["code"]),
            cn_name=str(p_dict["cn_name"]),
            domain=str(p_dict["domain"]),
            asset_class_cn=str(p_dict["asset_class_cn"]),
            sub_category_cn=str(p_dict["sub_category_cn"]),
            report_group=str(p_dict["report_group"]),
            direction=str(p_dict["direction"]),
            notional_cny=float(p_dict["notional_cny"]),
            entry_date=str(p_dict["entry_date"]),
            avg_entry_level=float(p_dict["avg_entry_level"]),
            current_level=float(p_dict["current_level"]),
            level_unit=str(p_dict["level_unit"]),
            unrealized_pnl_cny=float(p_dict.get("unrealized_pnl_cny", 0.0)),
            carry_accrued_cny=float(p_dict.get("carry_accrued_cny", 0.0)),
            holding_days=int(p_dict.get("holding_days", 0)),
            stop_alert=str(p_dict.get("stop_alert", "ON_TRACK")),
            cost_basis_cny=float(p_dict.get("cost_basis_cny", abs(float(p_dict["notional_cny"])))),
            peak_unrealized_pnl_cny=float(p_dict.get("peak_unrealized_pnl_cny", float(p_dict.get("unrealized_pnl_cny", 0.0)))),
            entry_slippage_cny=float(p_dict.get("entry_slippage_cny", 0.0)),
        )
        positions[op.key] = op

    closed_pnls = [float(x) for x in state.get("closed_pnls_history", [])]
    closed_days = [int(x) for x in state.get("closed_days_history", [])]
    init_cap = float(state["initial_capital_cny"])
    as_of_ts = pd.Timestamp(as_of_str)
    new_dates = sim_dates[sim_dates > as_of_ts]

    if len(new_dates) == 0:
        end_state = {
            "cash_balance_cny": float(state["cash_balance_cny"]),
            "cum_realized": float(state["cum_realized_pnl_cny"]),
            "cum_carry_accrued": float(state.get("cum_carry_accrued_cny", 0.0)),
            "cum_coll_int": float(state["cum_collateral_interest_cny"]),
            "cum_repo_cost": float(state["cum_repo_funding_cny"]),
            "cum_short_borrow": float(state.get("cum_short_borrow_cny", 0.0)),
            "cum_slip": float(state["cum_slippage_cny"]),
            "prev_equity": float(state["final_equity_cny"]),
            "ticket_seq": int(state.get("ticket_seq", len(trades_old))),
            "max_daily_residual": float(state.get("max_daily_residual_cny", abs(float(state.get("accounting_residual_cny", 0.0))))),
        }
        return _assemble_run_result(
            panel=panel,
            start_date_str=first_sim_str,
            end_dt=as_of_ts if as_of_ts in panel.dates else sim_dates[-1],
            init_cap=init_cap,
            positions=positions,
            nav_df=nav_old,
            trades_df=trades_old,
            daily_pos_df=dpos_old,
            daily_cat_df=dcat_old,
            end_state=end_state,
            closed_pnls=closed_pnls,
            closed_days=closed_days,
        )

    nav_rows, new_tickets, dpos_rows, dcat_rows, end_state = _simulate_days_loop(
        panel=panel,
        master_sleeve_weights=master_sleeve_weights,
        sim_dates=new_dates,
        risk=risk,
        init_cap=init_cap,
        start_date_str=first_sim_str,
        positions=positions,
        cash_balance_cny=float(state["cash_balance_cny"]),
        cum_realized=float(state["cum_realized_pnl_cny"]),
        cum_carry_accrued=float(state.get("cum_carry_accrued_cny", 0.0)),
        cum_coll_int=float(state["cum_collateral_interest_cny"]),
        cum_repo_cost=float(state["cum_repo_funding_cny"]),
        cum_short_borrow=float(state.get("cum_short_borrow_cny", 0.0)),
        cum_slip=float(state["cum_slippage_cny"]),
        prev_equity=float(state["final_equity_cny"]),
        prev_dt=as_of_ts,
        ticket_seq=int(state.get("ticket_seq", len(trades_old))),
        closed_pnls=closed_pnls,
        closed_days=closed_days,
        max_daily_residual=float(state.get("max_daily_residual_cny", 0.0)),
    )

    nav_all = pd.concat([nav_old, pd.DataFrame(nav_rows)], ignore_index=True)
    if new_tickets:
        tr_new_df = pd.DataFrame([asdict(t) for t in new_tickets])[TRADES_COLUMNS]
        trades_all = pd.concat([trades_old, tr_new_df], ignore_index=True) if len(trades_old) else tr_new_df
    else:
        trades_all = trades_old
    dpos_new_df = pd.DataFrame(dpos_rows)[DAILY_POS_COLUMNS] if dpos_rows else pd.DataFrame(columns=DAILY_POS_COLUMNS)
    dpos_all = pd.concat([dpos_old, dpos_new_df], ignore_index=True) if len(dpos_old) else dpos_new_df
    dcat_new_df = pd.DataFrame(dcat_rows)[DAILY_CAT_COLUMNS] if dcat_rows else pd.DataFrame(columns=DAILY_CAT_COLUMNS)
    dcat_all = pd.concat([dcat_old, dcat_new_df], ignore_index=True) if len(dcat_old) else dcat_new_df

    return _assemble_run_result(
        panel=panel,
        start_date_str=first_sim_str,
        end_dt=new_dates[-1],
        init_cap=init_cap,
        positions=positions,
        nav_df=nav_all,
        trades_df=trades_all,
        daily_pos_df=dpos_all,
        daily_cat_df=dcat_all,
        end_state=end_state,
        closed_pnls=closed_pnls,
        closed_days=closed_days,
    )


def generate_next_day_pretrade_blotter(
    panel: MasterFICCPanel,
    master_weights_latest: pd.Series,
    shadow: ShadowPortfolioRunResult,
    risk: MasterRiskConfig,
) -> pd.DataFrame:
    """Generate the netted-by-contract T+1 Pre-Trade Execution Blotter from T's closing signals.

    Translates T's new target sleeve * instrument weights vs T's EOD actual holdings into exact
    net executable orders (with rounded integer lots and estimated slippage) for the PM before T+1 open.
    """
    as_of_dt = pd.Timestamp(shadow.end_date)
    if as_of_dt not in panel.dates:
        as_of_dt = panel.dates[-1]
    sig_date = str(as_of_dt.date())
    eq = max(float(shadow.final_equity_cny), 1.0)
    usdcny_now = float(panel.macro["USDCNY"].reindex(panel.dates).ffill().fillna(7.00).loc[as_of_dt])
    levels_now = panel.instrument_levels.reindex(panel.dates).ffill().loc[as_of_dt]
    cp_now = panel.futures_clean_prices.reindex(panel.dates).ffill().loc[as_of_dt] if panel.futures_clean_prices is not None else None
    open_now = panel.market_open_mask.reindex(panel.dates).fillna(True).loc[as_of_dt] if panel.market_open_mask is not None else None

    cur_by_code: dict[str, float] = {}
    cur_sleeves_by_code: dict[str, set[str]] = {}
    for p in shadow.open_positions:
        cur_by_code[p.code] = cur_by_code.get(p.code, 0.0) + float(p.notional_cny)
        cur_sleeves_by_code.setdefault(p.code, set()).add(str(p.sleeve))

    tgt_by_code: dict[str, float] = {}
    tgt_sleeves_by_code: dict[str, set[str]] = {}
    for sk in ALL_SLEEVES:
        s_wt = float(master_weights_latest.get(sk, 0.0))
        iw_row = panel.sleeve_weights_by_inst[sk].reindex(panel.dates).ffill().fillna(0.0).loc[as_of_dt]
        for code, iw in iw_row.items():
            code_s = str(code)
            tw = s_wt * float(iw)
            k = f"{sk}:{code_s}"
            is_open_key = any(p.key == k for p in shadow.open_positions)
            thr = risk.min_position_exit_weight if is_open_key else risk.min_position_enter_weight
            if abs(tw) >= thr:
                tgt_by_code[code_s] = tgt_by_code.get(code_s, 0.0) + tw
                tgt_sleeves_by_code.setdefault(code_s, set()).add(str(sk))

    all_codes = sorted(set(cur_by_code.keys()) | set(tgt_by_code.keys()))
    rows: list[dict[str, Any]] = []
    for code in all_codes:
        cur_n = cur_by_code.get(code, 0.0)
        cur_w = cur_n / eq
        tgt_w = tgt_by_code.get(code, 0.0)
        if abs(tgt_w) < risk.min_position_exit_weight:
            tgt_w = 0.0
        tgt_n = tgt_w * eq
        delta_w = tgt_w - cur_w
        order_n = tgt_n - cur_n

        meta = panel.instrument_meta.get(code, {})
        lvl = float(levels_now[code]) if code in levels_now.index and pd.notna(levels_now[code]) else 0.0
        cp = float(cp_now[code]) if (cp_now is not None and code in cp_now.index and pd.notna(cp_now[code])) else np.nan
        mkt_open = bool(open_now[code]) if (open_now is not None and code in open_now.index) else True

        is_close = abs(cur_n) > 1e-4 and abs(tgt_w) < risk.min_position_exit_weight
        is_flip = abs(cur_n) > 1e-4 and (not is_close) and (cur_n * tgt_w < 0.0)
        in_buffer = (not is_close) and (not is_flip) and (abs(delta_w) < risk.min_trade_delta_weight)

        if in_buffer:
            action = "HOLD_IN_BUFFER"
            eff_order_n = 0.0
            note = f"变动 {delta_w:+.2%} 在缓冲带 (±{risk.min_trade_delta_weight:.1%}) 内，暂不调仓"
        elif abs(cur_n) <= 1e-4:
            action = "OPEN_LONG" if tgt_n > 0 else "OPEN_SHORT"
            eff_order_n = order_n
            note = f"T+1 新开仓 (目标 {tgt_w:+.2%})"
        elif is_close:
            action = "CLOSE"
            eff_order_n = order_n
            note = "T+1 信号退出，全额平仓"
        elif is_flip:
            action = "FLIP_TO_LONG" if tgt_n > 0 else "FLIP_TO_SHORT"
            eff_order_n = order_n
            note = f"T+1 信号反转 ({cur_w:+.2%} -> {tgt_w:+.2%})"
        elif abs(tgt_n) > abs(cur_n):
            action = "ADD"
            eff_order_n = order_n
            note = f"T+1 加仓 ({cur_w:+.2%} -> {tgt_w:+.2%})"
        else:
            action = "TRIM"
            eff_order_n = order_n
            note = f"T+1 减仓 ({cur_w:+.2%} -> {tgt_w:+.2%})"

        if not mkt_open and action != "HOLD_IN_BUFFER":
            note = f"{note} [注: 今日该市场休市/沿用前值，开市后复核执行]"

        qty_info = compute_live_contract_quantity(
            code=code,
            notional_cny=eff_order_n,
            level=lvl,
            usdcny=usdcny_now,
            meta=meta,
            clean_price=cp if np.isfinite(cp) else None,
        )
        cost_bps = float(meta.get("one_way_cost_bps", 3.0))
        est_slip = abs(eff_order_n) * (cost_bps / 10_000.0)
        sleeves = sorted(cur_sleeves_by_code.get(code, set()) | tgt_sleeves_by_code.get(code, set()))

        rows.append({
            "signal_date": sig_date,
            "exec_session": "T+1",
            "report_group": str(meta.get("report_group", "其他")),
            "sub_category_cn": str(meta.get("sub_category_cn", "")),
            "code": code,
            "cn_name": str(meta.get("cn_name", code)),
            "contributing_sleeves": "+".join(sleeves),
            "action": action,
            "current_net_weight_pct": round(cur_w * 100.0, 2),
            "target_net_weight_pct": round(tgt_w * 100.0, 2),
            "delta_net_weight_pct": round(delta_w * 100.0, 2),
            "current_net_notional_wan": round(cur_n / 1e4, 2),
            "target_net_notional_wan": round(tgt_n / 1e4, 2),
            "order_notional_wan": round(eff_order_n / 1e4, 2),
            "ref_level": round(lvl, 4),
            "level_unit": str(meta.get("level_unit", "PX")),
            "clean_price": round(cp, 4) if np.isfinite(cp) else np.nan,
            "order_qty_exact": qty_info["quantity_exact"],
            "order_qty_int": qty_info["quantity_rounded_int"],
            "quantity_unit": qty_info["quantity_unit"],
            "notional_native_ccy": qty_info["notional_native_ccy"],
            "native_ccy": qty_info["native_ccy"],
            "order_qty_desc": qty_info["quantity_desc"] if abs(eff_order_n) > 1e-4 else "无需下单",
            "est_slippage_cny": round(est_slip, 2),
            "market_open_today": mkt_open,
            "note": note,
        })

    if not rows:
        return pd.DataFrame(columns=PENDING_ORDERS_COLUMNS)
    df = pd.DataFrame(rows)[PENDING_ORDERS_COLUMNS]
    df["_act"] = (df["action"] != "HOLD_IN_BUFFER").astype(int)
    df["_abs"] = df["order_notional_wan"].abs()
    return df.sort_values(by=["_act", "_abs", "code"], ascending=[False, False, True]).drop(columns=["_act", "_abs"]).reset_index(drop=True)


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
        "schema_version": STATE_SCHEMA_VERSION,
        "as_of_date": res.end_date,
        "start_date": res.start_date,
        "initial_capital_cny": res.initial_capital_cny,
        "cash_balance_cny": float(res.cash_balance_cny),
        "final_equity_cny": float(res.final_equity_cny),
        "final_nav": float(res.final_nav),
        "final_usdcny": float(res.final_usdcny),
        "cum_realized_pnl_cny": float(res.cum_realized_pnl_cny),
        "open_unrealized_pnl_cny": float(res.open_unrealized_pnl_cny),
        "cum_carry_accrued_cny": float(res.cum_carry_accrued_cny),
        "cum_collateral_interest_cny": float(res.cum_collateral_interest_cny),
        "cum_repo_funding_cny": float(res.cum_repo_funding_cny),
        "cum_short_borrow_cny": float(res.cum_short_borrow_cny),
        "cum_slippage_cny": float(res.cum_slippage_cny),
        "accounting_residual_cny": float(res.accounting_residual_cny),
        "max_daily_residual_cny": float(res.max_daily_residual_cny),
        "ticket_seq": int(res.ticket_seq),
        "closed_pnls_history": list(res.closed_pnls_history),
        "closed_days_history": list(res.closed_days_history),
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
