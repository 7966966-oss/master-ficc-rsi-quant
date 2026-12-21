"""Comprehensive tests for 6-Sleeve Master FICC (incl. US Treasury), Real-Data Pricing, RSI Evolution & Shadow OMS."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import (
    ALL_SLEEVES,
    FX_USD_SIGN,
    MasterAntiCheatConfig,
    MasterRSIConfig,
    MasterRiskConfig,
    MasterSplitConfig,
    MasterSystemConfig,
)
from src.cli import build_parser, main as cli_main
from src.data.bridge import (
    classify_instrument_taxonomy,
    generate_synthetic_master_panel,
    translate_global_returns_to_cny,
)
from src.engine.allocator_backtester import (
    CompiledMetaAllocator,
    MetaAllocatorSpec,
    enforce_master_sleeve_constraints,
    evaluate_meta_allocator_for_rsi,
    simulate_master_ficc_portfolio,
)
from src.engine.auditor import audit_source_code, audit_zero_lookahead
from src.portfolio.risk_engine import compare_real_vs_shadow, compute_unified_ficc_risk
from src.portfolio.shadow_oms import (
    POSITIONS_COLUMNS,
    compute_live_contract_quantity,
    compute_margin_and_funding,
    generate_next_day_pretrade_blotter,
    persist_shadow_portfolio,
    run_shadow_portfolio_simulation,
    step_shadow_portfolio_incremental,
)
from src.portfolio.signal_inspector import inspect_daily_independent_signals
from src.reporting.master_reports import (
    generate_master_daily_brief,
    generate_master_rsi_report,
    generate_real_vs_shadow_report,
    generate_shadow_portfolio_report,
)
from src.rsi.meta_rsi import MasterMetaRSI, get_seed_meta_allocators
from src.us_treasury.loader import build_ust_market_panel, load_us_treasury_curve
from src.us_treasury.pricing import compute_ust_return_components
from src.us_treasury.instruments import UST_META_BY_CODE
from src.us_treasury.rsi_engine import (
    CompiledUSTStrategy,
    USTStrategySpec,
    _ust_dv01_neutral_steepener,
    get_seed_ust_strategies,
    run_us_treasury_rsi,
)


@pytest.fixture(scope="module")
def synth_panel():
    splits = MasterSplitConfig(
        start_date="2018-01-02",
        dev_end="2022-12-30",
        wf_end="2024-12-31",
        shadow_start="2025-01-01",
        holdout_end="2026-06-30",
    )
    return generate_synthetic_master_panel(splits, seed=123)


def test_us_treasury_pricing_and_l1_rsi_zero_lookahead(synth_panel, tmp_path: Path):
    ust_df = pd.DataFrame({
        "US_3M": synth_panel.macro["US_3M"],
        "UST_2Y": synth_panel.instrument_levels["UST_2Y"],
        "UST_5Y": synth_panel.instrument_levels["UST_5Y"],
        "UST_10Y": synth_panel.instrument_levels["UST_10Y"],
        "UST_30Y": synth_panel.instrument_levels["UST_30Y"],
    }, index=synth_panel.dates)
    ust_panel = build_ust_market_panel(ust_df, external_macro=synth_panel.macro, source="synth_ust")
    comp = compute_ust_return_components(ust_panel)
    assert comp.gross_excess_return.shape == (len(synth_panel.dates), 4)
    assert comp.gross_excess_return.isna().sum().sum() == 0
    # Row 0 must be strictly zero (no Bar-0 leak) and unsigned roll_drag must be <= 0
    assert (comp.gross_excess_return.iloc[0].abs() < 1e-12).all()
    assert (comp.roll_drag <= 1e-12).all().all()

    # Exact DV01 neutrality check for curve steepener primitive
    st_w = _ust_dv01_neutral_steepener()
    net_dv01 = sum(float(st_w[c]) * UST_META_BY_CODE[c].mod_duration for c in st_w.index)
    assert abs(net_dv01) < 1e-9

    # All 4 seed US Treasury strategies must pass AST & prefix-truncation zero-lookahead
    vis = ust_panel.slice_dates("2018-01-02", "2024-12-31")
    for sp in get_seed_ust_strategies():
        assert audit_source_code(sp.code).passed
        dyn = audit_zero_lookahead(CompiledUSTStrategy(sp).generate_weights, vis, probe_count=3)
        assert dyn.passed, f"UST seed {sp.strategy_id} failed zero-lookahead: {dyn.violations}"

    splits = MasterSplitConfig(
        start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30"
    )
    champ, w_clean, r1, r2 = run_us_treasury_rsi(
        ust_panel, splits, MasterAntiCheatConfig(), tmp_path / "mem", generations=1, candidates_per_gen=2, seed=11
    )
    assert champ is not None
    assert w_clean.shape == (len(synth_panel.dates), 4)
    assert len(r1) == len(r2) == len(synth_panel.dates)


def test_cny_fx_translation_invariance_and_unsigned_roll_drag():
    dates = pd.bdate_range("2025-01-02", periods=5)
    # SHFE_AU flat 0% in CNY while USDCNY jumps +5% on day 2
    g_prices = pd.DataFrame({
        "SHFE_AU": [800.0, 800.0, 800.0, 800.0, 800.0],
        "SHFE_AG": [10000.0, 10000.0, 10000.0, 10000.0, 10000.0],
        "XAU_USD": [3000.0, 3000.0, 3030.0, 3030.0, 3030.0],   # +1% on day 2
        "USDCNY":  [7.00, 7.00, 7.35, 7.35, 7.35],             # +5% on day 2
        "USDCNH":  [7.01, 7.01, 7.3605, 7.3605, 7.3605],       # +5% on day 2
        "USDJPY":  [150.0, 150.0, 157.5, 157.5, 157.5],        # +5% quote move => USD return = 1 - 150/157.5 = +4.7619%
        "EURUSD":  [1.10, 1.10, 1.122, 1.122, 1.122],          # +2% on day 2
    }, index=dates)
    spot_ret = g_prices.pct_change().fillna(0.0)
    e = spot_ret["USDCNY"]
    g_carry = pd.DataFrame(0.0, index=dates, columns=g_prices.columns)
    g_roll = pd.DataFrame(-0.0001, index=dates, columns=g_prices.columns)
    g_meta = {
        "SHFE_AU": {"domain": "gold"},
        "SHFE_AG": {"domain": "silver"},
        "XAU_USD": {"domain": "gold"},
        "USDCNY":  {"domain": "fx"},
        "USDCNH":  {"domain": "fx"},
        "USDJPY":  {"domain": "fx"},
        "EURUSD":  {"domain": "fx"},
    }
    ret_cny, car_cny, roll_drag = translate_global_returns_to_cny(spot_ret, g_carry, g_roll, e, g_meta)
    # Onshore SHFE_AU & SHFE_AG MUST have 0.0% CNY return even when USDCNY jumps +5%!
    assert abs(float(ret_cny.loc[dates[2], "SHFE_AU"])) < 1e-12
    assert abs(float(ret_cny.loc[dates[2], "SHFE_AG"])) < 1e-12
    # USDCNY must be pure +5.0% (NOT 1.05^2 - 1 = +10.25%!)
    assert abs(float(ret_cny.loc[dates[2], "USDCNY"]) - 0.05) < 1e-12
    # USDJPY exact USD return (1 - 150/157.5) translated by (1 + 0.05) = +0.05
    expected_jpy = (1.0 - 150.0 / 157.5) * 1.05
    assert abs(float(ret_cny.loc[dates[2], "USDJPY"]) - expected_jpy) < 1e-10
    # XAU_USD (+1% USD) translated by (1 + 0.05) = +1.05%
    assert abs(float(ret_cny.loc[dates[2], "XAU_USD"]) - 0.0105) < 1e-10
    # Roll drag strictly <= 0
    assert (roll_drag <= 1e-12).all().all()


def test_seed_meta_allocators_pass_ast_and_zero_lookahead(synth_panel):
    visible = synth_panel.slice_dates("2018-01-02", "2024-12-31")
    for spec in get_seed_meta_allocators():
        ast_res = audit_source_code(spec.code)
        assert ast_res.passed, f"{spec.allocator_id} failed AST: {ast_res.violations}"
        compiled = CompiledMetaAllocator(spec)
        dyn_res = audit_zero_lookahead(compiled.generate_weights, visible, probe_count=3)
        assert dyn_res.passed, f"{spec.allocator_id} failed lookahead: {dyn_res.violations}"


def test_ast_sandbox_enforced_before_exec_and_dunder_escape_blocked(synth_panel):
    # Negative diff / pct_change / bfill / dunder escapes must all be rejected by AST audit
    bad_snippets = [
        "def allocate_sleeves(panel, params):\n    return panel.sleeve_returns_cny.diff(-1)\n",
        "def allocate_sleeves(panel, params):\n    return panel.sleeve_returns_cny.pct_change(-2)\n",
        "def allocate_sleeves(panel, params):\n    return panel.sleeve_returns_cny.fillna(method='bfill')\n",
        "def allocate_sleeves(panel, params):\n    x = ().__class__.__base__.__subclasses__()\n    return panel.sleeve_returns_cny\n",
    ]
    for code in bad_snippets:
        assert not audit_source_code(code).passed, f"AST failed to reject: {code}"

    # Verify CompiledMetaAllocator & CompiledUSTStrategy reject BEFORE exec (side effect never executes!)
    side_effect_code = "raise RuntimeError('EXEC_SHOULD_NEVER_RUN')\ndef allocate_sleeves(panel, params):\n    return panel.sleeve_returns_cny.shift(-1)\n"
    with pytest.raises(ValueError, match="AST"):
        CompiledMetaAllocator(
            MetaAllocatorSpec(allocator_id="evil_meta", name="Evil", family="risk_parity", hypothesis="x", code=side_effect_code)
        )
    with pytest.raises(ValueError, match="AST"):
        CompiledUSTStrategy(
            USTStrategySpec(strategy_id="evil_ust", name="Evil", family="ust_trend", hypothesis="x", code=side_effect_code)
        )

    # Prefix truncation fails closed on panels < 120 rows
    tiny = synth_panel.slice_prefix(60)
    spec = get_seed_meta_allocators()[0]
    dyn_tiny = audit_zero_lookahead(CompiledMetaAllocator(spec).generate_weights, tiny, probe_count=3)
    assert not dyn_tiny.passed


def test_disguised_lookahead_caught_by_prefix_truncation(synth_panel):
    visible = synth_panel.slice_dates("2018-01-02", "2024-12-31")
    cheater = MetaAllocatorSpec(
        allocator_id="cheater_global_mean",
        name="Cheater",
        family="risk_parity",
        hypothesis="Leak full-sample mean",
        code='''
def allocate_sleeves(panel, params):
    r = panel.sleeve_returns_cny
    future_mu = r.mean(axis=0)
    scores = (future_mu - future_mu.min() + 0.01)
    w_row = scores / scores.sum()
    return pd.DataFrame([w_row.values] * len(panel.dates), index=panel.dates, columns=r.columns)
''',
    )
    compiled = CompiledMetaAllocator(cheater)
    dyn_res = audit_zero_lookahead(compiled.generate_weights, visible, probe_count=3)
    assert not dyn_res.passed


def test_box_simplex_projection_preserves_bounds_and_sum():
    dates = pd.bdate_range("2024-01-02", periods=5)
    raw = pd.DataFrame({
        "cn_bond_pm": [0.90, 0.01, 0.65, 2.00, 0.00],
        "cn_bond_rv": [0.90, 0.01, 0.65, 2.00, 0.00],
        "us_treasury": [0.90, 0.01, 0.65, 2.00, 0.00],
        "gold":        [0.01, 0.01, 0.65, 0.01, 0.00],
        "silver":      [0.01, 0.01, 0.65, 0.01, 0.00],
        "fx":          [0.01, 0.01, 0.65, 0.01, 0.00],
    }, index=dates)
    risk = MasterRiskConfig(min_sleeve_weight=0.05, max_sleeve_weight=0.65, max_total_sleeve_weight=1.90)
    clean = enforce_master_sleeve_constraints(raw, risk)
    assert (clean >= 0.05 - 1e-9).all().all()
    assert (clean <= 0.65 + 1e-9).all().all()
    assert (clean.sum(axis=1) <= 1.90 + 1e-9).all()


def test_unknown_taxonomy_fails_closed():
    with pytest.raises(ValueError, match="Unknown FICC instrument taxonomy"):
        classify_instrument_taxonomy("BTC_PERP", "crypto", "spot", False)


def test_holdout_physical_isolation_zero_leakage(synth_panel):
    splits = MasterSplitConfig(
        start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30"
    )
    risk = MasterRiskConfig()
    ac = MasterAntiCheatConfig()
    spec = get_seed_meta_allocators()[0]
    compiled = CompiledMetaAllocator(spec)

    res_orig = evaluate_meta_allocator_for_rsi(compiled, synth_panel, splits, risk, ac, n_trials_so_far=1, source_code=spec.code)

    mutated = copy.deepcopy(synth_panel)
    mask = mutated.dates >= pd.Timestamp("2025-01-01")
    mutated.sleeve_returns_cny.loc[mask] = -0.14
    mutated.sleeve_returns_2x_cny.loc[mask] = -0.14
    mutated.macro.loc[mask, "VIX"] = 95.0
    mutated.macro.loc[mask, "DR007"] = 12.0

    res_mut = evaluate_meta_allocator_for_rsi(compiled, mutated, splits, risk, ac, n_trials_so_far=1, source_code=spec.code)
    assert res_orig.passed_audit and res_mut.passed_audit
    assert abs(res_orig.fitness_score - res_mut.fitness_score) < 1e-12
    assert abs(res_orig.wf_metrics.sharpe - res_mut.wf_metrics.sharpe) < 1e-12


def test_shadow_oms_categorized_holdings_daily_changes_and_accounting(synth_panel, tmp_path: Path):
    risk = MasterRiskConfig(initial_capital_cny=100_000_000.0, min_trade_delta_weight=0.005)
    sw = pd.DataFrame(1.0 / len(ALL_SLEEVES), index=synth_panel.dates, columns=list(ALL_SLEEVES))
    sim_idx = synth_panel.dates[synth_panel.dates >= pd.Timestamp("2025-01-01")]
    sw.loc[sim_idx[20:40], "gold"] = 0.45
    sw.loc[sim_idx[40:60], "gold"] = 0.15
    sw.loc[sim_idx[60:80], "gold"] = 0.0
    sw.loc[sim_idx[80:], "gold"] = 0.30

    panel_flip = copy.deepcopy(synth_panel)
    panel_flip.sleeve_weights_by_inst["fx"].loc[sim_idx[30:70], "USDCNY"] = -0.50

    res = run_shadow_portfolio_simulation(panel_flip, sw, start_date="2025-01-01", risk=risk)
    assert abs(res.accounting_residual_cny) < 1e-4, f"Independent BS-Flow residual too large: {res.accounting_residual_cny}"
    assert res.max_daily_residual_cny < 1e-4
    assert res.final_equity_cny > 0.0

    actions = set(res.trades_df["action"].unique())
    assert {"OPEN_LONG", "ADD", "TRIM", "CLOSE"}.issubset(actions)
    assert "FLIP_TO_SHORT" in actions or "FLIP_TO_LONG" in actions
    assert "quantity_rounded_int" in res.trades_df.columns

    # Verify categorized holdings summary (incl. Bond CN + US Treasury subtotal!)
    cat_names = set(res.category_summary_df["category_name"])
    assert "债券-中债" in cat_names
    assert "债券-美债" in cat_names
    assert "债券大类小计 (中债+美债)" in cat_names
    assert "全组合总计 (All FICC)" in cat_names
    cn_w = float(res.category_summary_df.loc[res.category_summary_df["category_name"] == "债券-中债", "net_weight_pct"].iloc[0])
    us_w = float(res.category_summary_df.loc[res.category_summary_df["category_name"] == "债券-美债", "net_weight_pct"].iloc[0])
    tot_b_w = float(res.category_summary_df.loc[res.category_summary_df["category_name"] == "债券大类小计 (中债+美债)", "net_weight_pct"].iloc[0])
    assert abs((cn_w + us_w) - tot_b_w) <= 0.05

    # Verify daily category changes include Financing & Total reconciliation rows summing to exact NAV change
    assert len(res.daily_position_changes_df) > len(sim_idx)
    assert res.daily_category_changes_df["date"].nunique() == len(sim_idx)
    cat_groups = set(res.daily_category_changes_df["report_group"])
    assert "债券大类合计 (中债+美债)" in cat_groups
    assert "资金与融资净损益 (DR007-R007)" in cat_groups
    assert "全组合合计 (含资金融资)" in cat_groups
    last_tot_pnl_wan = float(
        res.daily_category_changes_df[
            (res.daily_category_changes_df["date"] == res.end_date)
            & (res.daily_category_changes_df["report_group"] == "全组合合计 (含资金融资)")
        ]["net_daily_pnl_wan"].iloc[0]
    )
    nav_last_pnl_wan = float(res.nav_history["daily_pnl_cny"].iloc[-1]) / 1e4
    assert abs(last_tot_pnl_wan - nav_last_pnl_wan) < 0.02

    # Persist all 7 ledger files cleanly
    saved = persist_shadow_portfolio(res, tmp_path / "portfolio")
    assert set(saved.keys()) == {
        "nav", "trades", "positions", "category_summary", "daily_position_changes", "daily_category_changes", "state"
    }
    for p in saved.values():
        assert p.exists() and p.stat().st_size > 10

    # 6-sleeve Risk Engine verification (holdings-based VaR, shared margin, 6 stress scenarios)
    snap = compute_unified_ficc_risk(panel_flip, res, sw.iloc[-1], risk)
    assert snap.var95_daily_pct >= 0.0
    assert snap.var99_daily_pct >= snap.var95_daily_pct - 1e-9
    assert abs(snap.total_bond_dv01_wan_per_bp - (snap.bond_dv01_wan_per_bp + snap.ust_dv01_wan_per_bp)) < 1e-6
    assert abs(snap.ust_dv01_wan_per_bp) > 0.0
    assert len(snap.stress_scenarios) == 6
    assert snap.sleeve_corr_matrix.shape == (6, 6)
    assert abs(sum(snap.sleeve_risk_contrib_pct.values()) - 100.0) < 1.0
    # Shared margin helper matches nav_history EOD margin identically!
    expected_margin_pct = (float(res.nav_history["margin_used_cny"].iloc[-1]) / res.final_equity_cny) * 100.0
    assert abs(snap.margin_utilization_pct - expected_margin_pct) < 0.02


def test_live_contract_lot_sizing_fx_usd_sign_closed_market_and_incremental_step(synth_panel, tmp_path: Path):
    # 1. Exact dynamic lot sizing across physical multipliers
    q_au = compute_live_contract_quantity("SHFE_AU", 8_000_000.0, level=800.0, usdcny=7.0)
    assert abs(q_au["quantity_exact"] - 10.0) < 1e-6 and q_au["quantity_rounded_int"] == 10
    q_ag = compute_live_contract_quantity("SHFE_AG", 1_500_000.0, level=10_000.0, usdcny=7.0)
    assert abs(q_ag["quantity_exact"] - 10.0) < 1e-6 and q_ag["quantity_rounded_int"] == 10
    q_xau = compute_live_contract_quantity("XAU_USD", 2_660_000.0, level=3800.0, usdcny=7.0)
    assert abs(q_xau["quantity_exact"] - 1.0) < 1e-6 and q_xau["quantity_rounded_int"] == 1
    q_eur = compute_live_contract_quantity("EURUSD", 7_700_000.0, level=1.10, usdcny=7.0)
    assert abs(q_eur["quantity_exact"] - 1.0) < 1e-6 and q_eur["native_ccy"] == "EUR"

    # 2. Closed-market freeze & unsigned negative roll drag on SHORT futures
    risk = MasterRiskConfig(initial_capital_cny=100_000_000.0, min_trade_delta_weight=0.005)
    p_mod = copy.deepcopy(synth_panel)
    sim_idx = p_mod.dates[p_mod.dates >= pd.Timestamp("2025-01-01")]
    # Put 100% short SHFE_AU with 0 spot return and -1bp daily roll drag
    sw_only_gold = pd.DataFrame(0.0, index=p_mod.dates, columns=list(ALL_SLEEVES))
    sw_only_gold["gold"] = 0.50
    p_mod.sleeve_weights_by_inst["gold"][:] = 0.0
    p_mod.sleeve_weights_by_inst["gold"]["SHFE_AU"] = -1.0
    p_mod.instrument_returns_cny.loc[sim_idx, "SHFE_AU"] = 0.0
    p_mod.instrument_roll_drag = pd.DataFrame(0.0, index=p_mod.dates, columns=p_mod.instrument_returns_cny.columns)
    p_mod.instrument_roll_drag.loc[sim_idx, "SHFE_AU"] = -0.0001
    # Close SHFE_AU on sim_idx[5] -> must have zero MTM/roll and zero trades on that day!
    p_mod.market_open_mask = pd.DataFrame(True, index=p_mod.dates, columns=p_mod.instrument_returns_cny.columns)
    p_mod.market_open_mask.loc[sim_idx[5], "SHFE_AU"] = False

    res_short = run_shadow_portfolio_simulation(p_mod, sw_only_gold, start_date="2025-01-01", risk=risk)
    assert abs(res_short.accounting_residual_cny) < 1e-4
    # Short futures MUST pay negative roll drag (unrealized PnL < 0 when spot return == 0)!
    shfe_pos = [p for p in res_short.open_positions if p.code == "SHFE_AU"][0]
    assert shfe_pos.unrealized_pnl_cny < -1_000.0
    # Futures notional must NOT drift/pyramid with short losses!
    assert abs(shfe_pos.notional_cny - (-50_000_000.0)) < 1.0
    # Closed-market day sim_idx[5] has exact 0 MTM/roll on SHFE_AU
    d5_str = str(sim_idx[5].date())
    d5_row = res_short.daily_position_changes_df[
        (res_short.daily_position_changes_df["date"] == d5_str)
        & (res_short.daily_position_changes_df["code"] == "SHFE_AU")
    ].iloc[0]
    assert abs(float(d5_row["daily_mtm_pnl_wan"])) < 1e-9
    assert d5_row["action"] == "HOLD"

    # 3. FX Net USD Sign cancellation (Long EURUSD + Long USDJPY equal notional => Net USD = 0!)
    sw_fx = pd.DataFrame(0.0, index=p_mod.dates, columns=list(ALL_SLEEVES))
    sw_fx["fx"] = 0.20
    p_fx = copy.deepcopy(synth_panel)
    p_fx.sleeve_weights_by_inst["fx"][:] = 0.0
    p_fx.sleeve_weights_by_inst["fx"]["EURUSD"] = 0.50
    p_fx.sleeve_weights_by_inst["fx"]["USDJPY"] = 0.50
    res_fx = run_shadow_portfolio_simulation(p_fx, sw_fx, start_date="2025-01-01", risk=risk)
    fx_row = res_fx.category_summary_df[res_fx.category_summary_df["category_name"] == "外汇"].iloc[0]
    assert abs(float(fx_row["net_weight_pct"])) < 0.1
    assert float(fx_row["gross_weight_pct"]) > 15.0
    snap_fx = compute_unified_ficc_risk(p_fx, res_fx, sw_fx.iloc[-1], risk)
    assert abs(snap_fx.fx_net_usd_delta_wan_per_1pct) < 0.05

    # 4. Empty open_positions preserves valid POSITIONS_COLUMNS & zero holdings VaR
    sw_zero = pd.DataFrame(0.0, index=synth_panel.dates, columns=list(ALL_SLEEVES))
    res_flat = run_shadow_portfolio_simulation(synth_panel, sw_zero, start_date="2025-01-01", risk=risk)
    assert list(res_flat.positions_df.columns) == POSITIONS_COLUMNS
    assert len(res_flat.positions_df) == 0
    snap_flat = compute_unified_ficc_risk(synth_panel, res_flat, sw_zero.iloc[-1], risk)
    assert snap_flat.var95_daily_pct == 0.0

    # 5. Incremental daily-step matches full replay & is idempotent when re-run on same date!
    sw_bal = pd.DataFrame(1.0 / len(ALL_SLEEVES), index=synth_panel.dates, columns=list(ALL_SLEEVES))
    mid_date = str(sim_idx[40].date())
    panel_mid = synth_panel.slice_dates(None, mid_date)
    pdir = tmp_path / "inc_portfolio"
    res_mid = step_shadow_portfolio_incremental(pdir, panel_mid, sw_bal.loc[panel_mid.dates], "2025-01-01", risk)
    persist_shadow_portfolio(res_mid, pdir)
    # Idempotent re-run on exact same end_date
    res_idem = step_shadow_portfolio_incremental(pdir, panel_mid, sw_bal.loc[panel_mid.dates], "2025-01-01", risk)
    assert abs(res_idem.final_equity_cny - res_mid.final_equity_cny) < 1e-6
    assert len(res_idem.trades_df) == len(res_mid.trades_df)
    # Advance to full end_date incrementally and compare against fresh full replay
    res_inc_full = step_shadow_portfolio_incremental(pdir, synth_panel, sw_bal, "2025-01-01", risk)
    res_ref_full = run_shadow_portfolio_simulation(synth_panel, sw_bal, "2025-01-01", risk)
    assert abs(res_inc_full.final_equity_cny - res_ref_full.final_equity_cny) < 1.0
    assert len(res_inc_full.nav_history) == len(res_ref_full.nav_history)

    # 6. Pre-trade T+1 blotter emits netted contract orders
    sw_next = sw_bal.iloc[-1].copy()
    sw_next["gold"] = 0.55
    blotter = generate_next_day_pretrade_blotter(synth_panel, sw_next, res_ref_full, risk)
    assert len(blotter) > 0
    assert (blotter["action"] != "HOLD_IN_BUFFER").any()
    assert "order_qty_int" in blotter.columns


def test_compare_real_vs_shadow_and_e2e_rsi_reports(synth_panel, tmp_path: Path):
    splits = MasterSplitConfig(
        start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30"
    )
    cfg = MasterSystemConfig(
        output_dir=tmp_path / "outputs",
        splits=splits,
        risk=MasterRiskConfig(initial_capital_cny=100_000_000.0),
        rsi=MasterRSIConfig(generations=2, candidates_per_gen=2, random_seed=7),
    )
    rsi = MasterMetaRSI(cfg)
    rsi.run(synth_panel)
    gen_after_run1 = rsi.current_generation
    assert gen_after_run1 == 2
    rsi.save(tmp_path / "outputs" / "memory")

    # Monotonic resume: loading and running 1 more generation advances current_generation to 3 without re-seeding
    cfg_more = MasterSystemConfig(
        output_dir=tmp_path / "outputs",
        splits=splits,
        risk=MasterRiskConfig(initial_capital_cny=100_000_000.0),
        rsi=MasterRSIConfig(generations=1, candidates_per_gen=2, random_seed=7),
    )
    reloaded = MasterMetaRSI.load(cfg_more, tmp_path / "outputs" / "memory")
    hist_before = len(reloaded.history)
    reloaded.run(synth_panel)
    assert reloaded.current_generation == 3
    assert len(reloaded.history) > hist_before

    champ = reloaded.champion()
    assert champ is not None

    compiled = CompiledMetaAllocator(champ.spec)
    clean_w = enforce_master_sleeve_constraints(compiled.generate_weights(synth_panel), cfg.risk)
    shadow = run_shadow_portfolio_simulation(synth_panel, clean_w, start_date="2025-01-01", risk=cfg.risk)
    assert abs(shadow.accounting_residual_cny) < 1e-4

    saved = persist_shadow_portfolio(shadow, tmp_path / "outputs" / "portfolio")
    snap = compute_unified_ficc_risk(synth_panel, shadow, clean_w.iloc[-1], cfg.risk)
    blotter = generate_next_day_pretrade_blotter(synth_panel, clean_w.iloc[-1], shadow, cfg.risk)

    sig = inspect_daily_independent_signals(synth_panel, master_weights_latest=clean_w.iloc[-1], shadow_res=shadow, risk=cfg.risk)
    assert len(sig.engine_summary_df) == 6
    assert len(sig.cn_curve_panel_df) == 6
    assert len(sig.us_curve_panel_df) == 4
    assert set(sig.all_signals_df["signal_direction"]).issubset({"做多", "做空", "不操作"})
    assert "portfolio_target_weight_pct" in sig.all_signals_df.columns
    assert "data_freshness" in sig.all_signals_df.columns

    vis = synth_panel.slice_dates(splits.start_date, splits.wf_end)
    wf_tr = simulate_master_ficc_portfolio(compiled.generate_weights(vis), vis, cfg.risk)
    p1 = generate_master_rsi_report(vis, reloaded, wf_tr, "2023-01-01", "2024-12-31", tmp_path / "r1.md", splits=splits)
    p2 = generate_shadow_portfolio_report(synth_panel, champ, shadow, snap, clean_w, cfg.risk, tmp_path / "r2.md", pending_orders_df=blotter)
    p3, p4 = generate_master_daily_brief(
        synth_panel, champ, shadow, snap, clean_w, cfg.risk, tmp_path / "d.md", tmp_path / "l.md", sig_snap=sig, pending_orders_df=blotter
    )
    for p in (p1, p2, p3, p4):
        txt = p.read_text(encoding="utf-8")
        assert len(txt) > 500
        assert "\u00b7" not in txt
    assert "债券-美债" in p2.read_text(encoding="utf-8")
    assert "每日变化明细" in p2.read_text(encoding="utf-8")
    brief_txt = p3.read_text(encoding="utf-8")
    assert "当日各标的独立 RSI 策略信号与利率曲线期限结构调整" in brief_txt
    assert "T+1 实盘盘前净额下单指令单" in brief_txt
    assert brief_txt.index("统一宏观仪表盘") < brief_txt.index("当日各标的独立 RSI 策略信号") < brief_txt.index("模拟参照组合分类持仓汇总")
    assert "当日各大类持仓与盈亏变化" in brief_txt

    # compare_real_vs_shadow with NaN/<=0 cleaning and 3-observation irregular cadence
    real_df = shadow.nav_history[["date", "nav"]].copy()
    real_df["real_nav"] = real_df["nav"] * np.linspace(1.0, 1.02, len(real_df))
    dirty_df = real_df[["date", "real_nav"]].copy()
    dirty_df.iloc[2, 1] = np.nan
    dirty_df.iloc[5, 1] = -0.5
    real_csv = tmp_path / "real.csv"
    dirty_df.to_csv(real_csv, index=False)

    cmp = compare_real_vs_shadow(saved["nav"], real_csv)
    assert cmp["dropped_real_dates"] == 2
    assert cmp["overlap_days"] == len(real_df) - 2
    assert cmp["active_cum_alpha_bps"] > 100.0

    # Irregular 3-point sample (2 intervals) must still compute non-zero annualized TE
    irreg_csv = tmp_path / "real_irreg.csv"
    sub3 = real_df.iloc[[0, 15, 70]][["date", "real_nav"]].copy()
    sub3.iloc[1, 1] *= 1.01
    sub3.to_csv(irreg_csv, index=False)
    cmp_irreg = compare_real_vs_shadow(saved["nav"], irreg_csv)
    assert cmp_irreg["annualized_tracking_error_pct"] > 0.0

    p5 = generate_real_vs_shadow_report(cmp, saved["nav"], real_csv, tmp_path / "cmp.md")
    assert p5.exists() and "\u00b7" not in p5.read_text(encoding="utf-8")

    # CLI end-to-end synthetic run-master -> daily-step + holdout guard
    cli_out = tmp_path / "cli_out"
    rc1 = cli_main([
        "run-master", "--synthetic", "--generations", "1", "--candidates", "2",
        "--ust-generations", "1", "--output-dir", str(cli_out), "--fresh",
    ])
    assert rc1 == 0
    assert (cli_out / "portfolio" / "pending_orders_next_day.csv").exists()
    rc2 = cli_main(["daily-step", "--synthetic", "--output-dir", str(cli_out)])
    assert rc2 == 0

    with pytest.raises(ValueError, match="holdout isolation"):
        cli_main(["daily-step", "--synthetic", "--shadow-start", "2024-06-01", "--output-dir", str(cli_out)])

    parser = build_parser()
    a1 = parser.parse_args(["run-master", "--generations", "3", "--ust-generations", "2", "--evolve-ust", "--fresh"])
    assert a1.command == "run-master" and a1.evolve_ust and a1.fresh
    a2 = parser.parse_args(["daily-step", "--no-refresh-ust", "--rebuild-ledger", "--as-of-date", "2025-12-31"])
    assert a2.command == "daily-step" and a2.rebuild_ledger and a2.as_of_date == "2025-12-31"
    a3 = parser.parse_args(["test-wind"])
    assert a3.command == "test-wind"


def test_us_treasury_loader_triggers_wind_backup_and_preserves_raw_cache(monkeypatch, tmp_path: Path):
    from src.us_treasury import loader as ust_loader
    from src.data import wind_backup

    def _boom(*args, **kwargs):
        raise ConnectionError("Primary simulated outage")

    dates = pd.bdate_range("2026-11-10", "2026-12-04")
    fake_wind = pd.DataFrame({
        "US_3M": 4.30, "UST_2Y": 4.79, "UST_5Y": 4.85, "UST_10Y": 5.01, "UST_30Y": 5.37,
    }, index=dates)

    monkeypatch.setattr(ust_loader, "_fetch_eastmoney_us_curve", _boom)
    monkeypatch.setattr(ust_loader, "_fetch_yahoo_us_curve", _boom)
    monkeypatch.setattr(wind_backup, "fetch_wind_us_treasury_curve", lambda s, e: fake_wind)

    df, src = load_us_treasury_curve("2026-11-10", "2026-12-04", cache_dir=tmp_path, refresh=True)
    assert src == "live_wind_edb_ust_backup"
    assert len(df) == len(dates)
    assert abs(float(df["UST_10Y"].iloc[-1]) - 5.01) < 1e-6

    # Requesting a narrower date window MUST NOT truncate the saved raw cache file!
    df_sub, _ = load_us_treasury_curve("2026-11-25", "2026-12-04", cache_dir=tmp_path, refresh=False)
    assert len(df_sub) < len(dates)
    cached_raw = pd.read_csv(tmp_path / "us_treasury_curve.csv", index_col=0, parse_dates=True)
    assert len(cached_raw) == len(dates)


def test_us_treasury_loader_fred_cloud_fallback_when_wind_unavailable(monkeypatch, tmp_path: Path):
    from src.us_treasury import loader as ust_loader
    from src.data import wind_backup

    def _boom(*args, **kwargs):
        raise ConnectionError("Simulated outage")

    dates = pd.bdate_range("2026-11-10", "2026-12-04")
    fake_fred = pd.DataFrame({
        "US_3M": 4.25, "UST_2Y": 4.75, "UST_5Y": 4.82, "UST_10Y": 4.98, "UST_30Y": 5.34,
    }, index=dates)

    monkeypatch.setattr(ust_loader, "_fetch_eastmoney_us_curve", _boom)
    monkeypatch.setattr(ust_loader, "_fetch_yahoo_us_curve", _boom)
    monkeypatch.setattr(wind_backup, "fetch_wind_us_treasury_curve", _boom)
    monkeypatch.setattr(ust_loader, "_fetch_fred_us_curve", lambda s, e: fake_fred)

    df, src = load_us_treasury_curve("2026-11-10", "2026-12-04", cache_dir=tmp_path, refresh=True)
    assert src == "live_fred_cmt_ust_backup"
    assert len(df) == len(dates)
    assert abs(float(df["UST_2Y"].iloc[-1]) - 4.75) < 1e-6


def test_bridge_run_extractor_falls_back_to_active_python_without_sibling_venv(tmp_path: Path):
    from src.data.bridge import _run_extractor

    fake_sibling = tmp_path / "sibling-no-venv"
    fake_sibling.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # No .venv inside fake_sibling -> must fall back to sys.executable cleanly
    _run_extractor(
        project_root=fake_sibling,
        script="print('BRIDGE_OK')",
        out_dir=out_dir,
        label="test-cloud-sibling",
    )


def test_wind_disable_env_var_bypasses_windpy(monkeypatch):
    from src.data.wind_backup import _import_windpy

    monkeypatch.setenv("FICC_DISABLE_WIND", "1")
    with pytest.raises(RuntimeError, match="FICC_DISABLE_WIND"):
        _import_windpy()


def test_global_ficc_bounded_wind_overlay_does_not_overwrite_newer_live_bars():
    # Regression guard: when a cloud sandbox uses a historical Wind seed CSV ending on Friday,
    # Monday's fresh live Yahoo/FRED quote MUST NOT be overwritten by Wind ffill(limit=5)!
    idx = pd.bdate_range("2026-12-16", "2026-12-22")
    w_df = pd.DataFrame({
        "USDCNH": [7.01, np.nan, 7.03],
        "USDCNY": [7.00, 7.01, 7.02],
    }, index=pd.bdate_range("2026-12-16", "2026-12-18"))
    live_cnh = pd.Series([6.99, 6.99, 6.99, 7.15, 7.20], index=idx)

    s_raw = pd.to_numeric(w_df["USDCNH"], errors="coerce").reindex(idx)
    last_valid = s_raw.last_valid_index()
    assert last_valid == pd.Timestamp("2026-12-18")
    merged = s_raw.ffill(limit=5).where(idx <= last_valid).combine_first(live_cnh)
    # Internal gap 12-17 filled from Wind 12-16 (7.01), while post-seed dates 12-21/12-22 keep LIVE quotes!
    assert abs(float(merged.loc["2026-12-17"]) - 7.01) < 1e-9
    assert abs(float(merged.loc["2026-12-21"]) - 7.15) < 1e-9
    assert abs(float(merged.loc["2026-12-22"]) - 7.20) < 1e-9
