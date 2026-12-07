"""Comprehensive tests for Master FICC Meta-Allocator RSI, Anti-Cheat, Shadow OMS Ledger & Risk Engine."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import (
    ALL_SLEEVES,
    MasterAntiCheatConfig,
    MasterRSIConfig,
    MasterRiskConfig,
    MasterSplitConfig,
    MasterSystemConfig,
)
from src.cli import build_parser
from src.data.bridge import generate_synthetic_master_panel
from src.engine.allocator_backtester import (
    CompiledMetaAllocator,
    MetaAllocatorSpec,
    enforce_master_sleeve_constraints,
    evaluate_meta_allocator_for_rsi,
    simulate_master_ficc_portfolio,
)
from src.engine.auditor import audit_source_code, audit_zero_lookahead
from src.portfolio.risk_engine import compare_real_vs_shadow, compute_unified_ficc_risk
from src.portfolio.shadow_oms import persist_shadow_portfolio, run_shadow_portfolio_simulation
from src.reporting.master_reports import (
    generate_master_daily_brief,
    generate_master_rsi_report,
    generate_real_vs_shadow_report,
    generate_shadow_portfolio_report,
)
from src.rsi.meta_rsi import MasterMetaRSI, get_seed_meta_allocators


@pytest.fixture(scope="module")
def synth_panel():
    splits = MasterSplitConfig(start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30")
    return generate_synthetic_master_panel(splits, seed=123)


def test_seed_meta_allocators_pass_ast_and_zero_lookahead(synth_panel):
    visible = synth_panel.slice_dates("2018-01-02", "2024-12-31")
    for spec in get_seed_meta_allocators():
        ast_res = audit_source_code(spec.code)
        assert ast_res.passed, f"{spec.allocator_id} failed AST: {ast_res.violations}"
        compiled = CompiledMetaAllocator(spec)
        dyn_res = audit_zero_lookahead(compiled.generate_weights, visible, probe_count=3)
        assert dyn_res.passed, f"{spec.allocator_id} failed lookahead: {dyn_res.violations}"


def test_disguised_lookahead_caught_by_prefix_truncation(synth_panel):
    visible = synth_panel.slice_dates("2018-01-02", "2024-12-31")
    # Global full-sample mean leaks future data without calling shift(-1)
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
    assert not dyn_res.passed, "Disguised full-sample lookahead MUST be caught by prefix-truncation test!"


def test_holdout_physical_isolation_zero_leakage(synth_panel):
    splits = MasterSplitConfig(start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30")
    risk = MasterRiskConfig()
    ac = MasterAntiCheatConfig()
    spec = get_seed_meta_allocators()[0]
    compiled = CompiledMetaAllocator(spec)

    res_orig = evaluate_meta_allocator_for_rsi(compiled, synth_panel, splits, risk, ac, n_trials_so_far=1, source_code=spec.code)

    # Wildly mutate all >= 2025-01-01 holdout data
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


def test_shadow_oms_double_entry_accounting_and_ticket_actions(synth_panel, tmp_path: Path):
    risk = MasterRiskConfig(initial_capital_cny=100_000_000.0, min_trade_delta_weight=0.005)
    # Build synthetic weights that intentionally open, add, trim, flip, and close positions!
    sw = pd.DataFrame(0.20, index=synth_panel.dates, columns=list(ALL_SLEEVES))
    sim_idx = synth_panel.dates[synth_panel.dates >= pd.Timestamp("2025-01-01")]
    # Trigger ADD, TRIM, CLOSE on gold sleeve
    sw.loc[sim_idx[20:40], "gold"] = 0.45
    sw.loc[sim_idx[40:60], "gold"] = 0.15
    sw.loc[sim_idx[60:80], "gold"] = 0.0
    sw.loc[sim_idx[80:], "gold"] = 0.30

    # Also force a FLIP on USDCNY inside fx sleeve
    panel_flip = copy.deepcopy(synth_panel)
    panel_flip.sleeve_weights_by_inst["fx"].loc[sim_idx[30:70], "USDCNY"] = -0.50

    res = run_shadow_portfolio_simulation(panel_flip, sw, start_date="2025-01-01", risk=risk)
    assert abs(res.accounting_residual_cny) < 1e-2, f"Double-entry residual too large: {res.accounting_residual_cny}"
    assert res.final_equity_cny > 0.0
    assert len(res.trades_df) > 10

    actions = set(res.trades_df["action"].unique())
    assert "OPEN_LONG" in actions
    assert "ADD" in actions
    assert "TRIM" in actions
    assert "CLOSE" in actions
    assert "FLIP_TO_SHORT" in actions or "FLIP_TO_LONG" in actions

    # Persist and check all 4 files
    saved = persist_shadow_portfolio(res, tmp_path / "portfolio")
    for p in saved.values():
        assert p.exists() and p.stat().st_size > 10

    # Risk Engine verification
    snap = compute_unified_ficc_risk(panel_flip, res, sw.iloc[-1], risk)
    assert snap.var95_daily_pct >= 0.0
    assert snap.var99_daily_pct >= snap.var95_daily_pct - 1e-9
    assert len(snap.stress_scenarios) == 4
    assert snap.sleeve_corr_matrix.shape == (5, 5)
    assert abs(sum(snap.sleeve_risk_contrib_pct.values()) - 100.0) < 1.0


def test_compare_real_vs_shadow_and_e2e_rsi_reports(synth_panel, tmp_path: Path):
    splits = MasterSplitConfig(start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30")
    cfg = MasterSystemConfig(
        output_dir=tmp_path / "outputs",
        splits=splits,
        risk=MasterRiskConfig(initial_capital_cny=100_000_000.0),
        rsi=MasterRSIConfig(generations=2, candidates_per_gen=2, random_seed=7),
    )
    rsi = MasterMetaRSI(cfg)
    rsi.run(synth_panel)
    rsi.save(tmp_path / "outputs" / "memory")
    reloaded = MasterMetaRSI.load(cfg, tmp_path / "outputs" / "memory")
    champ = reloaded.champion()
    assert champ is not None

    compiled = CompiledMetaAllocator(champ.spec)
    clean_w = enforce_master_sleeve_constraints(compiled.generate_weights(synth_panel), cfg.risk)
    shadow = run_shadow_portfolio_simulation(synth_panel, clean_w, start_date="2025-01-01", risk=cfg.risk)
    assert abs(shadow.accounting_residual_cny) < 1e-2

    saved = persist_shadow_portfolio(shadow, tmp_path / "outputs" / "portfolio")
    snap = compute_unified_ficc_risk(synth_panel, shadow, clean_w.iloc[-1], cfg.risk)

    # Generate all 3 institutional reports & ensure zero forbidden middle-dot character
    vis = synth_panel.slice_dates(splits.start_date, splits.wf_end)
    wf_tr = simulate_master_ficc_portfolio(compiled.generate_weights(vis), vis, cfg.risk)
    p1 = generate_master_rsi_report(vis, reloaded, wf_tr, "2023-01-01", "2024-12-31", tmp_path / "r1.md")
    p2 = generate_shadow_portfolio_report(synth_panel, champ, shadow, snap, clean_w, cfg.risk, tmp_path / "r2.md")
    p3, p4 = generate_master_daily_brief(synth_panel, champ, shadow, snap, clean_w, cfg.risk, tmp_path / "d.md", tmp_path / "l.md")
    for p in (p1, p2, p3, p4):
        txt = p.read_text(encoding="utf-8")
        assert len(txt) > 300
        assert "\u00b7" not in txt

    # Compare real NAV slightly outperforming shadow NAV (+5 bps/month)
    real_df = shadow.nav_history[["date", "nav"]].copy()
    real_df["real_nav"] = real_df["nav"] * np.linspace(1.0, 1.02, len(real_df))
    real_csv = tmp_path / "real.csv"
    real_df[["date", "real_nav"]].to_csv(real_csv, index=False)

    cmp = compare_real_vs_shadow(saved["nav"], real_csv)
    assert cmp["overlap_days"] == len(real_df)
    assert cmp["active_cum_alpha_bps"] > 100.0

    # Also verify sparse monthly cadence annualizes accurately (NOT inflated by 250x!)
    monthly_csv = tmp_path / "real_monthly.csv"
    real_df.iloc[::20][["date", "real_nav"]].to_csv(monthly_csv, index=False)
    cmp_m = compare_real_vs_shadow(saved["nav"], monthly_csv)
    assert abs(cmp_m["annualized_active_alpha_pct"]) < 10.0

    p5 = generate_real_vs_shadow_report(cmp, saved["nav"], real_csv, tmp_path / "cmp.md")
    assert p5.exists() and "\u00b7" not in p5.read_text(encoding="utf-8")

    # CLI parser smoke check
    parser = build_parser()
    a1 = parser.parse_args(["run-master", "--generations", "3", "--fresh"])
    assert a1.command == "run-master" and a1.generations == 3 and a1.fresh
    a2 = parser.parse_args(["compare-real", "--real-nav-csv", str(real_csv)])
    assert a2.command == "compare-real"
