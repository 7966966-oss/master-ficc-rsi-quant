"""Comprehensive tests for 6-Sleeve Master FICC (incl. US Treasury), Categorized Holdings & Daily Change Ledgers."""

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
from src.portfolio.signal_inspector import inspect_daily_independent_signals
from src.reporting.master_reports import (
    generate_master_daily_brief,
    generate_master_rsi_report,
    generate_real_vs_shadow_report,
    generate_shadow_portfolio_report,
)
from src.rsi.meta_rsi import MasterMetaRSI, get_seed_meta_allocators
from src.us_treasury.loader import build_ust_market_panel
from src.us_treasury.pricing import compute_ust_return_components
from src.us_treasury.rsi_engine import CompiledUSTStrategy, get_seed_ust_strategies, run_us_treasury_rsi


@pytest.fixture(scope="module")
def synth_panel():
    splits = MasterSplitConfig(start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30")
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

    # All 4 seed US Treasury strategies must pass AST & prefix-truncation zero-lookahead
    vis = ust_panel.slice_dates("2018-01-02", "2024-12-31")
    for sp in get_seed_ust_strategies():
        assert audit_source_code(sp.code).passed
        dyn = audit_zero_lookahead(CompiledUSTStrategy(sp).generate_weights, vis, probe_count=3)
        assert dyn.passed, f"UST seed {sp.strategy_id} failed zero-lookahead: {dyn.violations}"

    splits = MasterSplitConfig(start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30")
    champ, w_clean, r1, r2 = run_us_treasury_rsi(ust_panel, splits, MasterAntiCheatConfig(), tmp_path / "mem", generations=1, candidates_per_gen=2, seed=11)
    assert champ is not None
    assert w_clean.shape == (len(synth_panel.dates), 4)
    assert len(r1) == len(r2) == len(synth_panel.dates)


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


def test_holdout_physical_isolation_zero_leakage(synth_panel):
    splits = MasterSplitConfig(start_date="2018-01-02", dev_end="2022-12-30", wf_end="2024-12-31", shadow_start="2025-01-01", holdout_end="2026-06-30")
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
    assert abs(res.accounting_residual_cny) < 1e-4, f"Double-entry residual too large: {res.accounting_residual_cny}"
    assert res.final_equity_cny > 0.0

    actions = set(res.trades_df["action"].unique())
    assert {"OPEN_LONG", "ADD", "TRIM", "CLOSE"}.issubset(actions)
    assert "FLIP_TO_SHORT" in actions or "FLIP_TO_LONG" in actions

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

    # Verify daily position-level & category-level change ledgers cover all trading days
    assert len(res.daily_position_changes_df) > len(sim_idx)
    assert res.daily_category_changes_df["date"].nunique() == len(sim_idx)
    assert "债券大类合计 (中债+美债)" in set(res.daily_category_changes_df["report_group"])

    # Persist all 7 files cleanly
    saved = persist_shadow_portfolio(res, tmp_path / "portfolio")
    assert set(saved.keys()) == {"nav", "trades", "positions", "category_summary", "daily_position_changes", "daily_category_changes", "state"}
    for p in saved.values():
        assert p.exists() and p.stat().st_size > 10

    # 6-sleeve Risk Engine verification (incl. US Treasury DV01!)
    snap = compute_unified_ficc_risk(panel_flip, res, sw.iloc[-1], risk)
    assert snap.var95_daily_pct >= 0.0
    assert snap.var99_daily_pct >= snap.var95_daily_pct - 1e-9
    assert abs(snap.total_bond_dv01_wan_per_bp - (snap.bond_dv01_wan_per_bp + snap.ust_dv01_wan_per_bp)) < 1e-6
    assert abs(snap.ust_dv01_wan_per_bp) > 0.0
    assert len(snap.stress_scenarios) == 4
    assert snap.sleeve_corr_matrix.shape == (6, 6)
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
    assert abs(shadow.accounting_residual_cny) < 1e-4

    saved = persist_shadow_portfolio(shadow, tmp_path / "outputs" / "portfolio")
    snap = compute_unified_ficc_risk(synth_panel, shadow, clean_w.iloc[-1], cfg.risk)

    sig = inspect_daily_independent_signals(synth_panel)
    assert len(sig.engine_summary_df) == 6
    assert len(sig.cn_curve_panel_df) == 6
    assert len(sig.us_curve_panel_df) == 4
    assert set(sig.all_signals_df["signal_direction"]).issubset({"做多", "做空", "不操作"})

    vis = synth_panel.slice_dates(splits.start_date, splits.wf_end)
    wf_tr = simulate_master_ficc_portfolio(compiled.generate_weights(vis), vis, cfg.risk)
    p1 = generate_master_rsi_report(vis, reloaded, wf_tr, "2023-01-01", "2024-12-31", tmp_path / "r1.md")
    p2 = generate_shadow_portfolio_report(synth_panel, champ, shadow, snap, clean_w, cfg.risk, tmp_path / "r2.md")
    p3, p4 = generate_master_daily_brief(synth_panel, champ, shadow, snap, clean_w, cfg.risk, tmp_path / "d.md", tmp_path / "l.md", sig_snap=sig)
    for p in (p1, p2, p3, p4):
        txt = p.read_text(encoding="utf-8")
        assert len(txt) > 500
        assert "\u00b7" not in txt
    assert "债券-美债" in p2.read_text(encoding="utf-8")
    assert "每日变化明细" in p2.read_text(encoding="utf-8")
    brief_txt = p3.read_text(encoding="utf-8")
    assert "当日各标的独立 RSI 策略信号与利率曲线期限结构调整" in brief_txt
    assert brief_txt.index("统一宏观仪表盘") < brief_txt.index("当日各标的独立 RSI 策略信号") < brief_txt.index("模拟参照组合分类持仓汇总")
    assert "当日各大类持仓与盈亏变化" in brief_txt

    real_df = shadow.nav_history[["date", "nav"]].copy()
    real_df["real_nav"] = real_df["nav"] * np.linspace(1.0, 1.02, len(real_df))
    real_csv = tmp_path / "real.csv"
    real_df[["date", "real_nav"]].to_csv(real_csv, index=False)

    cmp = compare_real_vs_shadow(saved["nav"], real_csv)
    assert cmp["overlap_days"] == len(real_df)
    assert cmp["active_cum_alpha_bps"] > 100.0

    monthly_csv = tmp_path / "real_monthly.csv"
    real_df.iloc[::20][["date", "real_nav"]].to_csv(monthly_csv, index=False)
    cmp_m = compare_real_vs_shadow(saved["nav"], monthly_csv)
    assert abs(cmp_m["annualized_active_alpha_pct"]) < 10.0

    p5 = generate_real_vs_shadow_report(cmp, saved["nav"], real_csv, tmp_path / "cmp.md")
    assert p5.exists() and "\u00b7" not in p5.read_text(encoding="utf-8")

    parser = build_parser()
    a1 = parser.parse_args(["run-master", "--generations", "3", "--ust-generations", "2", "--fresh"])
    assert a1.command == "run-master" and a1.generations == 3 and a1.ust_generations == 2 and a1.fresh
    a2 = parser.parse_args(["daily-step", "--no-refresh-ust"])
    assert a2.command == "daily-step" and a2.no_refresh_ust
    a3 = parser.parse_args(["test-wind"])
    assert a3.command == "test-wind"


def test_us_treasury_loader_triggers_wind_backup_on_primary_failure(monkeypatch, tmp_path: Path):
    from src.us_treasury import loader as ust_loader
    from src.data import wind_backup

    def _boom(*args, **kwargs):
        raise ConnectionError("Primary simulated outage")

    dates = pd.bdate_range("2026-11-20", "2026-12-04")
    fake_wind = pd.DataFrame({
        "US_3M": 4.30, "UST_2Y": 4.79, "UST_5Y": 4.85, "UST_10Y": 5.01, "UST_30Y": 5.37,
    }, index=dates)

    monkeypatch.setattr(ust_loader, "_fetch_eastmoney_us_curve", _boom)
    monkeypatch.setattr(ust_loader, "_fetch_yahoo_us_curve", _boom)
    monkeypatch.setattr(wind_backup, "fetch_wind_us_treasury_curve", lambda s, e: fake_wind)

    df, src = ust_loader.load_us_treasury_curve("2026-11-20", "2026-12-04", cache_dir=tmp_path, refresh=True)
    assert src == "live_wind_edb_ust_backup"
    assert len(df) == len(dates)
    assert abs(float(df["UST_10Y"].iloc[-1]) - 5.01) < 1e-6
