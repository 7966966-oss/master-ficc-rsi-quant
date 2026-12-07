"""Unified CLI for Master FICC RSI (6 Sleeves incl. US Treasury) & Shadow Reference Portfolio Platform."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DEFAULT_CN_BOND_ROOT,
    DEFAULT_GLOBAL_FICC_ROOT,
    MasterRSIConfig,
    MasterRiskConfig,
    MasterSplitConfig,
    MasterSystemConfig,
)
from src.data.bridge import generate_synthetic_master_panel, load_federated_master_panel
from src.engine.allocator_backtester import (
    CompiledMetaAllocator,
    enforce_master_sleeve_constraints,
    simulate_master_ficc_portfolio,
)
from src.portfolio.risk_engine import compare_real_vs_shadow, compute_unified_ficc_risk
from src.portfolio.shadow_oms import persist_shadow_portfolio, run_shadow_portfolio_simulation
from src.portfolio.signal_inspector import inspect_daily_independent_signals
from src.reporting.master_reports import (
    generate_master_daily_brief,
    generate_master_rsi_report,
    generate_real_vs_shadow_report,
    generate_shadow_portfolio_report,
)
from src.rsi.meta_rsi import MasterMetaRSI


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _build_config(args: argparse.Namespace) -> MasterSystemConfig:
    splits = MasterSplitConfig(
        shadow_start=getattr(args, "shadow_start", "2025-01-01"),
    )
    risk = MasterRiskConfig(
        initial_capital_cny=float(getattr(args, "capital_cny", 100_000_000.0)),
        target_annual_vol=float(getattr(args, "target_vol", 0.070)),
    )
    rsi = MasterRSIConfig(
        generations=int(getattr(args, "generations", 5)),
        candidates_per_gen=int(getattr(args, "candidates", 3)),
        ust_generations=int(getattr(args, "ust_generations", 3)),
        random_seed=int(getattr(args, "seed", 42)),
    )
    return MasterSystemConfig(
        cn_bond_root=Path(getattr(args, "cn_bond_root", DEFAULT_CN_BOND_ROOT)),
        global_ficc_root=Path(getattr(args, "global_ficc_root", DEFAULT_GLOBAL_FICC_ROOT)),
        output_dir=Path(getattr(args, "output_dir", PROJECT_ROOT / "outputs")),
        splits=splits,
        risk=risk,
        rsi=rsi,
    )


def _load_panel(cfg: MasterSystemConfig, synthetic: bool, refresh_bridge: bool, refresh_ust: bool, evolve_ust: bool):
    if synthetic:
        return generate_synthetic_master_panel(cfg.splits, seed=cfg.rsi.random_seed)
    return load_federated_master_panel(
        cn_bond_root=cfg.cn_bond_root,
        global_ficc_root=cfg.global_ficc_root,
        splits=cfg.splits,
        risk=cfg.risk,
        bridge_cache_dir=PROJECT_ROOT / "data_cache" / "bridge",
        mem_dir=cfg.output_dir / "memory",
        anti_cheat=cfg.anti_cheat,
        refresh_bridge=refresh_bridge,
        refresh_ust=refresh_ust,
        evolve_ust=evolve_ust,
        ust_generations=cfg.rsi.ust_generations,
        seed=cfg.rsi.random_seed,
    )


def _execute_shadow_and_reports(cfg: MasterSystemConfig, panel, rsi: MasterMetaRSI) -> int:
    champ = rsi.champion()
    if champ is None:
        raise RuntimeError("No champion meta-allocator available. Run `run-master` first.")

    compiled = CompiledMetaAllocator(champ.spec)
    raw_weights_full = compiled.generate_weights(panel)
    clean_weights_full = enforce_master_sleeve_constraints(raw_weights_full, risk=cfg.risk)

    # Layer-2 RSI evolution report uses ONLY <= wf_end (strictly zero peek at >= shadow_start)
    visible = panel.slice_dates(cfg.splits.start_date, cfg.splits.wf_end)
    wf_trace = simulate_master_ficc_portfolio(
        compiled.generate_weights(visible),
        visible,
        risk=cfg.risk,
        cost_multiplier=1.0,
        n_trials=max(1, len(rsi.history)),
    )
    wf_start = str((pd.Timestamp(cfg.splits.dev_end) + pd.Timedelta(days=1)).date())
    reports_dir = cfg.output_dir / "reports"
    rsi_rep = generate_master_rsi_report(
        panel=visible,
        rsi=rsi,
        champ_wf_trace=wf_trace,
        wf_start=wf_start,
        wf_end=cfg.splits.wf_end,
        out_path=reports_dir / "master_ficc_allocator_report.md",
    )

    # Replay stateful Shadow OMS Reference Portfolio over 100% OOS window >= shadow_start
    shadow_res = run_shadow_portfolio_simulation(
        panel=panel,
        master_sleeve_weights=clean_weights_full,
        start_date=cfg.splits.shadow_start,
        risk=cfg.risk,
    )
    portfolio_dir = cfg.output_dir / "portfolio"
    saved_ledger = persist_shadow_portfolio(shadow_res, portfolio_dir)

    latest_w = clean_weights_full.reindex(panel.dates).ffill().iloc[-1]
    risk_snap = compute_unified_ficc_risk(
        panel=panel,
        shadow=shadow_res,
        master_weights_latest=latest_w,
        risk=cfg.risk,
    )

    shadow_rep = generate_shadow_portfolio_report(
        panel=panel,
        champ=champ,
        shadow=shadow_res,
        risk_snap=risk_snap,
        master_weights=clean_weights_full,
        risk_cfg=cfg.risk,
        out_path=reports_dir / "SHADOW_PORTFOLIO_REPORT.md",
    )

    daily_dir = cfg.output_dir / "daily" / shadow_res.end_date
    sig_snap = inspect_daily_independent_signals(panel)

    daily_brief, latest_brief = generate_master_daily_brief(
        panel=panel,
        champ=champ,
        shadow=shadow_res,
        risk_snap=risk_snap,
        master_weights=clean_weights_full,
        risk_cfg=cfg.risk,
        daily_path=daily_dir / "MASTER_FICC_DAILY_BRIEF.md",
        latest_path=reports_dir / "MASTER_FICC_DAILY_BRIEF.md",
        sig_snap=sig_snap,
    )

    # Save complete daily independent signals & curve term-structure CSVs (both portfolio/ latest & daily/ archive!)
    for target_dir in (portfolio_dir, daily_dir):
        sig_snap.all_signals_df.to_csv(target_dir / "daily_independent_signals.csv", index=False)
        sig_snap.engine_summary_df.to_csv(target_dir / "daily_engine_signals_summary.csv", index=False)
        sig_snap.cn_curve_panel_df.to_csv(target_dir / "cn_yield_curve_term_structure.csv", index=False)
        sig_snap.us_curve_panel_df.to_csv(target_dir / "us_yield_curve_term_structure.csv", index=False)

    # Save complete daily archive bundle (categorized holdings + today's position & category changes!)
    shadow_res.category_summary_df.to_csv(daily_dir / "categorized_positions_summary.csv", index=False)
    shadow_res.positions_df.to_csv(daily_dir / "positions_snapshot.csv", index=False)
    today_pos = shadow_res.daily_position_changes_df[shadow_res.daily_position_changes_df["date"] == shadow_res.end_date]
    today_cat = shadow_res.daily_category_changes_df[shadow_res.daily_category_changes_df["date"] == shadow_res.end_date]
    last_5_dates = set(shadow_res.nav_history["date"].tail(5).tolist())
    recent_pos_chg = shadow_res.daily_position_changes_df[
        (shadow_res.daily_position_changes_df["date"].isin(last_5_dates))
        & (shadow_res.daily_position_changes_df["action"] != "HOLD")
    ]
    today_pos.to_csv(daily_dir / "daily_position_changes_today.csv", index=False)
    today_cat.to_csv(daily_dir / "daily_category_changes_today.csv", index=False)
    recent_pos_chg.to_csv(daily_dir / "recent_daily_changes.csv", index=False)
    shadow_res.trades_df.tail(50).to_csv(daily_dir / "recent_trades.csv", index=False)

    logging.info("=" * 72)
    logging.info("MASTER FICC 6-SLEEVE SHADOW PORTFOLIO COMPLETE (%s -> %s)", shadow_res.start_date, shadow_res.end_date)
    logging.info("  Champion Allocator   : %s (%s)", champ.spec.allocator_id, champ.family)
    logging.info("  UST L1 Champion      : %s", panel.champion_ids.get("us_treasury", "N/A"))
    logging.info("  Final Equity (CNY)   : ¥%.4f 亿 (NAV %.4f)", shadow_res.final_equity_cny / 1e8, shadow_res.final_nav)
    logging.info("  Accounting Residual  : ¥%.6f (exact double-entry check)", shadow_res.accounting_residual_cny)
    logging.info("  Total OMS Tickets    : %d | Open Positions: %d", len(shadow_res.trades_df), len(shadow_res.open_positions))
    logging.info("  95%% Daily VaR        : %.2f%% (%.2f万 CNY)", risk_snap.var95_daily_pct * 100.0, risk_snap.var95_daily_wan_cny)
    logging.info("  Bond DV01 (CN / US)  : CN %+.2f万/bp | US %+.2f万/bp | Total %+.2f万/bp",
                 risk_snap.bond_dv01_wan_per_bp, risk_snap.ust_dv01_wan_per_bp, risk_snap.total_bond_dv01_wan_per_bp)
    logging.info("  Daily Brief          : %s", daily_brief)
    logging.info("  Shadow Report        : %s", shadow_rep)
    logging.info("  RSI Allocator Report : %s", rsi_rep)
    logging.info("  Ledger Directory     : %s", saved_ledger["state"].parent)
    logging.info("=" * 72)
    return 0


def cmd_run_master(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    panel = _load_panel(
        cfg,
        synthetic=args.synthetic,
        refresh_bridge=not args.no_refresh_bridge,
        refresh_ust=not args.no_refresh_ust,
        evolve_ust=bool(args.fresh),
    )
    mem_dir = cfg.output_dir / "memory"
    rsi = MasterMetaRSI(cfg) if args.fresh else MasterMetaRSI.load(cfg, mem_dir)
    rsi.run(panel)
    rsi.save(mem_dir)
    return _execute_shadow_and_reports(cfg, panel, rsi)


def cmd_daily_step(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    panel = _load_panel(
        cfg,
        synthetic=args.synthetic,
        refresh_bridge=not args.no_refresh_bridge,
        refresh_ust=not args.no_refresh_ust,
        evolve_ust=False,
    )
    mem_dir = cfg.output_dir / "memory"
    rsi = MasterMetaRSI.load(cfg, mem_dir)
    if rsi.champion() is None:
        logging.warning("No persisted Meta-Allocator champion found in %s; running initial evolution...", mem_dir)
        rsi.run(panel)
        rsi.save(mem_dir)
    return _execute_shadow_and_reports(cfg, panel, rsi)


def cmd_compare_real(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    shadow_nav_csv = Path(args.shadow_nav_csv) if args.shadow_nav_csv else (cfg.output_dir / "portfolio" / "daily_nav_history.csv")
    real_nav_csv = Path(args.real_nav_csv)
    if not shadow_nav_csv.exists():
        raise FileNotFoundError(f"Shadow NAV CSV not found: {shadow_nav_csv}. Run `run-master` first.")
    if not real_nav_csv.exists():
        raise FileNotFoundError(f"Real portfolio NAV CSV not found: {real_nav_csv}.")

    stats = compare_real_vs_shadow(shadow_nav_csv=shadow_nav_csv, real_nav_csv=real_nav_csv)
    rep_path = generate_real_vs_shadow_report(
        stats=stats,
        shadow_nav_csv=shadow_nav_csv,
        real_nav_csv=real_nav_csv,
        out_path=cfg.output_dir / "reports" / "real_vs_shadow_benchmark.md",
    )
    logging.info("Real vs Shadow Benchmark (%s -> %s, %d overlapping observations):",
                 stats["start_date"], stats["end_date"], stats["overlap_days"])
    logging.info("  Shadow Return : %+.3f%% | Real Return: %+.3f%% | Active Alpha: %+.1f bps",
                 stats["shadow_cum_return_pct"], stats["real_cum_return_pct"], stats["active_cum_alpha_bps"])
    logging.info("  Ann Alpha     : %+.3f%% | Ann TE: %.3f%% | IR: %.3f | Max Rel DD: %+.3f%%",
                 stats["annualized_active_alpha_pct"], stats["annualized_tracking_error_pct"],
                 stats["information_ratio"], stats["max_relative_drawdown_pct"])
    logging.info("  Report written: %s", rep_path)
    return 0


def cmd_test_wind(args: argparse.Namespace) -> int:
    from src.data.wind_backup import test_wind_backup_health

    res = test_wind_backup_health()
    logging.info("Wind API Backup Health: ok=%s | EDB=%s (last=%s) | WSQ=%s",
                 res.get("ok"), res.get("edb_ok"), res.get("edb_last_date"), res.get("wsq_ok"))
    if res.get("edb_latest"):
        logging.info("  Wind EDB Latest : %s", res["edb_latest"])
    if res.get("wsq_latest"):
        logging.info("  Wind WSQ Live   : %s", res["wsq_latest"])
    if not res.get("ok"):
        logging.warning("  Wind Backup Note: %s", res)
    return 0 if res.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="master-ficc-rsi",
        description="Unified 6-Sleeve Master FICC RSI (CN Bond + US Treasury + Gold/Silver/FX) & Stateful Shadow Reference Portfolio",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--capital-cny", type=float, default=100_000_000.0, help="Initial capital in CNY (default 100M).")
        p.add_argument("--target-vol", type=float, default=0.070, help="Target annual portfolio vol (default 0.070).")
        p.add_argument("--shadow-start", type=str, default="2025-01-01", help="Shadow portfolio replay start date.")
        p.add_argument("--cn-bond-root", type=str, default=str(DEFAULT_CN_BOND_ROOT))
        p.add_argument("--global-ficc-root", type=str, default=str(DEFAULT_GLOBAL_FICC_ROOT))
        p.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
        p.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic 6-sleeve data.")
        p.add_argument("--no-refresh-bridge", action="store_true", help="Reuse cached sibling bridge CSVs.")
        p.add_argument("--no-refresh-ust", action="store_true", help="Reuse cached US Treasury curve CSV.")

    p_run = sub.add_parser("run-master", help="Run UST L1 RSI + Layer-2 Meta-Allocator RSI + replay Shadow Portfolio.")
    _add_common(p_run)
    p_run.add_argument("--generations", type=int, default=5)
    p_run.add_argument("--candidates", type=int, default=3)
    p_run.add_argument("--ust-generations", type=int, default=3)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--fresh", action="store_true", help="Start fresh UST & Meta-Allocator archives.")
    p_run.set_defaults(func=cmd_run_master)

    p_step = sub.add_parser("daily-step", help="Refresh US Treasury + sibling signals and step Shadow Portfolio EOD.")
    _add_common(p_step)
    p_step.set_defaults(func=cmd_daily_step)

    p_cmp = sub.add_parser("compare-real", help="Compare a real portfolio NAV CSV against the Shadow Reference Portfolio.")
    p_cmp.add_argument("--real-nav-csv", type=str, required=True, help="CSV with columns date,real_nav.")
    p_cmp.add_argument("--shadow-nav-csv", type=str, default="", help="Optional override path to daily_nav_history.csv.")
    p_cmp.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    p_cmp.set_defaults(func=cmd_compare_real)

    p_wind = sub.add_parser("test-wind", help="Test local Wind API (EDB + WSQ) backup connectivity across all FICC classes.")
    p_wind.set_defaults(func=cmd_test_wind)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(verbose=args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
