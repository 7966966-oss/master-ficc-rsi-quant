"""Daily Independent Layer-1 RSI Signal & Yield Curve Term-Structure Inspector.

Extracts the raw, unscaled Layer-1 signal from each of the 6 independent RSI engines
across ALL 35 FICC instruments (Long / Short / Flat-No-Action), plus dedicated
China Bond & US Treasury yield-curve term-structure positioning diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from config import ALL_SLEEVES, REPORT_GROUP_ORDER, SLEEVE_CN_NAMES, SleeveId
from src.data.bridge import MasterFICCPanel

# Native eligible trading universe per independent Layer-1 RSI engine (prevents spurious cross-domain 0% rows)
SLEEVE_NATIVE_UNIVERSE: dict[SleeveId, tuple[str, ...]] = {
    "cn_bond_pm": (
        "CGB_1Y", "CGB_3Y", "CGB_5Y", "CGB_7Y", "CGB_10Y", "CGB_30Y",
        "CDB_3Y", "CDB_5Y", "CDB_10Y",
        "MTN_AAA_3Y", "MTN_AAA_5Y", "MTN_AAp_3Y", "LGFV_AAp_3Y",
        "BANK_T2_AAA_3Y", "BANK_T2_AAA_5Y",
    ),
    "cn_bond_rv": ("TS", "TF", "T", "TL", "BANK_T2_AAA_3Y", "BANK_T2_AAA_5Y"),
    "us_treasury": ("UST_2Y", "UST_5Y", "UST_10Y", "UST_30Y"),
    "gold": ("XAU_USD", "SHFE_AU"),
    "silver": ("XAG_USD", "SHFE_AG", "XAU_USD"),
    "fx": ("USDCNY", "USDCNH", "EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF"),
}


@dataclass(frozen=True)
class IndependentSignalSnapshot:
    as_of_date: str
    prev_date: str
    engine_summary_df: pd.DataFrame       # 6-row strategic summary (direction, curve/RV stance, active count)
    all_signals_df: pd.DataFrame          # Full instrument-level independent signals (incl. FLAT/不操作!)
    cn_curve_panel_df: pd.DataFrame       # China Bond yield curve term-structure breakdown (1Y/3Y/5Y/7Y/10Y/30Y)
    us_curve_panel_df: pd.DataFrame       # US Treasury yield curve term-structure breakdown (2Y/5Y/10Y/30Y)


def _direction_cn(w: float, eps: float = 0.005) -> str:
    if w > eps:
        return "做多"
    if w < -eps:
        return "做空"
    return "不操作"


def _signal_change_cn(prev_w: float, curr_w: float, eps: float = 0.005, delta_eps: float = 0.015) -> str:
    p_dir = _direction_cn(prev_w, eps)
    c_dir = _direction_cn(curr_w, eps)
    if p_dir == "不操作" and c_dir == "不操作":
        return "不操作 (观望)"
    if p_dir == "不操作" and c_dir == "做多":
        return "新发做多信号"
    if p_dir == "不操作" and c_dir == "做空":
        return "新发做空信号"
    if p_dir != "不操作" and c_dir == "不操作":
        return "平仓转观望"
    if p_dir == "做多" and c_dir == "做空":
        return "反手转空"
    if p_dir == "做空" and c_dir == "做多":
        return "反手转多"
    diff = abs(curr_w) - abs(prev_w)
    if diff >= delta_eps:
        return f"增配{c_dir}"
    if diff <= -delta_eps:
        return f"减仓{c_dir}"
    return f"维持{c_dir}"


def _instrument_role_note(sleeve: SleeveId, code: str, meta: dict[str, Any], curr_w: float, macro_row: pd.Series) -> str:
    """Provide concise institutional rationale / term-structure role for each instrument signal."""
    if sleeve == "cn_bond_pm":
        if "1Y" in code or "NCD" in code:
            return "短端流动性锚/防熊平防御" if abs(curr_w) > 0.005 else "短端观望 (收益让位于中长端)"
        if "3Y" in code:
            if any(k in code for k in ("MTN", "LGFV", "BANK_T2")):
                return "中短端信用/二永票息底仓" if curr_w > 0.005 else "中短信用观望"
            return "3Y 利率中短端" if curr_w > 0.005 else "3Y 利率观望"
        if "5Y" in code:
            return "5Y 曲线腹地骑乘与久期主力" if curr_w > 0.005 else "5Y 期限观望"
        if "7Y" in code:
            return "7Y 高凸性骑乘配置" if curr_w > 0.005 else "7Y 期限观望"
        if "10Y" in code:
            return "10Y 基准久期中枢" if curr_w > 0.005 else "10Y 暂休 (转向 5Y/7Y 骑乘)"
        if "30Y" in code:
            return "30Y 超长端凸性久期增强" if curr_w > 0.005 else "30Y 超长端防御规避"
        return "中债现券配置"

    if sleeve == "cn_bond_rv":
        if code in ("TS", "TF", "T", "TL"):
            if curr_w > 0.005:
                return f"曲线做陡/久期多头腿 ({code})"
            if curr_w < -0.005:
                return f"对冲二永信用债久期/曲线空头腿 ({code})"
            return f"国债期货观望 ({code})"
        if "BANK_T2" in code:
            return "多二永债 + 空国债期货利差套利腿" if curr_w > 0.005 else "二永相对价值观望"
        return "中债相对价值腿"

    if sleeve == "us_treasury":
        s210 = float(macro_row.get("US_2S10S_BP", 0.0)) if pd.notna(macro_row.get("US_2S10S_BP", np.nan)) else 0.0
        vix = float(macro_row.get("VIX", 18.0)) if pd.notna(macro_row.get("VIX", np.nan)) else 18.0
        tenor_tag = {"UST_2Y": "2Y 短端降息定价", "UST_5Y": "5Y 曲线腹地", "UST_10Y": "10Y 全球无风险锚", "UST_30Y": "30Y 超长端避险凸性"}.get(code, code)
        if curr_w > 0.005:
            return f"{tenor_tag} 等DV01多头 (VIX={vix:.1f}, 2s10s={s210:+.0f}bp)"
        if curr_w < -0.005:
            return f"{tenor_tag} 空头防御 (加息/熊陡保护)"
        return f"{tenor_tag} 观望"

    if sleeve == "gold":
        prem = float(macro_row.get("AU_PREMIUM_BPS", 0.0)) if pd.notna(macro_row.get("AU_PREMIUM_BPS", np.nan)) else 0.0
        if code == "SHFE_AU":
            if curr_w > 0.005:
                return f"内盘沪金多头 (沪金溢价 {prem:+.0f}bp 折价修复)"
            if curr_w < -0.005:
                return f"内盘沪金空头 (溢价回归 {prem:+.0f}bp)"
            return "沪金观望"
        if curr_w > 0.005:
            return "外盘 COMEX 金多头趋势"
        if curr_w < -0.005:
            return f"外盘 COMEX 金空头腿 (配对多沪金套利 {prem:+.0f}bp)"
        return "外盘黄金观望"

    if sleeve == "silver":
        gsr = float(macro_row.get("GSR", 80.0)) if pd.notna(macro_row.get("GSR", np.nan)) else 80.0
        ag_p = float(macro_row.get("AG_PREMIUM_BPS", 0.0)) if pd.notna(macro_row.get("AG_PREMIUM_BPS", np.nan)) else 0.0
        if code == "XAU_USD":
            return f"金银比 GSR={gsr:.1f} 配对对冲腿" if abs(curr_w) > 0.005 else "金银比配对观望"
        if code == "SHFE_AG":
            return f"沪银 13%税后溢价 {ag_p:+.0f}bp + 趋势腿" if abs(curr_w) > 0.005 else "沪银观望"
        return f"外盘白银 COMEX (GSR={gsr:.1f})" if abs(curr_w) > 0.005 else "外盘白银观望"

    # fx sleeve
    basis = float(macro_row.get("CNH_CNY_BASIS_BPS", 0.0)) if pd.notna(macro_row.get("CNH_CNY_BASIS_BPS", np.nan)) else 0.0
    if code in ("USDCNY", "USDCNH"):
        if curr_w > 0.005:
            return f"多美元/空人民币主核 (离在岸差 {basis:+.0f}bp)"
        if curr_w < -0.005:
            return f"多人民币/空美元主核 (离在岸差 {basis:+.0f}bp)"
        return f"人民币主核观望 (顺势回避逆风, 价差 {basis:+.0f}bp)"
    if curr_w > 0.005:
        return "G10 利差+动量多头腿"
    if curr_w < -0.005:
        return "G10 利差+动量空头腿"
    return "G10 货币观望"


def _describe_cn_bond_curve_stance(pm_curr: pd.Series, pm_prev: pd.Series, rv_curr: pd.Series, panel: MasterFICCPanel) -> str:
    """Summarize China Bond duration & curve term-structure tilt."""
    def _dur(s: pd.Series) -> float:
        return sum(float(s.get(c, 0.0)) * float(panel.instrument_meta.get(c, {}).get("mod_duration", 0.0)) for c in s.index)

    d_now = _dur(pm_curr)
    d_prev = _dur(pm_prev)
    d_chg = d_now - d_prev
    short_w = sum(float(pm_curr.get(c, 0.0)) for c in pm_curr.index if any(k in c for k in ("1Y", "3Y", "NCD")))
    belly_w = sum(float(pm_curr.get(c, 0.0)) for c in pm_curr.index if any(k in c for k in ("5Y", "7Y")))
    long_w = sum(float(pm_curr.get(c, 0.0)) for c in pm_curr.index if any(k in c for k in ("10Y", "30Y")))
    dur_act = "拉长久期" if d_chg > 0.15 else ("缩短久期" if d_chg < -0.15 else "维持久期")
    if belly_w >= max(short_w, long_w):
        shape = f"中端子弹/骑乘偏多 (短端{short_w:.0%}/中端{belly_w:.0%}/长超长{long_w:.0%})"
    elif long_w > short_w:
        shape = f"长端进攻扁平化 (短端{short_w:.0%}/中端{belly_w:.0%}/长超长{long_w:.0%})"
    else:
        shape = f"短端防御/陡峭化 (短端{short_w:.0%}/中端{belly_w:.0%}/长超长{long_w:.0%})"
    return f"目标久期 {d_now:.2f}y ({dur_act}, 变动{d_chg:+.2f}y); {shape}"


def _describe_cn_rv_stance(rv_curr: pd.Series, rv_prev: pd.Series) -> str:
    longs = [f"{c}({float(rv_curr[c]):+.0%})" for c in rv_curr.index if float(rv_curr[c]) > 0.01]
    shorts = [f"{c}({float(rv_curr[c]):+.0%})" for c in rv_curr.index if float(rv_curr[c]) < -0.01]
    changed = [c for c in rv_curr.index if abs(float(rv_curr[c]) - float(rv_prev.get(c, 0.0))) >= 0.02]
    tag = "今日调仓" if changed else "维持相对价值结构"
    return f"{tag}: 多[{', '.join(longs) or '无'}] vs 空[{', '.join(shorts) or '无'}]"


def _describe_ust_curve_stance(u_curr: pd.Series, u_prev: pd.Series, panel: MasterFICCPanel) -> str:
    def _dur(s: pd.Series) -> float:
        return sum(float(s.get(c, 0.0)) * float(panel.instrument_meta.get(c, {}).get("mod_duration", 0.0)) for c in s.index)

    d_now = _dur(u_curr)
    d_prev = _dur(u_prev)
    d_chg = d_now - d_prev
    short_u = float(u_curr.get("UST_2Y", 0.0)) + float(u_curr.get("UST_5Y", 0.0))
    long_u = float(u_curr.get("UST_10Y", 0.0)) + float(u_curr.get("UST_30Y", 0.0))
    if d_now > 0.5:
        bias = "多头久期"
    elif d_now < -0.5:
        bias = "空头久期防御"
    else:
        bias = "久期中性/曲线套利"
    if short_u > 0.05 and long_u < -0.05:
        curve = "2s10s 做陡 (多短空长)"
    elif short_u < -0.05 and long_u > 0.05:
        curve = "2s10s 做平 (空短多长)"
    elif short_u > 0 and long_u > 0:
        curve = f"全曲线等DV01做多 (2Y/5Y {short_u:+.0%}, 10Y/30Y {long_u:+.0%})"
    elif short_u < 0 and long_u < 0:
        curve = f"全曲线做空 (2Y/5Y {short_u:+.0%}, 10Y/30Y {long_u:+.0%})"
    else:
        curve = "曲线观望"
    return f"{bias} (等效久期 {d_now:+.2f}y, 变动{d_chg:+.2f}y); {curve}"


def inspect_daily_independent_signals(panel: MasterFICCPanel) -> IndependentSignalSnapshot:
    """Build complete Layer-1 independent signal table (all 35 instruments) & CN/US yield-curve panels."""
    as_of = str(panel.dates[-1].date())
    prev_dt = str(panel.dates[-2].date()) if len(panel.dates) >= 2 else as_of
    m_last = panel.macro.iloc[-1]
    lvl_last = panel.instrument_levels.iloc[-1]
    lvl_5d = panel.instrument_levels.iloc[max(0, len(panel.dates) - 6)]

    # 1. All-instrument independent Layer-1 signal rows (covering ALL instruments of every sleeve, incl. 0% 不操作!)
    sig_rows: list[dict[str, Any]] = []
    engine_rows: list[dict[str, Any]] = []

    for sk in ALL_SLEEVES:
        w_df = panel.sleeve_weights_by_inst[sk]
        raw_curr = w_df.iloc[-1].fillna(0.0)
        raw_prev = w_df.iloc[-2].fillna(0.0) if len(w_df) >= 2 else pd.Series(0.0, index=raw_curr.index)
        # Scope to sleeve's native tradable universe (plus any non-zero column if dynamically active)
        native_set = set(SLEEVE_NATIVE_UNIVERSE.get(sk, ()))
        eligible_cols = [
            c for c in raw_curr.index
            if (str(c) in native_set) or (abs(float(raw_curr[c])) > 0.005) or (abs(float(raw_prev.get(c, 0.0))) > 0.005)
        ]
        if not eligible_cols:
            eligible_cols = list(raw_curr.index)
        curr_s = raw_curr.loc[eligible_cols]
        prev_s = raw_prev.reindex(eligible_cols).fillna(0.0)

        n_long = int((curr_s > 0.005).sum())
        n_short = int((curr_s < -0.005).sum())
        n_flat = int((curr_s.abs() <= 0.005).sum())
        net_w = float(curr_s.sum())
        gross_w = float(curr_s.abs().sum())
        n_changed = int(((curr_s - prev_s).abs() >= 0.015).sum())

        if sk == "cn_bond_pm":
            stance = _describe_cn_bond_curve_stance(curr_s, prev_s, panel.sleeve_weights_by_inst["cn_bond_rv"].iloc[-1], panel)
            overall_dir = "做多" if net_w > 0.05 else ("做空" if net_w < -0.05 else "不操作")
        elif sk == "cn_bond_rv":
            stance = _describe_cn_rv_stance(curr_s, prev_s)
            overall_dir = "多空相对价值" if (n_long > 0 and n_short > 0) else _direction_cn(net_w)
        elif sk == "us_treasury":
            stance = _describe_ust_curve_stance(curr_s, prev_s, panel)
            overall_dir = "做多" if net_w > 0.05 else ("做空" if net_w < -0.05 else "不操作")
        elif sk == "gold":
            au_cny = float(curr_s.get("SHFE_AU", 0.0))
            au_usd = float(curr_s.get("XAU_USD", 0.0))
            prem = float(m_last.get("AU_PREMIUM_BPS", 0.0)) if pd.notna(m_last.get("AU_PREMIUM_BPS", np.nan)) else 0.0
            if au_cny * au_usd < -0.01:
                overall_dir = "内外盘套利 (多沪金/空外盘)" if au_cny > 0 else "内外盘套利 (空沪金/多外盘)"
            else:
                overall_dir = _direction_cn(net_w)
            stance = f"沪金 {au_cny:+.0%} / COMEX金 {au_usd:+.0%} (沪金溢价 {prem:+.0f}bp)"
        elif sk == "silver":
            ag_cny = float(curr_s.get("SHFE_AG", 0.0))
            ag_usd = float(curr_s.get("XAG_USD", 0.0))
            au_hedge = float(curr_s.get("XAU_USD", 0.0))
            gsr = float(m_last.get("GSR", 80.0)) if pd.notna(m_last.get("GSR", np.nan)) else 80.0
            overall_dir = _direction_cn(ag_cny + ag_usd)
            stance = f"沪银 {ag_cny:+.0%} / COMEX银 {ag_usd:+.0%} / 金银比对冲腿XAU {au_hedge:+.0%} (GSR={gsr:.1f})"
        else:
            cny_w = float(curr_s.get("USDCNY", 0.0)) + float(curr_s.get("USDCNH", 0.0))
            g10_l = [c for c in curr_s.index if c not in ("USDCNY", "USDCNH") and float(curr_s[c]) > 0.01]
            g10_s = [c for c in curr_s.index if c not in ("USDCNY", "USDCNH") and float(curr_s[c]) < -0.01]
            overall_dir = "多美元篮子" if (cny_w > 0 or len(g10_l) + len(g10_s) > 0) else "不操作"
            stance = f"人民币腿 {cny_w:+.0%}; G10 多[{','.join(g10_l) or '无'}] 空[{','.join(g10_s) or '无'}]"

        engine_rows.append({
            "sleeve": sk,
            "sleeve_cn": SLEEVE_CN_NAMES[sk],
            "champion_id": panel.champion_ids.get(sk, "N/A"),
            "overall_signal": overall_dir,
            "net_signal_pct": round(net_w * 100.0, 1),
            "gross_signal_pct": round(gross_w * 100.0, 1),
            "counts_desc": f"多{n_long} / 空{n_short} / 观望{n_flat}",
            "changed_today": n_changed,
            "structure_and_stance": stance,
        })

        for code in curr_s.index:
            cw = float(curr_s[code])
            pw = float(prev_s.get(code, 0.0))
            meta = panel.instrument_meta.get(str(code), {})
            lvl_val = float(lvl_last[code]) if code in lvl_last.index and pd.notna(lvl_last[code]) else np.nan
            sig_rows.append({
                "date": as_of,
                "report_group": str(meta.get("report_group", "其他")),
                "sub_category_cn": str(meta.get("sub_category_cn", sk)),
                "sleeve": sk,
                "code": str(code),
                "cn_name": str(meta.get("cn_name", code)),
                "latest_level": round(lvl_val, 4) if np.isfinite(lvl_val) else np.nan,
                "level_unit": str(meta.get("level_unit", "PX")),
                "signal_direction": _direction_cn(cw),
                "prev_signal_pct": round(pw * 100.0, 2),
                "curr_signal_pct": round(cw * 100.0, 2),
                "delta_signal_pct": round((cw - pw) * 100.0, 2),
                "signal_status": _signal_change_cn(pw, cw),
                "role_and_curve_note": _instrument_role_note(sk, str(code), meta, cw, m_last),
            })

    grp_rank = {g: i for i, g in enumerate(REPORT_GROUP_ORDER)}
    all_sig_df = pd.DataFrame(sig_rows)
    if len(all_sig_df):
        all_sig_df["_gr"] = all_sig_df["report_group"].map(lambda g: grp_rank.get(g, 99))
        all_sig_df["_act"] = (all_sig_df["signal_direction"] != "不操作").astype(int)
        all_sig_df = all_sig_df.sort_values(by=["_gr", "sleeve", "_act", "code"], ascending=[True, True, False, True]).drop(columns=["_gr", "_act"])

    # 2. Dedicated China Bond Yield Curve Term-Structure Panel (bucketed by Key Tenors)
    pm_c = panel.sleeve_weights_by_inst["cn_bond_pm"].iloc[-1].fillna(0.0)
    pm_p = panel.sleeve_weights_by_inst["cn_bond_pm"].iloc[-2].fillna(0.0) if len(panel.dates) >= 2 else pm_c
    rv_c = panel.sleeve_weights_by_inst["cn_bond_rv"].iloc[-1].fillna(0.0)
    rv_p = panel.sleeve_weights_by_inst["cn_bond_rv"].iloc[-2].fillna(0.0) if len(panel.dates) >= 2 else rv_c

    cn_buckets: list[tuple[str, str, list[str], list[str]]] = [
        ("1Y 短端", "CGB_1Y", ["CGB_1Y", "NCD_AAA_1Y"], []),
        ("2Y-3Y 中短端", "CGB_3Y", ["CGB_3Y", "CDB_3Y", "MTN_AAA_3Y", "MTN_AAp_3Y", "LGFV_AAp_3Y", "BANK_T2_AAA_3Y"], ["TS", "BANK_T2_AAA_3Y"]),
        ("5Y 腹地", "CGB_5Y", ["CGB_5Y", "CDB_5Y", "MTN_AAA_5Y", "MTN_AAp_5Y", "LGFV_AAp_5Y", "BANK_T2_AAA_5Y"], ["TF", "BANK_T2_AAA_5Y"]),
        ("7Y 骑乘点", "CGB_7Y", ["CGB_7Y", "CDB_7Y"], []),
        ("10Y 基准长端", "CGB_10Y", ["CGB_10Y", "CDB_10Y"], ["T"]),
        ("30Y 超长端", "CGB_30Y", ["CGB_30Y"], ["TL"]),
    ]
    cn_curve_rows: list[dict[str, Any]] = []
    for label, ref_col, pm_codes, rv_codes in cn_buckets:
        y_now = float(lvl_last[ref_col]) if ref_col in lvl_last.index and pd.notna(lvl_last[ref_col]) else np.nan
        y_5 = float(lvl_5d[ref_col]) if ref_col in lvl_5d.index and pd.notna(lvl_5d[ref_col]) else y_now
        dy_5d_bp = (y_now - y_5) * 100.0 if (np.isfinite(y_now) and np.isfinite(y_5)) else 0.0
        pm_w = sum(float(pm_c.get(c, 0.0)) for c in pm_codes)
        pm_dw = pm_w - sum(float(pm_p.get(c, 0.0)) for c in pm_codes)
        rv_w = sum(float(rv_c.get(c, 0.0)) for c in rv_codes)
        rv_dw = rv_w - sum(float(rv_p.get(c, 0.0)) for c in rv_codes)
        act_list = [f"{c}({float(pm_c[c]):+.0%})" for c in pm_codes if abs(float(pm_c.get(c, 0.0))) > 0.005]
        rv_list = [f"RV:{c}({float(rv_c[c]):+.0%})" for c in rv_codes if abs(float(rv_c.get(c, 0.0))) > 0.005]
        cn_curve_rows.append({
            "tenor_bucket": label,
            "ref_code": ref_col,
            "ytm_pct": round(y_now, 4) if np.isfinite(y_now) else np.nan,
            "chg_5d_bp": round(dy_5d_bp, 1),
            "pm_weight_pct": round(pm_w * 100.0, 1),
            "pm_delta_pct": round(pm_dw * 100.0, 1),
            "rv_weight_pct": round(rv_w * 100.0, 1),
            "rv_delta_pct": round(rv_dw * 100.0, 1),
            "term_structure_action": " + ".join(act_list + rv_list) if (act_list or rv_list) else "不操作 (空配该期限)",
        })

    # 3. Dedicated US Treasury Yield Curve Term-Structure Panel (2Y / 5Y / 10Y / 30Y)
    u_c = panel.sleeve_weights_by_inst["us_treasury"].iloc[-1].fillna(0.0)
    u_p = panel.sleeve_weights_by_inst["us_treasury"].iloc[-2].fillna(0.0) if len(panel.dates) >= 2 else u_c
    us_curve_rows: list[dict[str, Any]] = []
    for label, code in (("2Y 短端 (ZT)", "UST_2Y"), ("5Y 腹地 (ZF)", "UST_5Y"), ("10Y 基准 (ZN)", "UST_10Y"), ("30Y 超长 (ZB)", "UST_30Y")):
        y_now = float(lvl_last[code]) if code in lvl_last.index and pd.notna(lvl_last[code]) else np.nan
        y_5 = float(lvl_5d[code]) if code in lvl_5d.index and pd.notna(lvl_5d[code]) else y_now
        dy_5d_bp = (y_now - y_5) * 100.0 if (np.isfinite(y_now) and np.isfinite(y_5)) else 0.0
        uw = float(u_c.get(code, 0.0))
        udw = uw - float(u_p.get(code, 0.0))
        dur = float(panel.instrument_meta.get(code, {}).get("mod_duration", 0.0))
        us_curve_rows.append({
            "tenor_bucket": label,
            "code": code,
            "ytm_pct": round(y_now, 4) if np.isfinite(y_now) else np.nan,
            "chg_5d_bp": round(dy_5d_bp, 1),
            "signal_direction": _direction_cn(uw),
            "ust_weight_pct": round(uw * 100.0, 1),
            "ust_delta_pct": round(udw * 100.0, 1),
            "dv01_contrib_dur": round(uw * dur, 2),
            "signal_status": _signal_change_cn(float(u_p.get(code, 0.0)), uw),
        })

    return IndependentSignalSnapshot(
        as_of_date=as_of,
        prev_date=prev_dt,
        engine_summary_df=pd.DataFrame(engine_rows),
        all_signals_df=all_sig_df,
        cn_curve_panel_df=pd.DataFrame(cn_curve_rows),
        us_curve_panel_df=pd.DataFrame(us_curve_rows),
    )
