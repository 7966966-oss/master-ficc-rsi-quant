# Master FICC RSI & Shadow Reference Portfolio (`master-ficc-rsi-quant`)

统一大 FICC（**中债利率/信用/二永/国债期货 + 美国国债 2Y/5Y/10Y/30Y 期货 + 黄金内外盘 + 白银内外盘 + 外汇 USDCNY 与 G10**）三层联邦 6 子仓自进化量化系统与 **¥1.00 亿元人民币本位币有状态模拟参照组合 (Shadow OMS)**。

## 系统三层架构

1. **Layer 1: 跨引擎 6 子仓独立信号底座 (`src/data/bridge.py`, `src/us_treasury/`)**
   - **债券大类 — 中债 (`cn_bond_pm`, `cn_bond_rv`)**: 隔离调用 `cn-bond-rsi-quant`（CFETS 75 条估值曲线 + 中债登 + FR007 IRS + 中金所国债期货，19 标的）。
   - **债券大类 — 美国国债 (`us_treasury`)**: 原生构建实时美债曲线加载器（东方财富 `bond_zh_us_yield_em` 官方 2Y/5Y/10Y/30Y + Yahoo Finance `^IRX` 3M 融资基准与交叉校验）、精确 CME 美债期货 Carry+滚降+久期+凸性超额收益定价，以及严格隔离于 `<= 2024-12-31` 的 Layer-1 美债 MAP-Elites RSI 引擎（4 标的 `UST_2Y/5Y/10Y/30Y`）。
   - **贵金属与外汇 (`gold`, `silver`, `fx`)**: 隔离调用 `global-ficc-rsi-quant`（COMEX + 上期所沪金/沪银含 13% 增值税平价 + USDCNY/USDCNH + G10 真实央行政策利差，12 标的）。

2. **Layer 2: 跨大类 6 子仓元配置 RSI 进化沙盒 (`src/engine/allocator_backtester.py`, `src/rsi/meta_rsi.py`)**
   - **严格时间物理隔离**: 仅在 `2018-01-02 ~ 2024-12-31` 上演进风险预算，**`>= 2025-01-01` 模拟实盘窗物理不可见**。
   - **四重防作弊门控**: AST 静态审计 + 3 探针前缀截断零前视证明 + 2× 摩擦压测 + DSR + ±10% 参数平台稳定性校验 + L3 跨代记忆 2.0。

3. **Layer 3: 有状态模拟参照组合 OMS 账本与统一风险引擎 (`src/portfolio/shadow_oms.py`, `src/portfolio/risk_engine.py`)**
   - **分类持仓明细 (`categorized_positions_summary.csv` & `positions_snapshot.csv`)**: 按 `债券-中债`（含国债政金/信用二永/国债期货子类）、`债券-美债`（CME UST）、`债券大类小计 (中债+美债)`、`贵金属-黄金`、`贵金属-白银`、`外汇` 与 `全组合总计` 结构化归类。
   - **每日变化明细 (`daily_category_changes.csv` & `daily_position_changes.csv`)**: 逐日记录每个资产大类与每一笔持仓的昨日权重 -> 今日权重、净变幅、净成交额、当日盯市盈亏、Carry、滑点与具体动作（`HOLD/OPEN/ADD/TRIM/CLOSE/FLIP`）。
   - **精准复式记账与统一风控**: 每日强制校验复式会计恒等式（残差 `¥0.0000`），实时输出 95%/99% 日 VaR & CVaR、中债 DV01、美债 DV01、金银/USDCNY Delta 与 4 大跨资产同步极端压力测试。

## 快速运行命令

```bash
# 1. 全流程运行: 实时拉取美债 + 桥接双引擎 + 美债L1 RSI + 6子仓元配置RSI + 2025至今模拟组合回放
.venv/bin/python src/cli.py run-master --generations 5 --candidates 3 --ust-generations 3 --capital-cny 100000000 --shadow-start 2025-01-01 --fresh

# 2. 日常日终更新模拟组合、分类持仓与每日变化明细
.venv/bin/python src/cli.py daily-step

# 3. 实盘组合 vs 模拟参照组合对标分析 (支持日频/周频/月频净值)
.venv/bin/python src/cli.py compare-real --real-nav-csv templates/real_portfolio_nav_template.csv

# 4. 运行单元测试套件
.venv/bin/pytest -v
```

## 核心账本与报告产物

- `outputs/reports/MASTER_FICC_DAILY_BRIEF.md`: 一页式大 FICC 日终 CIO 简报（同步归档至 `outputs/daily/YYYY-MM-DD/`）
- `outputs/reports/SHADOW_PORTFOLIO_REPORT.md`: ¥1.00 亿模拟参照组合全量绩效、分类持仓、每日变化明细、压力测试与流水报告
- `outputs/reports/master_ficc_allocator_report.md`: Layer-2 6 子仓跨资产元配置 RSI 进化与协同效应报告
- `outputs/portfolio/categorized_positions_summary.csv` & `positions_snapshot.csv`: 分类持仓汇总与分组明细
- `outputs/portfolio/daily_category_changes.csv` & `daily_position_changes.csv`: 每日大类变化与逐标的变化全量审计账本
- `outputs/portfolio/daily_nav_history.csv` & `trades_ledger.csv` & `state.json`: 每日净值曲线、成交指令流水与组合状态
