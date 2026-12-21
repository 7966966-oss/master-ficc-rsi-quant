# Master FICC RSI & Shadow Reference Portfolio (`master-ficc-rsi-quant`)

统一大 FICC（**中债利率/信用/二永/国债期货 + 美国国债 2Y/5Y/10Y/30Y 期货 + 黄金内外盘 + 白银内外盘 + 外汇 USDCNY/USDCNH 与 G10**）三层联邦 6 子仓自进化量化系统与 **¥1.00 亿元人民币本位币有状态模拟参照组合 (Shadow OMS)**。

## 系统三层架构

1. **Layer 1: 跨引擎 6 子仓真实市场数据与独立信号底座 (`src/data/bridge.py`, `src/data/wind_backup.py`, `src/us_treasury/`)**
   - **100% 真实市场数据优先与本地 Wind EDB/WSQ 增强回填**: 自动校验与回填全部 15 条中债利率/国开/中票/城投/二永真实历史曲线、离岸 `USDCNH` (`M0290205`)、真实 10Y TIPS (`G0005428`) 与盘末 WSQ 实时快照，消除代理曲线拼缝断层与实盘延迟假溢价；实盘模式严格禁止静默退化到合成数据。
   - **债券大类 — 中债 (`cn_bond_pm`, `cn_bond_rv`)**: 隔离调用 `cn-bond-rsi-quant`（19 个中债现券与中金所国债期货 `TS/TF/T/TL` 标的），同时输出国债期货真实净价。
   - **债券大类 — 美国国债 (`us_treasury`)**: 实时美债曲线加载器（东方财富官方 2Y/5Y/10Y/30Y + Yahoo Finance `^IRX` 折算 BEY + Wind EDB 灾备校验，仅持久化原始未填充观测）、动态久期/凸性 CME 美债期货超额收益定价与分离式无符号展期成本，以及严格隔离于 `<= 2024-12-31` 的 Layer-1 美债 MAP-Elites RSI 引擎（4 标的 `UST_2Y/5Y/10Y/30Y`）。
   - **贵金属与外汇 (`gold`, `silver`, `fx`)**: 隔离调用 `global-ficc-rsi-quant`（COMEX + 上期所沪金/沪银含 13% 增值税因果平价 + `USDCNY/USDCNH` + G10 真实央行政策利差，12 标的），并执行零汇兑双重扭曲的人民币本位收益精确折算。

2. **Layer 2: 跨大类 6 子仓元配置 RSI 进化沙盒 (`src/engine/allocator_backtester.py`, `src/rsi/meta_rsi.py`, `src/engine/metrics.py`)**
   - **严格时间物理隔离**: 仅在 `2018-01-02 ~ 2024-12-31` 上演进风险预算，**`>= 2025-01-01` 模拟实盘窗物理不可见**。
   - **全链条防作弊与均衡风险门控**: 编译前强制 AST 沙盒审计 + 3 探针前缀截断零前视验证 + 2× 摩擦压测 + 经验跨试验 DSR + 全参数 ±10% 平台稳定性检验 + 单资产大类 `MRC <= 55%` 硬门控 + 精确盒式单纯形权重投影 + L3 跨代记忆 2.0。

3. **Layer 3: 有状态模拟参照组合 OMS 账本、盘前下单指令单与统一风险引擎 (`src/portfolio/`)**
   - **统一严格因果 `shift(1)` 执行与 T+1 实盘下单指令单 (`pending_orders_next_day.csv`)**: `T-1` 收盘信号在 `T` 日开盘按跨子仓净额执行（休市交易所与单边休市跨市场套利腿自动冻结，零周末成交），`T` 日收盘信号产出含实盘取整手数/面值与预估滑点的 `T+1` 净额盘前指令单。
   - **独立资产负债表与流量复式核对**: 显式追踪现金余额、现券本金、衍生品逐日盯市变动保证金（杜绝空头亏损加仓失真）、ACT/365 互斥 `DR007/R007` 计息与融券费，逐日断言 `BS == Flow` 残差 `< ¥0.01`。
   - **动态实盘手数折算与精准外汇美元敞口**: 按实时合约价格与物理乘数（`SHFE_AU` 1000克/手、`SHFE_AG` 15千克/手、`XAU_USD` 100盎司/手、`XAG_USD` 5000盎司/手、`EURUSD/GBPUSD/AUDUSD` 100万基础货币/手等）折算手数；外汇净权重与 Delta 严格按 `FX_USD_SIGN` 汇总。
   - **前瞻持仓模拟 VaR/MRC 与 6 大联合压力测试**: 基于当前实际持仓的 250 日历史模拟 VaR/CVaR 与持仓 MRC%，覆盖 4 大历史危机 + 2 大对抗情景（含债券二阶凸性与汇兑联动）。

## 快速运行命令

```bash
# 1. 检测本地 Wind API (EDB + WSQ) 连通性与最新日期
.venv/bin/python src/cli.py test-wind

# 2. 全流程运行: 实时拉取美债 + 桥接双引擎 + Wind回填 + 美债L1 RSI + 6子仓元配置RSI + 2025至今模拟组合回放
.venv/bin/python src/cli.py run-master --generations 5 --candidates 3 --ust-generations 3 --capital-cny 100000000 --shadow-start 2025-01-01 --fresh

# 3. 单独重进化美债 L1 冠军（保留 Layer-2 元配置档案）
.venv/bin/python src/cli.py run-master --evolve-ust --ust-generations 4

# 4. 日常日终增量推进模拟组合（幂等追加新交易日、保留历史流水、产出 T+1 盘前下单指令单）
.venv/bin/python src/cli.py daily-step

# 5. 如需按历史某日截断复现或全量重算账本
.venv/bin/python src/cli.py daily-step --as-of-date 2026-12-07 --rebuild-ledger

# 6. 实盘组合 vs 模拟参照组合对标分析 (支持日频/周频/月频/不规则净值)
.venv/bin/python src/cli.py compare-real --real-nav-csv templates/real_portfolio_nav_template.csv

# 7. 运行单元测试套件
.venv/bin/pytest -v
```

## 核心账本与报告产物

- `outputs/reports/MASTER_FICC_DAILY_BRIEF.md`: 一页式大 FICC 日终 CIO 简报（含数据新鲜度横幅、全品种独立信号、分类持仓汇总与 T+1 盘前下单指令单，同步归档至 `outputs/daily/YYYY-MM-DD/`）
- `outputs/reports/SHADOW_PORTFOLIO_REPORT.md`: ¥1.00 亿模拟参照组合全量绩效、独立复式核对、分类持仓、每日变化明细、6 大压力测试与流水报告
- `outputs/reports/master_ficc_allocator_report.md`: Layer-2 6 子仓跨资产元配置 RSI 进化与协同效应报告
- `outputs/portfolio/pending_orders_next_day.csv`: **T+1 实盘盘前净额下单指令单**（跨子仓轧差，含精确手数/取整手数/预估滑点）
- `outputs/portfolio/daily_independent_signals.csv`: 当日全品种独立 RSI 策略信号清单（含组合目标权重、当前实持与数据新鲜度）
- `outputs/portfolio/cn_yield_curve_term_structure.csv` & `us_yield_curve_term_structure.csv`: 中债与美债曲线期限结构面板
- `outputs/portfolio/categorized_positions_summary.csv` & `positions_snapshot.csv`: 分类持仓汇总与分组在途明细
- `outputs/portfolio/daily_category_changes.csv` & `daily_position_changes.csv`: 每日大类变化（含资金融资勾稽行）与逐标的变化全量审计账本
- `outputs/portfolio/daily_nav_history.csv` & `trades_ledger.csv` & `state.json`: 每日净值曲线、成交指令流水与可增量续跑的组合状态
