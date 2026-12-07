# Master FICC RSI & Shadow Reference Portfolio (`master-ficc-rsi-quant`)

统一大 FICC（**中债利率/信用/二永/国债期货 + 黄金内外盘 + 白银内外盘 + 外汇 USDCNY 与 G10**）三层联邦自进化量化系统与 **¥1.00 亿元人民币本位币有状态模拟参照组合 (Shadow OMS)**。

## 系统三层架构

1. **Layer 1: 跨引擎 5 子仓独立信号底座 (`src/data/bridge.py`)**
   - 通过隔离的子进程分别调用 sibling 引擎的独立虚拟环境提取最新因果信号、31 个底层品种日度收益/票息 Carry 与宏观仪表盘（零依赖冲突、零回填、节假日收益严格置 0）：
     - `cn_bond_pm` / `cn_bond_rv`: 来自 `cn-bond-rsi-quant`（CFETS 75 条估值曲线 + 中债登 + FR007 IRS + 中金所国债期货）
     - `gold` / `silver` / `fx`: 来自 `global-ficc-rsi-quant`（COMEX + 上期所沪金/沪银含 13% 增值税平价 + USDCNY/USDCNH + G10 真实央行政策利差）

2. **Layer 2: 跨大类元配置 RSI 进化沙盒 (`src/engine/allocator_backtester.py`, `src/rsi/meta_rsi.py`)**
   - **严格时间物理隔离**: 仅在 `2018-01-02 ~ 2024-12-31`（Dev + Walk-Forward）上演进风险预算配权，**`>= 2025-01-01` 模拟实盘窗物理不可见**。
   - **四重防作弊门控**: AST 静态审计 + 3 探针前缀截断零前视证明 + 2× 摩擦压测 + Bailey & López de Prado DSR + ±10% 参数平台稳定性校验。
   - **全天候风险预算**: 锚定 `6%-8%` 目标年化波动率（默认 `7.0%`），精确计入期货/外汇低保证金释放的闲置现金 `DR007 - 20bp` 利息。
   - **L3 跨代记忆 2.0**: 永久铁律不可淘汰 + 无状态指数 EMA 算子权重。

3. **Layer 3: 有状态模拟参照组合 OMS 账本与统一风险引擎 (`src/portfolio/shadow_oms.py`, `src/portfolio/risk_engine.py`)**
   - **严格 T-1 信号 -> T 日模拟成交**: 输出逐笔 `OPEN_LONG` / `OPEN_SHORT` / `ADD` / `TRIM` / `CLOSE` / `FLIP_TO_LONG` / `FLIP_TO_SHORT` 指令单、移动加权平均成本、已实现与未实现盈亏拆分、R007 回购融资成本、DR007 闲置利息与逐品种滑点。
   - **精确复式会计核对**: 每日强制校验 `期末净资产 == 期初本金 + 累计已实现 + 当前浮盈 + 闲置利息 - 回购成本 - 累计滑点`（误差 `¥0.00`）。
   - **统一跨资产风控**: 95%/99% 日 VaR & CVaR、中债总 DV01 & 组合久期、金银/USDCNY 净 Delta、5×5 跨子仓相关性、边际风险贡献 (MRC%)、以及 **4 大跨资产同步极端压力测试**。
   - **实盘参照系对标 (`compare-real`)**: 输入实盘每日净值 CSV，一键输出 Active Alpha、Tracking Error、Information Ratio 与最大相对回撤。

## 快速运行命令

```bash
# 1. 全流程运行: 跨引擎信号桥接 + 5代元配置RSI (<=2024) + 2025-2026 ¥1.00亿模拟组合回放
.venv/bin/python src/cli.py run-master --generations 5 --candidates 3 --capital-cny 100000000 --shadow-start 2025-01-01 --fresh

# 2. 日常盘后/盘前更新模拟组合与 CIO 每日简报
.venv/bin/python src/cli.py daily-step

# 3. 实盘组合 vs 模拟参照组合对标分析
.venv/bin/python src/cli.py compare-real --real-nav-csv templates/real_portfolio_nav_template.csv

# 4. 运行单元测试套件
.venv/bin/pytest -v
```

## 核心输出产物

- `outputs/reports/MASTER_FICC_DAILY_BRIEF.md`: 一页式大 FICC CIO 每日简报（同期归档至 `outputs/daily/YYYY-MM-DD/`）
- `outputs/reports/SHADOW_PORTFOLIO_REPORT.md`: ¥1.00 亿模拟参照组合全量绩效、复式损益、持仓明细、压力测试与流水报告
- `outputs/reports/master_ficc_allocator_report.md`: Layer-2 跨资产元配置 RSI 进化与协同效应报告
- `outputs/portfolio/daily_nav_history.csv`: 每日净值、收益、杠杆与五子仓日盈亏历史
- `outputs/portfolio/trades_ledger.csv`: 逐笔开关仓与调仓指令流水账本
- `outputs/portfolio/positions_snapshot.csv` & `state.json`: 最新在途持仓快照与组合状态
