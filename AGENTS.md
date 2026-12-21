# Master FICC RSI — 项目执行守则（支持本地与 Antigravity Remote Agent 云端闭环）

本项目是统一大 FICC（**中债 + 美国国债 + 黄金 + 白银 + 外汇**）三层自进化量化（RSI）投研与 **¥1.00 亿元人民币模拟参照组合**主控仓库。

## 1. 三仓库联邦拓扑

在本地和 Remote Agent 云端工作区中，推荐将三座私有仓库（同一 GitHub 账号 `7966966-oss`）挂载在同一项目下作为同级目录：
- `master-ficc-rsi-quant`（主控仓：Layer-1 美债 RSI + Layer-2 6 子仓元配置 + Layer-3 有状态 OMS 复式账本）
- `cn-bond-rsi-quant`（子仓：中债纯多头配置 `cn_bond_pm` + 中债期货/二永相对价值 `cn_bond_rv`）
- `global-ficc-rsi-quant`（子仓：黄金 `gold` + 白银 `silver` + 外汇 `fx`）

若目录不在默认同级路径，可通过环境变量 `CN_BOND_ROOT` 与 `GLOBAL_FICC_ROOT`（或 CLI 参数 `--cn-bond-root` / `--global-ficc-root`）覆盖。

## 2. 云端环境初始化与日终闭环命令

- **首次初始化**（`.agents/environment.json` 自动触发）：
  ```bash
  bash scripts/setup_cloud_env.sh
  ```
  自动创建 `.venv`、安装 `requirements-cloud.txt`，并将 `data_seed/` 中的历史基线曲线无损导入 `data_cache/`（不会覆盖已有更新缓存）。
- **日终更新（单跑不推 Git）**：
  ```bash
  bash scripts/cloud_daily_run.sh --no-wind
  ```
- **日终闭环（刷新数据 + 复式残差校验 + 自动提交推送 `outputs/` 回 GitHub）**：
  ```bash
  bash scripts/cloud_daily_run.sh --no-wind --git-sync
  ```

## 3. 数据源主备与云端容灾

- **中债**：AkShare 中债登曲线 + CFETS 75 条收盘曲线 + FR007 IRS + 中金所国债期货；本机有 Wind 时自动用 Wind EDB/WSQ 增强，云端无 Wind 时自动衔接 `data_seed/` 历史曲线 + 当日最新公开数据。
- **美债**：东方财富 CMT + Yahoo Finance + **FRED 官方联邦储备 H.15 CMT**（`DGS3MO/DGS2/DGS5/DGS10/DGS30`，云端海外网络自动兜底）+ 本机 Wind EDB 备用。
- **全球 FICC**：Yahoo Finance + FRED + AkShare 上期所沪金/沪银与央行利率；云端自动避免过期 Wind 种子覆盖新交易日实时报价。

## 4. 铁律与日终简报四段式展示结构

- **严禁数据泄漏**：因子/策略/元配置 RSI 进化必须严格物理隔离于 `<= 2024-12-31`，`>= 2025-01-01` 仅作 100% 样本外模拟组合实盘检验，绝不窥视或调参。
- **严禁复式记账漂移**：每次运行后 `outputs/portfolio/state.json` 中 `accounting_residual_cny` 与 `max_daily_residual_cny` 必须保持 `¥0.0000`。
- **日终简报展示顺序**：
  1. 中美大 FICC 统一宏观仪表盘与风险灯
  2. 当日各标的独立 RSI 策略信号与中债/美债收益率曲线期限结构调整
  3. ¥1.00 亿模拟参照组合净值、复式核对与四大类分类持仓汇总
  4. 当日分类与逐标的持仓变化明细、T+1 预交易指令单与止盈止损预警
- **排版规范**：输出简洁专业的机构固收与 FICC 交易台中文报告，美元金额若出现 `$` 请转义为 `\$` 或使用 `USD`。
