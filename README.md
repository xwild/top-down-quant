# top-down-quant

自上而下三层量化策略框架。

## 架构

```
L1 风格择时  →  L2 行业精选  →  L3 个股选择
```

- **L1** 分析当前/预测强势风格（size/momentum/growth/volatility 等 7 维 Barra 风格）
- **L2** 在强势风格下精选行业（趋势 + NBS 产能 + 风格匹配三维打分）
- **L3** 在精选行业中选股（Alpha360 ML + 风格匹配 + 基本面 + 技术面）

## 数据依赖

复用 `../alpha-space` 的数据缓存（`data/cache/`）和 Qlib 二进制数据（`data/qlib_data/`）。
需先在 alpha-space 中执行：
```bash
python scripts/sync_stock_multi_factor.py
python scripts/sync_qlib_data.py
python scripts/build_sw_l1_mapping.py
```

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 回测
python scripts/run_backtest.py --start 20240101

# 参数寻优
python scripts/run_optimizer.py --start 20240101

# 仅查看当期决策
python scripts/run_backtest.py --dry-run
```

## 目录结构

```
config.py           配置（路径、参数默认值）
data_source/        数据加载（从 alpha-space 复制）
engine/             回测引擎
layers/
  market/
    style_timing.py   L1 风格择时
  industry/
    industry_selector.py  L2 行业精选
  stock/
    stock_picker.py   L3 个股选择
strategy/
  top_down_strategy.py  三层串联 Strategy
  param_optimizer.py    参数寻优
scripts/
  sync_data.py      数据同步
  run_backtest.py   回测入口
  run_optimizer.py  参数寻优入口
report/
  html_report.py    HTML 报告生成
```
