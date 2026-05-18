# TODO

## 复权因子修复

**问题**：Mootdx `bars()` 返回未复权收盘价，`data/manager.py:1093` 硬编码 `df["factor"] = 1.0`。除权除息日涨跌幅异常（如 SH688498 2026-05-18 显示 -32%）。

**方案**：
1. `data/manager.py:1093` — 用 `mootdx.utils.factor.fq_factor()` 获取复权因子，`mootdx.tools.reversion.factor_reversion()` 应用到 OHLCV
2. 改完后重新运行「初始化 / 重建 Qlib 数据」

**相关文件**：`data/manager.py:1078-1093`、`signal/engine.py:483-484`