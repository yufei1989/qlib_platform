# -*- coding: utf-8 -*-
"""
股票池与指数映射 — 全局唯一数据源

key: 英文标识符 (用于 API/代码)
label: 中文名称 (用于 UI 显示)
index_code: 指数代码 (用于数据查询)
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class StockPool:
    key: str
    label: str
    index_code: str = ""


POOLS: Dict[str, StockPool] = {
    "csi300": StockPool("csi300", "沪深300", "000300.SH"),
    "csi500": StockPool("csi500", "中证500", "000905.SH"),
    "csi800": StockPool("csi800", "中证800", "000906.SH"),
    "csi1000": StockPool("csi1000", "中证1000", "000852.SH"),
    "gem": StockPool("gem", "创业板指", "399006.SZ"),
    "kechuang50": StockPool("kechuang50", "科创50", "000688.SH"),
    "all": StockPool("all", "全A股", ""),
}

POOL_BY_KEY: Dict[str, StockPool] = {p.key: p for p in POOLS.values()}
POOL_BY_LABEL: Dict[str, StockPool] = {p.label: p for p in POOLS.values()}
POOL_LABELS: List[str] = [p.label for p in POOLS.values()]
POOL_KEYS: List[str] = [p.key for p in POOLS.values()]
POOL_OPTIONS: Dict[str, str] = {p.key: p.label for p in POOLS.values()}  # UI 下拉用
