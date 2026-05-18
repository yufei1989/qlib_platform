# -*- coding: utf-8 -*-
"""
股票代码格式转换工具

统一 A 股代码在三种格式之间的转换:
  1. 原始格式:   000001.SZ / 600000.SH
  2. 纯数字格式:  000001 / 600000
  3. Qlib 格式:   SZ000001 / SH600000
"""


def to_clean_code(symbol: str) -> str:
    """'000001.SZ' → '000001', 'SH600000' → '600000'"""
    if symbol.endswith(".SH"):
        return symbol[:-3]
    if symbol.endswith(".SZ"):
        return symbol[:-3]
    if symbol.startswith("SH") and len(symbol) == 8:
        return symbol[2:]
    if symbol.startswith("SZ") and len(symbol) == 8:
        return symbol[2:]
    return symbol


def to_qlib_symbol(symbol: str) -> str:
    """'000001.SZ' → 'SZ000001', '600000.SH' → 'SH600000'"""
    if symbol.endswith(".SH"):
        return "SH" + symbol[:-3]
    if symbol.endswith(".SZ"):
        return "SZ" + symbol[:-3]
    return symbol


def to_dot_format(symbol: str) -> str:
    """'SZ000001' → '000001.SZ', 'SH600000' → '600000.SH'"""
    if symbol.startswith("SH") and len(symbol) == 8:
        return symbol[2:] + ".SH"
    if symbol.startswith("SZ") and len(symbol) == 8:
        return symbol[2:] + ".SZ"
    return symbol
