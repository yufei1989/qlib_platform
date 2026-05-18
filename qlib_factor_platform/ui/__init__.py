# -*- coding: utf-8 -*-
"""
用户界面模块
"""

from .data_page import show_data_page
from .factor_page import show_factor_page
from .analysis_page import show_analysis_page
from .backtest_page import show_backtest_page
from .signal_page import show_signal_page
from .train_page import show_train_page

__all__ = [
    "show_data_page",
    "show_factor_page",
    "show_analysis_page",
    "show_backtest_page",
    "show_signal_page",
    "show_train_page",
]