# -*- coding: utf-8 -*-
"""
辅助函数模块
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
import logging
from datetime import datetime, timedelta
import re

logger = logging.getLogger(__name__)


def calculate_returns(
    prices: pd.Series,
    method: str = "simple",
    period: int = 1
) -> pd.Series:
    """
    计算收益率
    
    Args:
        prices: 价格序列
        method: 计算方法 ("simple", "log")
        period: 周期
        
    Returns:
        收益率序列
    """
    try:
        if method == "simple":
            return prices.pct_change(period)
        elif method == "log":
            return np.log(prices / prices.shift(period))
        else:
            raise ValueError(f"不支持的收益率计算方法: {method}")
            
    except Exception as e:
        logger.error(f"计算收益率失败: {e}")
        return pd.Series()


def safe_divide(
    numerator: Union[int, float],
    denominator: Union[int, float],
    default: float = 0.0,
    epsilon: float = 1e-12
) -> float:
    """
    安全除法
    
    Args:
        numerator: 分子
        denominator: 分母
        default: 默认值
        epsilon: 极小值
        
    Returns:
        除法结果
    """
    try:
        if abs(denominator) < epsilon:
            return default
        return numerator / denominator
        
    except Exception as e:
        logger.error(f"安全除法失败: {e}")
        return default


def calculate_max_drawdown(values: pd.Series) -> float:
    """
    计算最大回撤
    
    Args:
        values: 净值序列
        
    Returns:
        最大回撤
    """
    try:
        peak = values.expanding().max()
        drawdown = (values - peak) / peak
        return drawdown.min()
        
    except Exception as e:
        logger.error(f"计算最大回撤失败: {e}")
        return 0.0


def calculate_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> float:
    """
    计算夏普比率
    
    Args:
        returns: 收益率序列
        risk_free_rate: 无风险利率
        periods_per_year: 年化周期数
        
    Returns:
        夏普比率
    """
    try:
        excess_returns = returns - risk_free_rate / periods_per_year
        
        if excess_returns.std() == 0:
            return 0.0
            
        return excess_returns.mean() / excess_returns.std() * np.sqrt(periods_per_year)
        
    except Exception as e:
        logger.error(f"计算夏普比率失败: {e}")
        return 0.0


def calculate_information_ratio(
    excess_returns: pd.Series,
    periods_per_year: int = 252
) -> float:
    """
    计算信息比率
    
    Args:
        excess_returns: 超额收益序列
        periods_per_year: 年化周期数
        
    Returns:
        信息比率
    """
    try:
        if excess_returns.std() == 0:
            return 0.0
            
        return excess_returns.mean() / excess_returns.std() * np.sqrt(periods_per_year)
        
    except Exception as e:
        logger.error(f"计算信息比率失败: {e}")
        return 0.0


def calculate_calmar_ratio(
    returns: pd.Series,
    periods_per_year: int = 252
) -> float:
    """
    计算卡尔玛比率
    
    Args:
        returns: 收益率序列
        periods_per_year: 年化周期数
        
    Returns:
        卡尔玛比率
    """
    try:
        annual_return = (1 + returns).prod() ** (periods_per_year / len(returns)) - 1
        max_drawdown = calculate_max_drawdown((1 + returns).cumprod())
        
        if max_drawdown == 0:
            return 0.0
            
        return annual_return / abs(max_drawdown)
        
    except Exception as e:
        logger.error(f"计算卡尔玛比率失败: {e}")
        return 0.0


def winsorize_series(
    data: pd.Series,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99
) -> pd.Series:
    """
    缩尾处理
    
    Args:
        data: 数据序列
        lower_quantile: 下分位数
        upper_quantile: 上分位数
        
    Returns:
        缩尾处理后的序列
    """
    try:
        lower_bound = data.quantile(lower_quantile)
        upper_bound = data.quantile(upper_quantile)
        
        return data.clip(lower_bound, upper_bound)
        
    except Exception as e:
        logger.error(f"缩尾处理失败: {e}")
        return data


def standardize_series(data: pd.Series) -> pd.Series:
    """
    标准化序列
    
    Args:
        data: 数据序列
        
    Returns:
        标准化后的序列
    """
    try:
        mean_val = data.mean()
        std_val = data.std()
        
        if std_val == 0:
            return data - mean_val
            
        return (data - mean_val) / std_val
        
    except Exception as e:
        logger.error(f"标准化序列失败: {e}")
        return data


