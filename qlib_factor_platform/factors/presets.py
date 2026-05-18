# -*- coding: utf-8 -*-
"""
预置因子库
"""

import pandas as pd
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)


class PresetFactors:
    """预置因子库"""
    
    def __init__(self):
        """初始化预置因子库"""
        self.factor_categories = {
            "价格因子": self._get_price_factors(),
            "成交量因子": self._get_volume_factors(),
            "技术指标因子": self._get_technical_factors(),
            "动量因子": self._get_momentum_factors(),
            "波动率因子": self._get_volatility_factors(),
            "Alpha158因子": self._get_alpha158_factors(),
            "Alpha360因子": self._get_alpha360_factors()
        }
    
    def _get_price_factors(self) -> Dict[str, Dict[str, Any]]:
        """价格因子"""
        return {
            "MA5": {
                "name": "5日移动平均",
                "expression": "Mean($close, 5)",
                "description": "收盘价的5日移动平均",
                "category": "价格因子",
                "direction": "正向"
            },
            "MA10": {
                "name": "10日移动平均",
                "expression": "Mean($close, 10)",
                "description": "收盘价的10日移动平均",
                "category": "价格因子",
                "direction": "正向"
            },
            "MA20": {
                "name": "20日移动平均",
                "expression": "Mean($close, 20)",
                "description": "收盘价的20日移动平均",
                "category": "价格因子",
                "direction": "正向"
            },
            "MA60": {
                "name": "60日移动平均",
                "expression": "Mean($close, 60)",
                "description": "收盘价的60日移动平均",
                "category": "价格因子",
                "direction": "正向"
            },
            "PRICE_POS": {
                "name": "价格位置",
                "expression": "($close-Min($low, 20))/(Max($high, 20)-Min($low, 20)+1e-12)",
                "description": "当前价格在20日高低点区间的相对位置",
                "category": "价格因子",
                "direction": "正向"
            },
            "HIGH_LOW_RATIO": {
                "name": "高低价比率",
                "expression": "$high/($low+1e-12)",
                "description": "当日最高价与最低价的比率",
                "category": "价格因子",
                "direction": "正向"
            },
            "CLOSE_OPEN_RATIO": {
                "name": "收盘开盘比",
                "expression": "$close/($open+1e-12)",
                "description": "收盘价与开盘价的比率",
                "category": "价格因子",
                "direction": "正向"
            }
        }
    
    def _get_volume_factors(self) -> Dict[str, Dict[str, Any]]:
        """成交量因子"""
        return {
            "VOL_MA5": {
                "name": "5日成交量均值",
                "expression": "Mean($volume, 5)",
                "description": "成交量的5日移动平均",
                "category": "成交量因子",
                "direction": "正向"
            },
            "VOL_MA10": {
                "name": "10日成交量均值",
                "expression": "Mean($volume, 10)",
                "description": "成交量的10日移动平均",
                "category": "成交量因子",
                "direction": "正向"
            },
            "VOL_MA20": {
                "name": "20日成交量均值",
                "expression": "Mean($volume, 20)",
                "description": "成交量的20日移动平均",
                "category": "成交量因子",
                "direction": "正向"
            },
            "VOL_RATIO": {
                "name": "成交量比率",
                "expression": "$volume/(Mean($volume, 20)+1e-12)",
                "description": "当日成交量与20日均值之比",
                "category": "成交量因子",
                "direction": "正向"
            },
            "VOL_STD": {
                "name": "成交量标准差",
                "expression": "Std($volume, 20)",
                "description": "20日成交量的标准差",
                "category": "成交量因子",
                "direction": "正向"
            },
            "PRICE_VOLUME": {
                "name": "价量相关性",
                "expression": "Corr($close, $volume, 20)",
                "description": "20日内收盘价与成交量的相关系数",
                "category": "成交量因子",
                "direction": "正向"
            }
        }
    
    def _get_technical_factors(self) -> Dict[str, Dict[str, Any]]:
        """技术指标因子"""
        return {
            "RSI": {
                "name": "相对强弱指标",
                "expression": "(Sum(Greater($close-Ref($close, 1), 0), 14))/(Sum(Abs($close-Ref($close, 1)), 14)+1e-12)",
                "description": "14日相对强弱指标",
                "category": "技术指标因子",
                "direction": "正向"
            },
            "MACD": {
                "name": "MACD指标",
                "expression": "Mean($close, 12)-Mean($close, 26)",
                "description": "MACD快线减慢线",
                "category": "技术指标因子",
                "direction": "正向"
            },
            "BOLL_UPPER": {
                "name": "布林带上轨",
                "expression": "Mean($close, 20)+2*Std($close, 20)",
                "description": "20日布林带上轨",
                "category": "技术指标因子",
                "direction": "正向"
            },
            "BOLL_LOWER": {
                "name": "布林带下轨",
                "expression": "Mean($close, 20)-2*Std($close, 20)",
                "description": "20日布林带下轨",
                "category": "技术指标因子",
                "direction": "正向"
            },
            "BOLL_POSITION": {
                "name": "布林带位置",
                "expression": "($close-(Mean($close, 20)-2*Std($close, 20)))/(4*Std($close, 20)+1e-12)",
                "description": "收盘价在布林带中的相对位置",
                "category": "技术指标因子",
                "direction": "正向"
            }
        }
    
    def _get_momentum_factors(self) -> Dict[str, Dict[str, Any]]:
        """动量因子"""
        return {
            "MOMENTUM_5": {
                "name": "5日动量",
                "expression": "Ref($close, -5)/$close-1",
                "description": "5日价格动量",
                "category": "动量因子",
                "direction": "正向"
            },
            "MOMENTUM_10": {
                "name": "10日动量",
                "expression": "Ref($close, -10)/$close-1",
                "description": "10日价格动量",
                "category": "动量因子",
                "direction": "正向"
            },
            "MOMENTUM_20": {
                "name": "20日动量",
                "expression": "Ref($close, -20)/$close-1",
                "description": "20日价格动量",
                "category": "动量因子",
                "direction": "正向"
            },
            "ACCELERATION": {
                "name": "价格加速度",
                "expression": "(Ref($close, -5)/Ref($close, -10)-1)/(Ref($close, -10)/Ref($close, -15)-1+1e-12)",
                "description": "价格变化的加速度",
                "category": "动量因子",
                "direction": "正向"
            },
            "TREND_STRENGTH": {
                "name": "趋势强度",
                "expression": "Slope($close, 20)/(Std($close, 20)+1e-12)",
                "description": "20日趋势强度",
                "category": "动量因子",
                "direction": "正向"
            }
        }
    
    def _get_volatility_factors(self) -> Dict[str, Dict[str, Any]]:
        """波动率因子"""
        return {
            "VOLATILITY_5": {
                "name": "5日波动率",
                "expression": "Std($close/Ref($close, 1)-1, 5)",
                "description": "5日收益率波动率",
                "category": "波动率因子",
                "direction": "负向"
            },
            "VOLATILITY_20": {
                "name": "20日波动率",
                "expression": "Std($close/Ref($close, 1)-1, 20)",
                "description": "20日收益率波动率",
                "category": "波动率因子",
                "direction": "负向"
            },
            "VOLATILITY_RATIO": {
                "name": "波动率比率",
                "expression": "Std($close/Ref($close, 1)-1, 5)/(Std($close/Ref($close, 1)-1, 20)+1e-12)",
                "description": "短期波动率与长期波动率之比",
                "category": "波动率因子",
                "direction": "正向"
            },
            "RANGE_VOLATILITY": {
                "name": "振幅波动率",
                "expression": "Std(($high-$low)/$open, 20)",
                "description": "20日振幅波动率",
                "category": "波动率因子",
                "direction": "负向"
            }
        }
    
    def _get_alpha158_factors(self) -> Dict[str, Dict[str, Any]]:
        """Alpha158因子 — 从 Qlib Alpha158 handler 动态获取完整 158 个因子"""
        try:
            from qlib.contrib.data.loader import Alpha158DL
            fields, names = Alpha158DL.get_feature_config()
        except Exception as e:
            logger.warning(f"无法从 Qlib 获取 Alpha158 因子列表: {e}")
            return {}

        factors = {}
        for name, expr in zip(names, fields):
            factors[name] = {
                "name": f"Alpha158-{name}",
                "expression": expr,
                "description": f"Alpha158 因子: {name}",
                "category": "Alpha158因子",
                "direction": "正向",
            }
        return factors
    
    def _get_alpha360_factors(self) -> Dict[str, Dict[str, Any]]:
        """Alpha360因子 — 从 Qlib Alpha360 handler 动态获取完整 360 个因子"""
        try:
            from qlib.contrib.data.loader import Alpha360DL
            fields, names = Alpha360DL.get_feature_config()
        except Exception as e:
            logger.warning(f"无法从 Qlib 获取 Alpha360 因子列表: {e}")
            return {}

        factors = {}
        for name, expr in zip(names, fields):
            factors[name] = {
                "name": f"Alpha360-{name}",
                "expression": expr,
                "description": f"Alpha360 因子: {name}",
                "category": "Alpha360因子",
                "direction": "正向",
            }
        return factors
    
    def get_all_factors(self) -> Dict[str, Dict[str, Any]]:
        """获取所有因子"""
        all_factors = {}
        for category, factors in self.factor_categories.items():
            all_factors.update(factors)
        return all_factors
    
    def get_factors_by_category(self, category: str) -> Dict[str, Dict[str, Any]]:
        """根据类别获取因子"""
        return self.factor_categories.get(category, {})
    
    def get_factor_expression(self, factor_name: str) -> Optional[str]:
        """获取因子表达式"""
        for category_factors in self.factor_categories.values():
            if factor_name in category_factors:
                return category_factors[factor_name]["expression"]
        return None
    
    def get_factor_info(self, factor_name: str) -> Optional[Dict[str, Any]]:
        """获取因子信息"""
        for category_factors in self.factor_categories.values():
            if factor_name in category_factors:
                return category_factors[factor_name]
        return None
    
    def get_categories(self) -> List[str]:
        """获取因子类别列表"""
        return list(self.factor_categories.keys())
    
    def search_factors(self, keyword: str) -> Dict[str, Dict[str, Any]]:
        """搜索因子"""
        results = {}
        keyword = keyword.lower()
        
        for category, factors in self.factor_categories.items():
            for factor_name, factor_info in factors.items():
                if (keyword in factor_name.lower() or 
                    keyword in factor_info["name"].lower() or
                    keyword in factor_info["description"].lower()):
                    results[factor_name] = factor_info
        
        return results
    
    def get_factor_list(self, category: Optional[str] = None) -> List[Dict[str, str]]:
        """获取因子列表"""
        factor_list = []
        
        if category:
            factors = self.factor_categories.get(category, {})
        else:
            factors = self.get_all_factors()
        
        for factor_name, factor_info in factors.items():
            factor_list.append({
                "name": factor_name,
                "display_name": factor_info["name"],
                "category": factor_info["category"],
                "description": factor_info["description"],
                "direction": factor_info["direction"]
            })
        
        return sorted(factor_list, key=lambda x: x["name"])
    
    def validate_factor_expression(self, expression: str) -> Dict[str, Any]:
        """验证因子表达式"""
        try:
            # 基本语法检查
            if not expression:
                return {"valid": False, "error": "表达式不能为空"}
            
            # 检查是否包含必要的字段
            required_fields = ["$close", "$open", "$high", "$low", "$volume"]
            has_field = any(field in expression for field in required_fields)
            
            if not has_field:
                return {"valid": False, "error": "表达式必须包含价格或成交量字段"}
            
            # 检查括号匹配
            if expression.count("(") != expression.count(")"):
                return {"valid": False, "error": "括号不匹配"}
            
            # 检查QLib操作符
            qlib_ops = ["Mean", "Std", "Ref", "Max", "Min", "Sum", "Corr", "Rank", "Quantile"]
            has_op = any(op in expression for op in qlib_ops)
            
            # 这里可以添加更复杂的验证逻辑
            return {
                "valid": True,
                "has_field": has_field,
                "has_operator": has_op,
                "message": "表达式语法正确"
            }
            
        except Exception as e:
            return {"valid": False, "error": f"验证失败: {str(e)}"}