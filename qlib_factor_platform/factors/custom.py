# -*- coding: utf-8 -*-
"""
自定义因子模块
"""

import ast
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
import re

logger = logging.getLogger(__name__)


class CustomFactor:
    """自定义因子类"""
    
    def __init__(self):
        """初始化自定义因子"""
        self.custom_factors = {}
        self.factor_templates = self._get_factor_templates()
    
    def _get_factor_templates(self) -> Dict[str, Dict[str, Any]]:
        """获取因子模板"""
        return {
            "动量因子模板": {
                "name": "N日动量因子",
                "expression": "Ref($close, {n})/$close - 1",
                "description": "计算N日前的价格相对于当前价格的变化率",
                "parameters": {
                    "n": {
                        "type": "int",
                        "default": 5,
                        "min": 1,
                        "max": 60,
                        "description": "回看天数"
                    }
                }
            },
            "均值回归因子模板": {
                "name": "均值回归因子",
                "expression": "($close - Mean($close, {n}))/(Std($close, {n}) + 1e-12)",
                "description": "当前价格相对于N日均值的标准差倍数",
                "parameters": {
                    "n": {
                        "type": "int",
                        "default": 20,
                        "min": 5,
                        "max": 120,
                        "description": "均值窗口"
                    }
                }
            },
            "波动率因子模板": {
                "name": "N日波动率因子",
                "expression": "Std($close/Ref($close, 1) - 1, {n})",
                "description": "N日收益率的标准差",
                "parameters": {
                    "n": {
                        "type": "int",
                        "default": 20,
                        "min": 5,
                        "max": 60,
                        "description": "波动率窗口"
                    }
                }
            },
            "成交额因子模板": {
                "name": "成交额均值因子",
                "expression": "Mean($amount, {n})/(Mean($amount, {m}) + 1e-12)",
                "description": "短期成交额与长期成交额的比值",
                "parameters": {
                    "n": {
                        "type": "int",
                        "default": 5,
                        "min": 1,
                        "max": 30,
                        "description": "短期窗口"
                    },
                    "m": {
                        "type": "int",
                        "default": 20,
                        "min": 10,
                        "max": 120,
                        "description": "长期窗口"
                    }
                }
            },
            "价格位置因子模板": {
                "name": "价格位置因子",
                "expression": "($close - Min($low, {n}))/(Max($high, {n}) - Min($low, {n}) + 1e-12)",
                "description": "当前价格在N日高低点区间的相对位置",
                "parameters": {
                    "n": {
                        "type": "int",
                        "default": 20,
                        "min": 5,
                        "max": 120,
                        "description": "价格位置窗口"
                    }
                }
            }
        }
    
    def validate_factor_expression(self, expression: str) -> Dict[str, Any]:
        """
        验证因子表达式
        
        Args:
            expression: 因子表达式
            
        Returns:
            验证结果
        """
        try:
            if not expression or not expression.strip():
                return {
                    "valid": False,
                    "error": "表达式不能为空",
                    "error_type": "empty"
                }
            
            expression = expression.strip()
            
            # 检查基本语法
            syntax_check = self._check_basic_syntax(expression)
            if not syntax_check["valid"]:
                return syntax_check
            
            # 检查QLib字段
            field_check = self._check_qlib_fields(expression)
            if not field_check["valid"]:
                return field_check
            
            # 检查QLib函数
            function_check = self._check_qlib_functions(expression)
            if not function_check["valid"]:
                return function_check
            
            # 检查数学运算
            math_check = self._check_mathematical_operations(expression)
            if not math_check["valid"]:
                return math_check
            
            return {
                "valid": True,
                "message": "表达式验证通过",
                "fields_used": field_check["fields"],
                "functions_used": function_check["functions"],
                "complexity": self._calculate_complexity(expression)
            }
            
        except Exception as e:
            return {
                "valid": False,
                "error": f"验证过程中发生错误: {str(e)}",
                "error_type": "exception"
            }
    
    def _check_basic_syntax(self, expression: str) -> Dict[str, Any]:
        """检查基本语法"""
        # 检查括号匹配
        if expression.count("(") != expression.count(")"):
            return {
                "valid": False,
                "error": "括号不匹配",
                "error_type": "syntax"
            }
        
        # 检查非法字符
        illegal_chars = ["!", "@", "#", "%", "^", "&", "_", "=", "[", "]", "{", "}", "\\", "|", ";", '"', "'"]
        for char in illegal_chars:
            if char in expression and char not in ["$", "-"]:
                return {
                    "valid": False,
                    "error": f"包含非法字符: {char}",
                    "error_type": "syntax"
                }
        
        return {"valid": True}
    
    def _check_qlib_fields(self, expression: str) -> Dict[str, Any]:
        """检查QLib字段"""
        # QLib支持的字段
        valid_fields = [
            "$open", "$high", "$low", "$close", "$volume", "$vwap", "$amount"
        ]
        
        # 查找表达式中的字段
        field_pattern = r'\$\w+'
        found_fields = re.findall(field_pattern, expression)
        
        if not found_fields:
            return {
                "valid": False,
                "error": "表达式必须包含至少一个价格或成交量字段",
                "error_type": "field"
            }
        
        invalid_fields = [field for field in found_fields if field not in valid_fields]
        if invalid_fields:
            return {
                "valid": False,
                "error": f"包含无效字段: {', '.join(invalid_fields)}",
                "error_type": "field"
            }
        
        return {
            "valid": True,
            "fields": found_fields
        }
    
    def _check_qlib_functions(self, expression: str) -> Dict[str, Any]:
        """检查QLib函数"""
        # QLib支持的函数
        valid_functions = [
            "Ref", "Mean", "Std", "Var", "Max", "Min", "Sum", "Count",
            "Rank", "Quantile", "Corr", "Cov", "Slope", "Rsquare", "Resi",
            "IdxMax", "IdxMin", "Greater", "Less", "And", "Or", "If",
            "Abs", "Sign", "Log", "Mask", "Not", "Power", "Add", "Sub",
            "Mul", "Div", "Gt", "Ge", "Lt", "Le", "Eq", "Ne"
        ]
        
        # 查找表达式中的函数
        function_pattern = r'\b([A-Z][a-zA-Z]*)\s*\('
        found_functions = re.findall(function_pattern, expression)
        
        invalid_functions = [func for func in found_functions if func not in valid_functions]
        if invalid_functions:
            return {
                "valid": False,
                "error": f"包含无效函数: {', '.join(invalid_functions)}",
                "error_type": "function"
            }
        
        return {
            "valid": True,
            "functions": found_functions
        }
    
    def _check_mathematical_operations(self, expression: str) -> Dict[str, Any]:
        """检查数学运算"""
        # 检查除零保护
        if "/" in expression and "1e-12" not in expression:
            # 检查是否有除零保护
            div_pattern = r'/([^+\-*/()]+)'
            divisors = re.findall(div_pattern, expression)
            unprotected_divisors = []
            
            for divisor in divisors:
                if "1e-12" not in divisor and not divisor.startswith(("Mean", "Std", "Sum", "Max", "Min")):
                    unprotected_divisors.append(divisor)
            
            if unprotected_divisors:
                return {
                    "valid": False,
                    "error": f"除法运算缺少除零保护: {', '.join(unprotected_divisors)}。建议在分母中添加 +1e-12",
                    "error_type": "math",
                    "suggestion": "在分母中添加 +1e-12 进行除零保护"
                }
        
        return {"valid": True}
    
    def _calculate_complexity(self, expression: str) -> str:
        """计算表达式复杂度"""
        # 基于函数数量和嵌套程度计算复杂度
        function_count = len(re.findall(r'\b[A-Z][a-zA-Z]*\s*\(', expression))
        nesting_level = self._calculate_nesting_level(expression)
        
        if function_count <= 2 and nesting_level <= 1:
            return "简单"
        elif function_count <= 5 and nesting_level <= 2:
            return "中等"
        else:
            return "复杂"
    
    def _calculate_nesting_level(self, expression: str) -> int:
        """计算嵌套层级"""
        max_level = 0
        current_level = 0
        
        for char in expression:
            if char == '(':
                current_level += 1
                max_level = max(max_level, current_level)
            elif char == ')':
                current_level -= 1
        
        return max_level
    
    def create_custom_factor(
        self,
        name: str,
        expression: str,
        description: str = "",
        category: str = "自定义因子",
        direction: str = "正向",
        parameters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        创建自定义因子
        
        Args:
            name: 因子名称
            expression: 因子表达式
            description: 描述
            category: 类别
            direction: 方向 (正向/负向)
            parameters: 参数配置
            
        Returns:
            创建结果
        """
        try:
            # 验证因子名称
            if not name or not name.strip():
                return {
                    "success": False,
                    "error": "因子名称不能为空"
                }
            
            name = name.strip()
            if name in self.custom_factors:
                return {
                    "success": False,
                    "error": f"因子 '{name}' 已存在"
                }
            
            # 验证表达式
            validation = self.validate_factor_expression(expression)
            if not validation["valid"]:
                return {
                    "success": False,
                    "error": f"表达式验证失败: {validation['error']}"
                }
            
            # 创建因子
            factor_info = {
                "name": name,
                "expression": expression,
                "description": description or f"自定义因子: {name}",
                "category": category,
                "direction": direction,
                "parameters": parameters or {},
                "created_at": pd.Timestamp.now().isoformat(),
                "validation": validation
            }
            
            self.custom_factors[name] = factor_info
            
            return {
                "success": True,
                "message": f"因子 '{name}' 创建成功",
                "factor_info": factor_info
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"创建因子失败: {str(e)}"
            }
    
    def update_custom_factor(
        self,
        name: str,
        expression: Optional[str] = None,
        description: Optional[str] = None,
        category: Optional[str] = None,
        direction: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """更新自定义因子"""
        try:
            if name not in self.custom_factors:
                return {
                    "success": False,
                    "error": f"因子 '{name}' 不存在"
                }
            
            factor_info = self.custom_factors[name]
            
            # 更新字段
            if expression is not None:
                validation = self.validate_factor_expression(expression)
                if not validation["valid"]:
                    return {
                        "success": False,
                        "error": f"表达式验证失败: {validation['error']}"
                    }
                factor_info["expression"] = expression
                factor_info["validation"] = validation
            
            if description is not None:
                factor_info["description"] = description
            
            if category is not None:
                factor_info["category"] = category
            
            if direction is not None:
                factor_info["direction"] = direction
            
            if parameters is not None:
                factor_info["parameters"] = parameters
            
            factor_info["updated_at"] = pd.Timestamp.now().isoformat()
            
            return {
                "success": True,
                "message": f"因子 '{name}' 更新成功",
                "factor_info": factor_info
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"更新因子失败: {str(e)}"
            }
    
    def delete_custom_factor(self, name: str) -> Dict[str, Any]:
        """删除自定义因子"""
        try:
            if name not in self.custom_factors:
                return {
                    "success": False,
                    "error": f"因子 '{name}' 不存在"
                }
            
            del self.custom_factors[name]
            
            return {
                "success": True,
                "message": f"因子 '{name}' 删除成功"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"删除因子失败: {str(e)}"
            }
    
    def get_custom_factor(self, name: str) -> Optional[Dict[str, Any]]:
        """获取自定义因子信息"""
        return self.custom_factors.get(name)
    
    def list_custom_factors(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """列出自定义因子"""
        factors = []
        
        for name, factor_info in self.custom_factors.items():
            if category is None or factor_info.get("category") == category:
                factors.append({
                    "name": name,
                    "expression": factor_info["expression"],
                    "description": factor_info["description"],
                    "category": factor_info["category"],
                    "direction": factor_info["direction"],
                    "created_at": factor_info.get("created_at"),
                    "updated_at": factor_info.get("updated_at")
                })
        
        return sorted(factors, key=lambda x: x["created_at"], reverse=True)
    
    def get_factor_templates(self) -> Dict[str, Dict[str, Any]]:
        """获取因子模板"""
        return self.factor_templates
    
    def apply_template(self, template_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """应用因子模板"""
        try:
            if template_name not in self.factor_templates:
                return {
                    "success": False,
                    "error": f"模板 '{template_name}' 不存在"
                }
            
            template = self.factor_templates[template_name]
            
            # 验证参数
            template_params = template.get("parameters", {})
            for param_name, param_config in template_params.items():
                if param_name not in parameters:
                    parameters[param_name] = param_config.get("default")
                
                # 参数类型检查
                param_type = param_config.get("type")
                if param_type == "int":
                    parameters[param_name] = int(parameters[param_name])
                    if "min" in param_config and parameters[param_name] < param_config["min"]:
                        return {
                            "success": False,
                            "error": f"参数 {param_name} 不能小于 {param_config['min']}"
                        }
                    if "max" in param_config and parameters[param_name] > param_config["max"]:
                        return {
                            "success": False,
                            "error": f"参数 {param_name} 不能大于 {param_config['max']}"
                        }
            
            # 生成表达式
            expression = template["expression"].format(**parameters)
            
            return {
                "success": True,
                "expression": expression,
                "description": template["description"],
                "parameters": parameters
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"应用模板失败: {str(e)}"
            }
    
    def export_factors(self, file_path: str) -> Dict[str, Any]:
        """导出自定义因子"""
        try:
            import json
            
            export_data = {
                "custom_factors": self.custom_factors,
                "export_time": pd.Timestamp.now().isoformat(),
                "version": "1.0"
            }
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2, default=str)
            
            return {
                "success": True,
                "message": f"成功导出 {len(self.custom_factors)} 个因子到 {file_path}"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"导出失败: {str(e)}"
            }
    
    def import_factors(self, file_path: str, overwrite: bool = False) -> Dict[str, Any]:
        """导入自定义因子"""
        try:
            import json
            
            with open(file_path, 'r', encoding='utf-8') as f:
                import_data = json.load(f)
            
            imported_factors = import_data.get("custom_factors", {})
            import_count = 0
            skipped_count = 0
            
            for name, factor_info in imported_factors.items():
                if name in self.custom_factors and not overwrite:
                    skipped_count += 1
                    continue
                
                # 验证导入的因子
                validation = self.validate_factor_expression(factor_info["expression"])
                if not validation["valid"]:
                    skipped_count += 1
                    continue
                
                self.custom_factors[name] = factor_info
                import_count += 1
            
            return {
                "success": True,
                "message": f"成功导入 {import_count} 个因子，跳过 {skipped_count} 个因子"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"导入失败: {str(e)}"
            }
    
    def search_custom_factors(self, keyword: str) -> List[Dict[str, Any]]:
        """搜索自定义因子"""
        results = []
        keyword = keyword.lower()
        
        for name, factor_info in self.custom_factors.items():
            if (keyword in name.lower() or 
                keyword in factor_info["description"].lower() or
                keyword in factor_info["expression"].lower()):
                results.append({
                    "name": name,
                    "expression": factor_info["expression"],
                    "description": factor_info["description"],
                    "category": factor_info["category"],
                    "direction": factor_info["direction"]
                })
        
        return results
    
    def get_factor_statistics(self) -> Dict[str, Any]:
        """获取因子统计信息"""
        total_factors = len(self.custom_factors)
        categories = {}
        directions = {"正向": 0, "负向": 0}
        complexities = {"简单": 0, "中等": 0, "复杂": 0}
        
        for factor_info in self.custom_factors.values():
            # 统计类别
            category = factor_info.get("category", "未分类")
            categories[category] = categories.get(category, 0) + 1
            
            # 统计方向
            direction = factor_info.get("direction", "正向")
            directions[direction] = directions.get(direction, 0) + 1
            
            # 统计复杂度
            validation = factor_info.get("validation", {})
            complexity = validation.get("complexity", "简单")
            complexities[complexity] = complexities.get(complexity, 0) + 1
        
        return {
            "total_factors": total_factors,
            "categories": categories,
            "directions": directions,
            "complexities": complexities
        }