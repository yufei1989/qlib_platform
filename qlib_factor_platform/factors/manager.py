# -*- coding: utf-8 -*-
"""
因子管理器
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

# QLib imports
try:
    import qlib
    from qlib.data import D
    from qlib.contrib.data.handler import Alpha158, Alpha360
except ImportError:
    qlib = None
    D = None
    Alpha158 = None
    Alpha360 = None

from .presets import PresetFactors
from .custom import CustomFactor
from qlib_factor_platform.data.manager import DataManager
from qlib_factor_platform.cache import CacheManager
from qlib_factor_platform.config import get_settings
from qlib_factor_platform.utils.symbols import to_qlib_symbol

logger = logging.getLogger(__name__)


class FactorManager:
    """因子管理器"""
    
    def __init__(self, data_manager: Optional[DataManager] = None, settings=None):
        """
        初始化因子管理器
        
        Args:
            data_manager: 数据管理器
            settings: 配置对象
        """
        self.settings = settings or get_settings()
        self.data_manager = data_manager or DataManager(self.settings)
        self.cache = CacheManager(
            cache_dir=self.settings.cache_dir,
            expire_days=self.settings.data_expire_days
        )
        
        # 初始化因子库
        self.preset_factors = PresetFactors()
        self.custom_factors = CustomFactor()
        
        # 因子计算缓存
        self.factor_cache = {}
        
        logger.info("因子管理器初始化完成")
    
    def get_available_factors(self, category: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        获取可用因子列表
        
        Args:
            category: 因子类别
            
        Returns:
            因子字典
        """
        all_factors = {}
        
        # 获取预置因子
        if category:
            preset_factors = self.preset_factors.get_factors_by_category(category)
        else:
            preset_factors = self.preset_factors.get_all_factors()
        all_factors.update(preset_factors)
        
        # 获取自定义因子
        custom_factors = self.custom_factors.list_custom_factors(category)
        for factor in custom_factors:
            all_factors[factor["name"]] = {
                "name": factor["name"],
                "expression": factor["expression"],
                "description": factor["description"],
                "category": factor["category"],
                "direction": factor["direction"],
                "type": "custom"
            }
        
        # 为预置因子添加类型标识
        for factor_name, factor_info in all_factors.items():
            if "type" not in factor_info:
                factor_info["type"] = "preset"
        
        return all_factors
    
    def get_factor_categories(self) -> List[str]:
        """获取因子类别列表"""
        categories = self.preset_factors.get_categories()
        
        # 添加自定义因子类别
        custom_factors = self.custom_factors.list_custom_factors()
        custom_categories = set()
        for factor in custom_factors:
            custom_categories.add(factor["category"])
        
        return sorted(list(categories) + list(custom_categories))
    
    def calculate_factor(
        self,
        factor_name: str,
        instruments: Union[str, List[str]],
        start_date: str,
        end_date: str,
        freq: str = "day",
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        计算因子值
        
        Args:
            factor_name: 因子名称
            instruments: 股票代码或代码列表
            start_date: 开始日期
            end_date: 结束日期
            freq: 频率
            force_refresh: 是否强制刷新
            
        Returns:
            因子值DataFrame
        """
        if isinstance(instruments, str):
            instruments = [instruments]
        
        # 生成缓存键
        instruments_str = "_".join(sorted(instruments))
        cache_key = f"factor_{factor_name}_{instruments_str}_{start_date}_{end_date}_{freq}"
        
        # 尝试从缓存获取
        if not force_refresh:
            cached_data = self.cache.get(cache_key, "factor")
            if cached_data is not None:
                logger.debug(f"从缓存获取因子数据: {factor_name}")
                return cached_data
        
        try:
            # 获取因子表达式
            factor_info = self._get_factor_info(factor_name)
            if not factor_info:
                logger.error(f"因子不存在: {factor_name}")
                return pd.DataFrame()

            expression = factor_info["expression"]

            qlib_instruments = [to_qlib_symbol(s) for s in instruments]

            # 使用QLib计算因子
            if D is not None:
                factor_data = D.features(
                    instruments=qlib_instruments,
                    fields=[expression],
                    start_time=start_date,
                    end_time=end_date,
                    freq=freq
                )

                if factor_data is not None and not factor_data.empty:
                    # D.features 返回 index=(instrument, datetime), 单列。
                    # 转成 行=日期 × 列=股票 的标准结构
                    factor_data = factor_data.iloc[:, 0].unstack("instrument")
                
                # 缓存结果
                self.cache.set(cache_key, factor_data, "factor", f"因子数据_{factor_name}")
                
                logger.debug(f"因子计算完成: {factor_name}, 形状: {factor_data.shape}")
                return factor_data
            
        except Exception as e:
            logger.error(f"计算因子失败 {factor_name}: {e}")
        
        return pd.DataFrame()
    
    def _get_factor_info(self, factor_name: str) -> Optional[Dict[str, Any]]:
        """获取因子信息"""
        # 先查找预置因子
        preset_info = self.preset_factors.get_factor_info(factor_name)
        if preset_info:
            return preset_info
        
        # 再查找自定义因子
        custom_info = self.custom_factors.get_custom_factor(factor_name)
        if custom_info:
            return {
                "name": custom_info["name"],
                "expression": custom_info["expression"],
                "description": custom_info["description"],
                "category": custom_info["category"],
                "direction": custom_info["direction"],
                "type": "custom"
            }
        
        return None
    
    def calculate_multiple_factors(
        self,
        factor_names: List[str],
        instruments: Union[str, List[str]],
        start_date: str,
        end_date: str,
        freq: str = "day",
        max_workers: int = 4,
        force_refresh: bool = False
    ) -> Dict[str, pd.DataFrame]:
        """
        批量计算多个因子
        
        Args:
            factor_names: 因子名称列表
            instruments: 股票代码或代码列表
            start_date: 开始日期
            end_date: 结束日期
            freq: 频率
            max_workers: 最大并发数
            force_refresh: 是否强制刷新
            
        Returns:
            因子数据字典
        """
        results = {}
        
        def calculate_single_factor(factor_name):
            try:
                data = self.calculate_factor(
                    factor_name=factor_name,
                    instruments=instruments,
                    start_date=start_date,
                    end_date=end_date,
                    freq=freq,
                    force_refresh=force_refresh
                )
                return factor_name, data
            except Exception as e:
                logger.error(f"计算因子失败 {factor_name}: {e}")
                return factor_name, pd.DataFrame()
        
        # 使用线程池并发计算
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(calculate_single_factor, name) for name in factor_names]
            
            for future in as_completed(futures):
                factor_name, data = future.result()
                if not data.empty:
                    results[factor_name] = data
        
        logger.info(f"批量计算完成，成功计算 {len(results)}/{len(factor_names)} 个因子")
        return results
    
    def calculate_alpha158_factors(
        self,
        instruments: Union[str, List[str]],
        start_date: str,
        end_date: str,
        freq: str = "day"
    ) -> pd.DataFrame:
        """
        计算Alpha158因子集 - 使用QLib contrib.data.handler
        
        Args:
            instruments: 股票代码或代码列表
            start_date: 开始日期
            end_date: 结束日期
            freq: 频率
            
        Returns:
            Alpha158因子数据
        """
        try:
            if Alpha158 is None:
                logger.error("QLib Alpha158处理器不可用，请检查QLib安装")
                return pd.DataFrame()

            # 生成缓存键
            if isinstance(instruments, str):
                instruments = [instruments]
            instruments_str = "_".join(sorted(instruments))
            cache_key = f"alpha158_{instruments_str}_{start_date}_{end_date}_{freq}"

            # 尝试从缓存获取
            cached_data = self.cache.get(cache_key, "factor")
            if cached_data is not None:
                logger.debug(f"从缓存获取Alpha158因子数据")
                return cached_data

            qlib_instruments = [to_qlib_symbol(s) for s in instruments]

            logger.info(f"使用QLib Alpha158处理器计算因子: {len(qlib_instruments)}只股票")

            # 创建QLib Alpha158处理器
            handler = Alpha158(
                instruments=qlib_instruments,
                start_time=start_date,
                end_time=end_date,
                freq=freq
            )
            
            # 使用QLib处理器获取数据
            data = handler.fetch()
            
            # 确保数据非空
            if data.empty:
                logger.warning("Alpha158处理器返回空数据")
                return pd.DataFrame()
            
            # 缓存结果
            self.cache.set(cache_key, data, "factor", f"QLib Alpha158因子集_{len(instruments)}只股票")
            
            logger.info(f"QLib Alpha158因子计算完成，形状: {data.shape}")
            return data
            
        except Exception as e:
            logger.error(f"计算QLib Alpha158因子失败: {e}")
            return pd.DataFrame()
    
    def calculate_alpha360_factors(
        self,
        instruments: Union[str, List[str]],
        start_date: str,
        end_date: str,
        freq: str = "day"
    ) -> pd.DataFrame:
        """
        计算Alpha360因子集
        
        Args:
            instruments: 股票代码或代码列表
            start_date: 开始日期
            end_date: 结束日期
            freq: 频率
            
        Returns:
            Alpha360因子数据
        """
        try:
            if Alpha360 is None:
                logger.error("Alpha360处理器不可用")
                return pd.DataFrame()

            # 生成缓存键
            if isinstance(instruments, str):
                instruments = [instruments]
            instruments_str = "_".join(sorted(instruments))
            cache_key = f"alpha360_{instruments_str}_{start_date}_{end_date}_{freq}"

            # 尝试从缓存获取
            cached_data = self.cache.get(cache_key, "factor")
            if cached_data is not None:
                return cached_data

            qlib_instruments = [to_qlib_symbol(s) for s in instruments]

            # 创建Alpha360处理器
            handler = Alpha360(
                instruments=qlib_instruments,
                start_time=start_date,
                end_time=end_date,
                freq=freq
            )
            
            # 获取数据
            data = handler.fetch()
            
            # 缓存结果
            self.cache.set(cache_key, data, "factor", "Alpha360因子集")
            
            logger.info(f"Alpha360因子计算完成，形状: {data.shape}")
            return data
            
        except Exception as e:
            logger.error(f"计算Alpha360因子失败: {e}")
            return pd.DataFrame()
    
    def get_factor_description(self, factor_name: str) -> str:
        """获取因子描述"""
        factor_info = self._get_factor_info(factor_name)
        if factor_info:
            return factor_info.get("description", "")
        return ""
    
    def get_factor_direction(self, factor_name: str) -> str:
        """获取因子方向"""
        factor_info = self._get_factor_info(factor_name)
        if factor_info:
            return factor_info.get("direction", "正向")
        return "正向"
    
    def validate_factor(self, factor_name: str) -> Dict[str, Any]:
        """验证因子"""
        try:
            factor_info = self._get_factor_info(factor_name)
            if not factor_info:
                return {
                    "valid": False,
                    "error": f"因子不存在: {factor_name}"
                }
            
            expression = factor_info["expression"]
            
            # 使用自定义因子验证器
            if factor_info.get("type") == "custom":
                return self.custom_factors.validate_factor_expression(expression)
            else:
                # 简单验证预置因子
                return {
                    "valid": True,
                    "message": "预置因子验证通过"
                }
            
        except Exception as e:
            return {
                "valid": False,
                "error": f"验证失败: {str(e)}"
            }
    
    def search_factors(self, keyword: str) -> Dict[str, Dict[str, Any]]:
        """搜索因子"""
        results = {}
        
        # 搜索预置因子
        preset_results = self.preset_factors.search_factors(keyword)
        results.update(preset_results)
        
        # 搜索自定义因子
        custom_results = self.custom_factors.search_custom_factors(keyword)
        for factor in custom_results:
            results[factor["name"]] = {
                "name": factor["name"],
                "expression": factor["expression"],
                "description": factor["description"],
                "category": factor["category"],
                "direction": factor["direction"],
                "type": "custom"
            }
        
        return results
    
    def get_factor_statistics(self) -> Dict[str, Any]:
        """获取因子统计信息"""
        preset_stats = {
            "total_preset_factors": len(self.preset_factors.get_all_factors()),
            "categories": {}
        }
        
        for category in self.preset_factors.get_categories():
            factors = self.preset_factors.get_factors_by_category(category)
            preset_stats["categories"][category] = len(factors)
        
        custom_stats = self.custom_factors.get_factor_statistics()
        
        return {
            "preset_factors": preset_stats,
            "custom_factors": custom_stats,
            "total_factors": preset_stats["total_preset_factors"] + custom_stats["total_factors"]
        }
    
    def export_factor_data(
        self,
        factor_names: List[str],
        instruments: Union[str, List[str]],
        start_date: str,
        end_date: str,
        file_path: str,
        freq: str = "day"
    ) -> Dict[str, Any]:
        """
        导出因子数据
        
        Args:
            factor_names: 因子名称列表
            instruments: 股票代码或代码列表
            start_date: 开始日期
            end_date: 结束日期
            file_path: 导出文件路径
            freq: 频率
            
        Returns:
            导出结果
        """
        try:
            # 计算因子数据
            factor_data = self.calculate_multiple_factors(
                factor_names=factor_names,
                instruments=instruments,
                start_date=start_date,
                end_date=end_date,
                freq=freq
            )
            
            if not factor_data:
                return {
                    "success": False,
                    "error": "没有可导出的因子数据"
                }
            
            # 合并所有因子数据
            combined_data = pd.concat(factor_data.values(), axis=1)
            
            # 导出到文件
            if file_path.endswith('.csv'):
                combined_data.to_csv(file_path)
            elif file_path.endswith('.parquet'):
                combined_data.to_parquet(file_path)
            elif file_path.endswith('.xlsx'):
                combined_data.to_excel(file_path)
            else:
                combined_data.to_csv(file_path)
            
            return {
                "success": True,
                "message": f"成功导出 {len(factor_data)} 个因子到 {file_path}",
                "shape": combined_data.shape
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"导出失败: {str(e)}"
            }
    
    def clear_factor_cache(self, factor_name: Optional[str] = None):
        """清理因子缓存"""
        if factor_name:
            # 清理特定因子缓存
            cache_list = self.cache.list_cache("factor")
            for cache_item in cache_list:
                if factor_name in cache_item["cache_key"]:
                    self.cache.delete(cache_item["cache_key"], "factor")
        else:
            # 清理所有因子缓存
            self.cache.clear("factor")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """获取缓存信息"""
        return self.cache.get_cache_info()