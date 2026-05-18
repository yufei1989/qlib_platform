# -*- coding: utf-8 -*-
"""
应用配置设置
"""

import os
from pathlib import Path

# Qlib 内部 MLflow 默认 URI 格式有误（file: 而非 file://），
# 会导致在项目根目录下创建嵌套的 Users/... 目录结构。
# 这里全局覆盖，将所有 MLflow 日志写到系统临时目录。
os.environ.setdefault("MLFLOW_TRACKING_URI", "file:///tmp/qlib_mlruns")
from typing import Optional, List, Dict, Any

# Pydantic V2 导入
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """应用配置类"""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow"
    )
    
    # QLib配置
    qlib_provider_uri: str = Field(
        default="~/.qlib/qlib_data/cn_data",
        description="QLib数据提供者路径"
    )
    qlib_region: str = Field(
        default="cn",
        description="QLib区域设置"
    )
    
    # 应用配置
    app_name: str = Field(
        default="QLib因子分析平台",
        description="应用名称"
    )
    app_version: str = Field(
        default="1.0.0",
        description="应用版本"
    )
    
    # 数据配置
    cache_dir: str = Field(
        default=str(Path(__file__).parent.parent / "cache"),
        description="缓存目录"
    )
    data_expire_days: int = Field(
        default=7,
        description="数据缓存过期天数"
    )
    max_memory_usage: str = Field(
        default="2GB",
        description="最大内存使用量"
    )
    
    # 性能配置
    n_jobs: int = Field(
        default=4,
        description="并行进程数"
    )
    chunk_size: int = Field(
        default=1000,
        description="数据块大小"
    )
    
    # 数据源配置
    akshare_timeout: int = Field(
        default=30,
        description="akshare请求超时时间（秒）"
    )
    max_retries: int = Field(
        default=3,
        description="最大重试次数"
    )
    
    # 回测配置
    default_benchmark: str = Field(
        default="000300.SH",
        description="默认基准指数"
    )
    default_account: float = Field(
        default=100000000.0,
        description="默认账户资金"
    )
    
    # 交易成本配置
    open_cost: float = Field(
        default=0.0005,
        description="开仓成本"
    )
    close_cost: float = Field(
        default=0.0015,
        description="平仓成本"
    )
    min_cost: float = Field(
        default=5.0,
        description="最小交易成本"
    )
    
    # 界面配置
    theme: str = Field(
        default="Light",
        description="界面主题"
    )
    chart_style: str = Field(
        default="Plotly",
        description="图表样式"
    )
    auto_refresh: bool = Field(
        default=False,
        description="自动刷新数据"
    )
    
    # 因子配置
    default_factor_list: List[str] = Field(
        default_factory=lambda: [
            "MA5", "MA10", "MA20", "MA60",
            "RSI", "MACD", "BOLL",
            "VOL5", "VOL10", "VOL20"
        ],
        description="默认因子列表"
    )
    
    # 分析配置
    ic_rolling_window: int = Field(
        default=20,
        description="IC滚动窗口"
    )
    layer_quantiles: int = Field(
        default=5,
        description="分层数量"
    )
    
    # 日志配置
    log_level: str = Field(
        default="INFO",
        description="日志级别"
    )
    log_file: Optional[str] = Field(
        default=None,
        description="日志文件路径"
    )
    
    def get_cache_path(self, *args: str) -> Path:
        """获取缓存路径"""
        cache_path = Path(self.cache_dir).expanduser()
        for arg in args:
            cache_path = cache_path / arg
        cache_path.mkdir(parents=True, exist_ok=True)
        return cache_path
    
    def get_qlib_uri(self) -> str:
        """获取QLib数据URI"""
        return str(Path(self.qlib_provider_uri).expanduser())
    
    def get_data_config(self) -> Dict[str, Any]:
        """获取数据配置"""
        return {
            "provider_uri": self.get_qlib_uri(),
            "region": self.qlib_region,
            "expire_days": self.data_expire_days,
            "timeout": self.akshare_timeout,
            "max_retries": self.max_retries,
            "n_jobs": self.n_jobs,
            "chunk_size": self.chunk_size
        }
    
    def get_backtest_config(self) -> Dict[str, Any]:
        """获取回测配置"""
        return {
            "benchmark": self.default_benchmark,
            "account": self.default_account,
            "open_cost": self.open_cost,
            "close_cost": self.close_cost,
            "min_cost": self.min_cost
        }
    
    def get_analysis_config(self) -> Dict[str, Any]:
        """获取分析配置"""
        return {
            "ic_rolling_window": self.ic_rolling_window,
            "layer_quantiles": self.layer_quantiles,
            "default_factors": self.default_factor_list
        }
    
    def validate_paths(self) -> bool:
        """验证路径配置"""
        try:
            # 检查缓存目录
            cache_path = Path(self.cache_dir).expanduser()
            cache_path.mkdir(parents=True, exist_ok=True)
            
            # 检查QLib数据目录
            qlib_path = Path(self.qlib_provider_uri).expanduser()
            if not qlib_path.exists():
                qlib_path.mkdir(parents=True, exist_ok=True)
                
            return True
        except Exception as e:
            print(f"路径验证失败: {e}")
            return False


# 全局配置实例
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """获取全局配置实例"""
    global _settings
    if _settings is None:
        _settings = Settings()
        # 验证路径配置
        _settings.validate_paths()
    return _settings


def update_settings(**kwargs) -> Settings:
    """更新配置"""
    global _settings
    if _settings is None:
        _settings = Settings()
    
    # 更新配置
    for key, value in kwargs.items():
        if hasattr(_settings, key):
            setattr(_settings, key, value)
    
    # 重新验证路径
    _settings.validate_paths()
    return _settings


def reset_settings() -> Settings:
    """重置配置"""
    global _settings
    _settings = Settings()
    _settings.validate_paths()
    return _settings