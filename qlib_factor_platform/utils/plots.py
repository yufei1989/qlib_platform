# -*- coding: utf-8 -*-
"""
可视化工具模块
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from typing import Dict, List, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)


def plot_candlestick(
    data: pd.DataFrame,
    title: str = "K线图",
    volume: bool = True,
    ma_periods: Optional[List[int]] = None
) -> go.Figure:
    """
    绘制K线图
    
    Args:
        data: 包含OHLCV数据的DataFrame
        title: 图表标题
        volume: 是否显示成交量
        ma_periods: 移动平均周期列表
        
    Returns:
        Plotly图表对象
    """
    try:
        # 检查必要列
        required_cols = ['open', 'high', 'low', 'close']
        if not all(col in data.columns for col in required_cols):
            raise ValueError("数据必须包含 open, high, low, close 列")
        
        # 创建子图
        if volume and 'volume' in data.columns:
            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.1,
                subplot_titles=(title, '成交量'),
                row_heights=[0.7, 0.3]
            )
        else:
            fig = go.Figure()
        
        # K线图
        candlestick = go.Candlestick(
            x=data.index,
            open=data['open'],
            high=data['high'],
            low=data['low'],
            close=data['close'],
            name='K线'
        )
        
        if volume and 'volume' in data.columns:
            fig.add_trace(candlestick, row=1, col=1)
            
            # 成交量柱状图
            colors = np.where(data['close'] >= data['open'], 'green', 'red')
            fig.add_trace(
                go.Bar(
                    x=data.index,
                    y=data['volume'],
                    name='成交量',
                    marker_color=colors,
                    opacity=0.7
                ),
                row=1, col=1
            )
        else:
            fig.add_trace(candlestick)
        
        # 添加移动平均线
        if ma_periods:
            for period in ma_periods:
                if len(data) >= period:
                    ma = data['close'].rolling(window=period).mean()
                    line_name = f'MA{period}'
                    
                    ma_line = go.Scatter(
                        x=data.index,
                        y=ma,
                        mode='lines',
                        name=line_name,
                        line=dict(width=1)
                    )
                    
                    if volume and 'volume' in data.columns:
                        fig.add_trace(ma_line, row=1, col=1)
                    else:
                        fig.add_trace(ma_line)
        
        # 更新布局
        fig.update_layout(
            title=title,
            xaxis_title='日期',
            yaxis_title='价格',
            xaxis_rangeslider_visible=False,
            height=600 if volume else 400
        )
        
        if not volume or 'volume' not in data.columns:
            fig.update_yaxis(title='价格')
        else:
            fig.update_yaxes(
                yaxis=dict(title='价格'),
                yaxis2=dict(title='成交量')
            )
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制K线图失败: {e}")
        return go.Figure()


def plot_factor_distribution(
    factor_data: pd.Series,
    title: str = "因子分布",
    bins: int = 50,
    show_stats: bool = True
) -> go.Figure:
    """
    绘制因子分布图
    
    Args:
        factor_data: 因子数据Series
        title: 图表标题
        bins: 直方图箱数
        show_stats: 是否显示统计信息
        
    Returns:
        Plotly图表对象
    """
    try:
        # 移除缺失值
        clean_data = factor_data.dropna()
        
        if clean_data.empty:
            logger.warning("因子数据为空")
            return go.Figure()
        
        # 创建子图
        if show_stats:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('分布直方图', 'Q-Q图', '箱线图', '统计摘要'),
                specs=[[{"type": "histogram"}, {"type": "scatter"}],
                       [{"type": "box"}, {"type": "table"}]],
                vertical_spacing=0.1,
                height=800
            )
        else:
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=('分布直方图', 'Q-Q图'),
                specs=[[{"type": "histogram"}, {"type": "scatter"}]],
                height=400
            )
        
        # 直方图
        fig.add_trace(
            go.Histogram(
                x=clean_data,
                nbinsx=bins,
                name='分布',
                opacity=0.7
            ),
            row=1, col=1
        )
        
        # Q-Q图
        from scipy import stats
        theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(clean_data)))
        sample_quantiles = np.sort(clean_data)
        
        fig.add_trace(
            go.Scatter(
                x=theoretical_quantiles,
                y=sample_quantiles,
                mode='markers',
                name='Q-Q',
                marker=dict(size=4)
            ),
            row=1, col=2
        )
        
        # 添加对角线
        min_val = min(theoretical_quantiles.min(), sample_quantiles.min())
        max_val = max(theoretical_quantiles.max(), sample_quantiles.max())
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='对角线',
                line=dict(dash='dash', color='red')
            ),
            row=1, col=2
        )
        
        if show_stats:
            # 箱线图
            fig.add_trace(
                go.Box(
                    y=clean_data,
                    name='箱线图',
                    boxpoints='outliers'
                ),
                row=2, col=1
            )
            
            # 统计摘要表格
            stats_data = {
                '指标': ['均值', '标准差', '最小值', '25%分位数', '中位数', '75%分位数', '最大值', '偏度', '峰度'],
                '数值': [
                    f"{clean_data.mean():.4f}",
                    f"{clean_data.std():.4f}",
                    f"{clean_data.min():.4f}",
                    f"{clean_data.quantile(0.25):.4f}",
                    f"{clean_data.median():.4f}",
                    f"{clean_data.quantile(0.75):.4f}",
                    f"{clean_data.max():.4f}",
                    f"{clean_data.skew():.4f}",
                    f"{clean_data.kurtosis():.4f}"
                ]
            }
            
            fig.add_trace(
                go.Table(
                    header=dict(values=list(stats_data.keys())),
                    cells=dict(values=list(stats_data.values())),
                    name='统计摘要'
                ),
                row=2, col=2
            )
        
        # 更新布局
        fig.update_layout(
            title=title,
            height=800 if show_stats else 400,
            showlegend=False
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制因子分布图失败: {e}")
        return go.Figure()


def plot_ic_analysis(
    ic_data: pd.Series,
    rolling_window: Optional[int] = None,
    title: str = "IC分析"
) -> go.Figure:
    """
    绘制IC分析图
    
    Args:
        ic_data: IC数据Series
        rolling_window: 滚动窗口大小
        title: 图表标题
        
    Returns:
        Plotly图表对象
    """
    try:
        # 创建子图
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('IC时间序列', '滚动IC均值', 'IC分布'),
            vertical_spacing=0.1,
            height=900
        )
        
        # IC时间序列
        fig.add_trace(
            go.Scatter(
                x=ic_data.index,
                y=ic_data,
                mode='lines+markers',
                name='IC值',
                line=dict(color='blue'),
                marker=dict(size=4)
            ),
            row=1, col=1
        )
        
        # 零线
        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="red",
            row=1, col=1
        )
        
        # 滚动IC均值
        if rolling_window and rolling_window > 1:
            rolling_ic = ic_data.rolling(window=rolling_window).mean()
            fig.add_trace(
                go.Scatter(
                    x=rolling_ic.index,
                    y=rolling_ic,
                    mode='lines',
                    name=f'滚动IC({rolling_window}期)',
                    line=dict(color='green')
                ),
                row=2, col=1
            )
        
        # IC分布直方图
        clean_ic = ic_data.dropna()
        if not clean_ic.empty:
            fig.add_trace(
                go.Histogram(
                    x=clean_ic,
                    nbinsx=30,
                    name='IC分布',
                    opacity=0.7
                ),
                row=3, col=1
            )
            
            # IC统计线
            ic_mean = clean_ic.mean()
            fig.add_vline(
                x=ic_mean,
                line_dash="dash",
                line_color="red",
                annotation_text=f"均值: {ic_mean:.4f}",
                row=3, col=1
            )
        
        # 更新布局
        fig.update_layout(
            title=title,
            height=900,
            showlegend=True
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制IC分析图失败: {e}")
        return go.Figure()


def plot_layer_returns(
    layer_data: Dict[str, pd.Series],
    benchmark: Optional[pd.Series] = None,
    title: str = "分层收益分析"
) -> go.Figure:
    """
    绘制分层收益图
    
    Args:
        layer_data: 分层数据字典
        benchmark: 基准收益数据
        title: 图表标题
        
    Returns:
        Plotly图表对象
    """
    try:
        # 创建子图
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('累计收益曲线', '收益分布'),
            vertical_spacing=0.1,
            height=800
        )
        
        # 累计收益曲线
        for layer_name, returns in layer_data.items():
            if not returns.empty:
                cumulative = (1 + returns).cumprod()
                fig.add_trace(
                    go.Scatter(
                        x=cumulative.index,
                        y=cumulative,
                        mode='lines',
                        name=layer_name,
                        line=dict(width=2)
                    ),
                    row=1, col=1
                )
        
        # 基准曲线
        if benchmark is not None and not benchmark.empty:
            benchmark_cumulative = (1 + benchmark).cumprod()
            fig.add_trace(
                go.Scatter(
                    x=benchmark_cumulative.index,
                    y=benchmark_cumulative,
                    mode='lines',
                    name='基准',
                    line=dict(dash='dash', color='black')
                ),
                row=1, col=1
            )
        
        # 收益分布箱线图
        layer_returns = []
        layer_names = []
        
        for layer_name, returns in layer_data.items():
            if not returns.empty:
                layer_returns.extend(returns.tolist())
                layer_names.extend([layer_name] * len(returns))
        
        if layer_returns:
            returns_df = pd.DataFrame({
                '收益率': layer_returns,
                '分层': layer_names
            })
            
            fig.add_trace(
                go.Box(
                    x=returns_df['分层'],
                    y=returns_df['收益率'],
                    name='收益分布',
                    boxpoints='outliers'
                ),
                row=2, col=1
            )
        
        # 更新布局
        fig.update_layout(
            title=title,
            height=800,
            xaxis_title='日期',
            yaxis_title='累计收益',
            showlegend=True
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制分层收益图失败: {e}")
        return go.Figure()


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "相关性热力图"
) -> go.Figure:
    """
    绘制相关性热力图
    
    Args:
        corr_matrix: 相关性矩阵DataFrame
        title: 图表标题
        
    Returns:
        Plotly图表对象
    """
    try:
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.round(3).values,
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=title,
            width=600,
            height=600
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制相关性热力图失败: {e}")
        return go.Figure()


def plot_portfolio_performance(
    portfolio_values: pd.Series,
    benchmark_values: Optional[pd.Series] = None,
    title: str = "投资组合绩效"
) -> go.Figure:
    """
    绘制投资组合绩效图
    
    Args:
        portfolio_values: 投资组合净值序列
        benchmark_values: 基准净值序列
        title: 图表标题
        
    Returns:
        Plotly图表对象
    """
    try:
        # 创建子图
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('净值曲线', '回撤分析', '收益分布'),
            vertical_spacing=0.1,
            height=1000
        )
        
        # 净值曲线
        fig.add_trace(
            go.Scatter(
                x=portfolio_values.index,
                y=portfolio_values,
                mode='lines',
                name='投资组合',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        # 基准曲线
        if benchmark_values is not None and not benchmark_values.empty:
            fig.add_trace(
                go.Scatter(
                    x=benchmark_values.index,
                    y=benchmark_values,
                    mode='lines',
                    name='基准',
                    line=dict(dash='dash', color='red', width=2)
                ),
                row=1, col=1
            )
        
        # 回撤分析
        peak = portfolio_values.expanding().max()
        drawdown = (portfolio_values - peak) / peak
        
        fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown,
                mode='lines',
                name='回撤',
                fill='tonexty',
                line=dict(color='red'),
                fillcolor='rgba(255,0,0,0.3)'
            ),
            row=2, col=1
        )
        
        # 收益分布
        returns = portfolio_values.pct_change().dropna()
        if not returns.empty:
            fig.add_trace(
                go.Histogram(
                    x=returns,
                    nbinsx=50,
                    name='收益分布',
                    opacity=0.7
                ),
                row=3, col=1
            )
        
        # 更新布局
        fig.update_layout(
            title=title,
            height=1000,
            showlegend=True
        )
        
        # 设置y轴标题
        fig.update_yaxes(
            yaxis=dict(title='净值'),
            yaxis2=dict(title='回撤'),
            yaxis3=dict(title='频次')
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制投资组合绩效图失败: {e}")
        return go.Figure()


def plot_factor_heatmap(
    factor_data: pd.DataFrame,
    title: str = "因子热力图",
    colorscale: str = "RdBu"
) -> go.Figure:
    """
    绘制因子热力图
    
    Args:
        factor_data: 因子数据DataFrame
        title: 图表标题
        colorscale: 颜色映射
        
    Returns:
        Plotly图表对象
    """
    try:
        # 计算相关性矩阵
        corr_matrix = factor_data.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale=colorscale,
            zmid=0,
            text=corr_matrix.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 8},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=title,
            width=max(800, len(corr_matrix.columns) * 60),
            height=max(600, len(corr_matrix.index) * 40)
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制因子热力图失败: {e}")
        return go.Figure()


def create_performance_table(
    metrics: Dict[str, Any],
    title: str = "绩效指标"
) -> go.Figure:
    """
    创建绩效指标表格
    
    Args:
        metrics: 指标字典
        title: 表格标题
        
    Returns:
        Plotly图表对象
    """
    try:
        # 转换为表格格式
        table_data = []
        
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, float):
                if abs(metric_value) < 0.01 and metric_value != 0:
                    formatted_value = f"{metric_value:.6f}"
                elif abs(metric_value) < 1:
                    formatted_value = f"{metric_value:.4f}"
                else:
                    formatted_value = f"{metric_value:.2f}"
            else:
                formatted_value = str(metric_value)
            
            table_data.append([metric_name, formatted_value])
        
        # 创建表格
        fig = go.Figure(data=go.Table(
            header=dict(
                values=['指标', '数值'],
                fill_color='lightgray',
                align='left'
            ),
            cells=dict(
                values=[list(row) for row in zip(*table_data)],
                fill_color='white',
                align=['left', 'right']
            )
        ))
        
        fig.update_layout(
            title=title,
            height=200 + len(table_data) * 30
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"创建绩效表格失败: {e}")
        return go.Figure()


def plot_monthly_returns_heatmap(
    returns_data: pd.Series,
    title: str = "月度收益热力图"
) -> go.Figure:
    """
    绘制月度收益热力图
    
    Args:
        returns_data: 收益数据Series
        title: 图表标题
        
    Returns:
        Plotly图表对象
    """
    try:
        # 按月分组
        monthly_returns = returns_data.resample('M').apply(lambda x: (1 + x).prod() - 1)
        
        # 创建年-月透视表
        monthly_returns.index = pd.to_datetime(monthly_returns.index)
        pivot_table = monthly_returns.groupby([monthly_returns.index.year, monthly_returns.index.month]).first().unstack()
        
        # 重新命名列
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        pivot_table.columns = [month_names[i-1] for i in pivot_table.columns if i <= len(month_names)]
        
        # 创建热力图
        fig = go.Figure(data=go.Heatmap(
            z=pivot_table.values,
            x=pivot_table.columns,
            y=pivot_table.index,
            colorscale='RdYlGn',
            text=np.round(pivot_table.values * 100, 1),
            texttemplate="%{text}%",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='月份',
            yaxis_title='年份',
            height=max(400, len(pivot_table) * 40)
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制月度收益热力图失败: {e}")
        return go.Figure()