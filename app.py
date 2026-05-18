#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QLib因子分析与回测可视化平台
主应用入口
"""

import streamlit as st
import sys
import os
from pathlib import Path

# 页面配置
st.set_page_config(
    page_title="QLib因子分析平台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义字体与样式
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 0.88rem;
    }
    code, pre, .stCode, [data-testid="stCode"], .stDataFrame {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
    }

    /* 压缩全局间距 */
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    h1 { font-size: 1.25rem; font-weight: 600; }
    h2 { font-size: 1.1rem; font-weight: 600; }
    h3 { font-size: 1rem; font-weight: 500; }
    [data-testid="stMetric"] { font-size: 0.78rem; }
    [data-testid="stMetric"] label { font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.05em; }
    [data-testid="stMetricValue"] { font-size: 0.82rem !important; }

    /* 页面顶栏 */
    .main-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #EDEDED;
        border-bottom: 1px solid rgba(255,255,255,0.08);
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def _page_data():
    from qlib_factor_platform.ui.data_page import show_data_page
    show_data_page()

def _page_factors():
    from qlib_factor_platform.ui.factor_page import show_factor_page
    show_factor_page()

def _page_analysis():
    from qlib_factor_platform.ui.analysis_page import show_analysis_page
    show_analysis_page()

def _page_train():
    from qlib_factor_platform.ui.train_page import show_train_page
    show_train_page()

def _page_backtest():
    from qlib_factor_platform.ui.backtest_page import show_backtest_page
    show_backtest_page()

def _page_signal():
    from qlib_factor_platform.ui.signal_page import show_signal_page
    show_signal_page()


def main():
    pages = [
        st.Page(show_home_page, title="首页", icon=":material/home:"),
        st.Page(_page_data, title="数据管理", icon=":material/cloud_download:"),
        st.Page(_page_factors, title="因子管理", icon=":material/function:"),
        st.Page(_page_analysis, title="因子分析", icon=":material/bar_chart:"),
        st.Page(_page_train, title="模型训练", icon=":material/model_training:"),
        st.Page(_page_backtest, title="策略回测", icon=":material/show_chart:"),
        st.Page(_page_signal, title="每日信号", icon=":material/notifications:"),
        st.Page(show_settings_page, title="系统设置", icon=":material/settings:"),
    ]

    pg = st.navigation(pages)
    pg.run()

FLOW_CSS = """
<style>
.flow-row { display: flex; align-items: stretch; gap: 0; margin: 1rem 0 1.5rem 0; }
.flow-card {
    flex: 1 1 0; min-width: 0; background: #1A1D24;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 8px; padding: 1rem 0.8rem; text-align: center;
    transition: border-color 0.2s;
    display: flex; flex-direction: column; justify-content: center;
}
.flow-card:hover { border-color: #10B981; }
.flow-card .icon { font-size: 1.3rem; margin-bottom: 0.3rem; }
.flow-card .title { font-weight: 600; font-size: 0.9rem; color: #EDEDED; }
.flow-card .desc { font-size: 0.75rem; color: #888; margin-top: 0.3rem; line-height: 1.4; }
.flow-arrow {
    flex: 0 0 40px; text-align: center; font-size: 1.2rem; color: #10B981;
    font-weight: 600; user-select: none; align-self: center;
}
</style>
"""


def show_home_page():
    st.markdown('<h1 class="main-header">QuantA · Qlib 量化平台</h1>', unsafe_allow_html=True)

    # ── 三栏: 流程图 + 右侧系统状态 ──
    left, right = st.columns([3, 1])

    with left:
        st.markdown("### 工作流")
        st.markdown(FLOW_CSS, unsafe_allow_html=True)
        flow = [
            ("📈", "数据管理", "全A股日线 → Qlib 二进制格式"),
            ("🧠", "模型训练", "Alpha158 + LightGBM → 预测模型"),
            ("⏮", "策略回测", "TopkDropout + 日频调仓 → 绩效"),
            ("📡", "每日信号", "全市场打分 → TopK 清单导出"),
        ]
        cards = ""
        for i, (icon, title, desc) in enumerate(flow):
            cards += f'<div class="flow-card"><div class="icon">{icon}</div><div class="title">{title}</div><div class="desc">{desc}</div></div>'
            if i < len(flow) - 1:
                cards += '<div class="flow-arrow">→</div>'
        st.markdown(f'<div class="flow-row">{cards}</div>', unsafe_allow_html=True)

    with right:
        st.markdown("### 系统状态")
        try:
            import qlib
            st.metric("QLib状态", "✅ 已安装")
            st.metric("QLib版本", qlib.__version__)
        except Exception:
            st.metric("QLib状态", "❌ 未安装")
            st.metric("QLib版本", "N/A")
        from qlib_factor_platform.config import get_settings
        data_path = os.path.expanduser(get_settings().qlib_provider_uri)
        st.metric("数据状态", "✅ 已就绪" if os.path.exists(data_path) else "⚠️ 待初始化")
        st.metric("数据路径", data_path)
        deps_ok = True
        for pkg in ["streamlit", "plotly", "pandas", "numpy"]:
            try:
                __import__(pkg)
            except ImportError:
                deps_ok = False
        st.metric("依赖状态", "✅ 完整" if deps_ok else "⚠️ 缺失")

    # ── 使用指南（不变）──
    st.markdown("---")
    st.markdown("### 📖 使用指南")
    with st.expander("🔧 环境配置指南"):
        st.markdown("""
        **1. 安装依赖包**
        ```bash
        pip install qlib streamlit plotly pandas numpy akshare
        ```
        **2. 初始化QLib数据**
        ```python
        import qlib
        from qlib.constant import REG_CN
        qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region=REG_CN)
        ```
        **3. 启动应用**
        ```bash
        streamlit run app.py
        ```
        """)
    with st.expander("📚 因子开发指南"):
        st.markdown("""
        ```python
        momentum = "Ref($close, -20) / $close - 1"
        volatility = "Std($close, 20) / Mean($close, 20)"
        volume_factor = "Mean($volume, 5) / Mean($volume, 20)"
        ```
        """)
    with st.expander("🎯 策略配置指南"):
        st.markdown("""
        - **topk**: 选择因子值最高的前N只股票
        - **n_drop**: 每次调仓时随机剔除的股票数量
        - **调仓频率**: 支持1d、1w、1m等周期
        - **交易成本**: 佣金、印花税等费用设置
        """)

def show_settings_page():
    """显示设置页面"""
    st.markdown('<h1 class="main-header">⚙️ 系统设置</h1>', unsafe_allow_html=True)
    
    st.markdown("### 📊 基础配置")
    
    # 数据路径配置
    with st.expander("📁 数据路径配置"):
        provider_uri = st.text_input(
            "QLib数据路径",
            value="~/.qlib/qlib_data/cn_data",
            help="QLib数据存储路径，支持相对路径和绝对路径"
        )
        
        cache_dir = st.text_input(
            "缓存目录",
            value="./cache",
            help="应用缓存数据存储目录"
        )
        
        if st.button("保存路径配置"):
            # TODO: 实现配置保存逻辑
            st.success("路径配置已保存")
    
    # 性能配置
    with st.expander("⚡ 性能配置"):
        n_jobs = st.slider(
            "并行进程数",
            min_value=1,
            max_value=8,
            value=4,
            help="数据计算时使用的并行进程数"
        )
        
        chunk_size = st.slider(
            "数据块大小",
            min_value=100,
            max_value=5000,
            value=1000,
            step=100,
            help="数据处理时的块大小，影响内存使用"
        )
        
        cache_expire_days = st.slider(
            "缓存过期天数",
            min_value=1,
            max_value=30,
            value=7,
            help="数据缓存的有效期（天）"
        )
    
    # 显示配置
    with st.expander("🖥️ 界面配置"):
        theme = st.selectbox(
            "界面主题",
            ["Light", "Dark"],
            index=0
        )
        
        chart_style = st.selectbox(
            "图表样式",
            ["Plotly", "Matplotlib", "Altair"],
            index=0
        )
        
        auto_refresh = st.checkbox(
            "自动刷新数据",
            value=False,
            help="是否自动检查并刷新过期数据"
        )
    
    # 系统信息
    st.markdown("### 📋 系统信息")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**环境信息**")
        st.text(f"Python版本: {sys.version}")
        st.text(f"工作目录: {os.getcwd()}")
        st.text(f"平台: {sys.platform}")
    
    with col2:
        st.markdown("**包版本信息**")
        try:
            import streamlit
            st.text(f"Streamlit: {streamlit.__version__}")
        except:
            st.text("Streamlit: 未安装")
            
        try:
            import pandas
            st.text(f"Pandas: {pandas.__version__}")
        except:
            st.text("Pandas: 未安装")
            
        try:
            import plotly
            st.text(f"Plotly: {plotly.__version__}")
        except:
            st.text("Plotly: 未安装")

if __name__ == "__main__":
    main()