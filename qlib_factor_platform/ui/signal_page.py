# -*- coding: utf-8 -*-
"""
每日信号页面

提供基于已训练模型的每日 TopK 选股信号生成、展示、历史追踪功能。
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from qlib_factor_platform.signal import SignalEngine
from qlib_factor_platform.data import DataManager
from qlib_factor_platform.config import get_settings

# ---------------------------------------------------------------------------
# 股票池选项
# ---------------------------------------------------------------------------
from qlib_factor_platform.config.pools import POOL_BY_LABEL
POOL_OPTIONS = {p.label: p.key for p in POOL_BY_LABEL.values()}
POOL_LABELS = {p.key: p.label for p in POOL_BY_LABEL.values()}


def show_signal_page():
    """显示每日信号页面。"""
    st.markdown('<h1 class="main-header">每日信号</h1>', unsafe_allow_html=True)

    # ---- 初始化会话状态 ----
    _init_session_state()

    # ---- 主要内容区 ----
    tab1, tab2, tab3 = st.tabs(
        ["生成今日信号", "信号历史追踪", "模型状态"]
    )

    with tab1:
        _show_generate_tab()

    with tab2:
        _show_history_tab()

    with tab3:
        _show_model_status_tab()


# ---------------------------------------------------------------------------
# Tab 1: 生成今日信号
# ---------------------------------------------------------------------------

def _show_generate_tab():
    """生成今日信号标签页。"""
    st.markdown("### 生成今日 TopK 选股信号")

    # ---- 提示信息：无模型 ----
    engine = _get_engine()
    models = engine.list_available_models()

    if not models:
        st.warning(
            "当前没有已训练的模型。请先在"
            " **模型训练** 页面训练一个模型，再回到此处生成信号。"
        )
        st.markdown("""
        快速开始步骤：
        1. 进入 **数据管理** 页面下载数据
        2. 进入 **因子管理** 页面计算因子
        3. 进入 **模型训练** 页面训练模型
        4. 回到本页面生成每日信号
        """)
        return

    # ---- 配置区 ----
    st.markdown("#### 配置参数")

    col1, col2, col3, col4 = st.columns([2, 2, 1, 1])

    with col1:
        model_options = {
            f"{m.get('name', m.get('handler','?'))} (IC={m.get('ic',0):.4f})": m
            for m in models
        }
        selected_label = st.selectbox(
            "选择模型",
            options=list(model_options.keys()),
            help="从已训练的模型中选择一个用于信号生成",
        )
        selected_model_info = model_options[selected_label]

    with col2:
        pool_label = st.selectbox(
            "股票池",
            options=list(POOL_OPTIONS.keys()),
            index=0,
            help="选择需要打分的股票范围",
        )
        instruments = POOL_OPTIONS[pool_label]

    with col3:
        signal_date = st.date_input(
            "信号日期",
            value=None,
            key="bt_signal_date",
            help="留空则自动使用最新交易日",
        )
        signal_date_str = signal_date.strftime("%Y-%m-%d") if signal_date else None

    with col4:
        topk = st.slider(
            "TopK",
            min_value=5,
            max_value=50,
            value=10,
            step=5,
            help="选取模型打分最高的前 K 只股票",
        )

    st.markdown("---")
    generate_btn = st.button(
        "生成信号", type="primary", use_container_width=True
    )

    # ---- 模型信息 ----
    model_name = selected_model_info.get("name", "未知")
    created_at = selected_model_info.get("created_at", "未知")
    st.caption(
        f"当前模型: **{model_name}** "
        f"| IC: {selected_model_info.get('ic', 0):.4f} "
        f"| 创建时间: {created_at}"
    )

    # ---- 模型时效性提示 ----
    if created_at and created_at != "未知":
        try:
            ct = pd.to_datetime(created_at)
            days_ago = (pd.Timestamp.now() - ct).days
            if days_ago > 30:
                st.warning(
                    f"模型已训练 **{days_ago}** 天，可能已过时，"
                    "建议重新训练以反映最新市场状况。"
                )
        except Exception:
            pass

    # ---- 执行信号生成 ----
    if generate_btn:
        with st.spinner("正在加载模型并对最新交易日打分..."):
            try:
                model = engine._load_model_from_dir(selected_model_info)
                topk_df = engine.generate_topk(
                    model=model,
                    topk=topk,
                    instruments=instruments,
                    date=signal_date_str,
                )
                # 保存到会话状态
                st.session_state.signal_topk = topk_df
                st.session_state.signal_date = signal_date_str or engine._get_latest_trading_date()
                st.session_state.signal_model_name = selected_model_info.get("name", "未知")
                st.session_state.signal_instruments = instruments
                st.success(
                    f"信号生成完成！共 {len(topk_df)} 只股票入选 Top{topk}"
                )
            except Exception as exc:
                st.error(f"信号生成失败: {exc}")
                import traceback
                with st.expander("查看详细错误信息"):
                    st.code(traceback.format_exc())

    # ---- 显示信号结果 ----
    if st.session_state.signal_topk is None:
        st.info("点击 **生成今日信号** 按钮查看今日选股结果")
        return

    topk_df: pd.DataFrame = st.session_state.signal_topk
    signal_date = st.session_state.get("signal_date", "N/A")

    st.markdown("---")
    st.markdown(f"#### 今日 Top{len(topk_df)} 信号 ({signal_date})")

    # ---- 格式化显示 ----
    display_df = topk_df.copy()
    display_df = display_df.rename(
        columns={
            "rank": "排名",
            "instrument": "代码",
            "score": "模型分数",
            "close": "收盘价",
            "pct_change": "涨跌幅(%)",
        }
    )

    # 格式化数值列
    display_df["模型分数"] = display_df["模型分数"].apply(
        lambda x: f"{x:.4f}" if pd.notna(x) else "N/A"
    )

    # ---- 表格着色 ----
    _render_signal_table(display_df)

    # ---- 分数分布图 ----
    st.markdown("#### 模型分数分布")
    fig_bar = go.Figure()
    colors = _score_colors(display_df.index, len(display_df))
    fig_bar.add_trace(
        go.Bar(
            x=display_df["代码"].tolist(),
            y=[float(v) if v != "N/A" else 0 for v in display_df["模型分数"]],
            marker_color=colors,
            text=[f"{v}" for v in display_df["模型分数"]],
            textposition="outside",
        )
    )
    fig_bar.update_layout(
        title=f"Top{len(display_df)} 模型分数",
        xaxis_title="代码",
        yaxis_title="分数",
        height=400,
        showlegend=False,
    )
    st.plotly_chart(fig_bar, use_container_width=True, key="signal_score_bar")

    if "涨跌幅(%)" in display_df.columns:
        pct_col = display_df["涨跌幅(%)"]
        pct_vals = pd.to_numeric(pct_col, errors="coerce")
        fig_pct = go.Figure()
        bar_colors = ["red" if v < 0 else "green" for v in pct_vals.fillna(0)]
        fig_pct.add_trace(
            go.Bar(
                x=display_df["代码"].tolist(),
                y=pct_vals.fillna(0),
                marker_color=bar_colors,
                text=[f"{v:.2f}%" if pd.notna(v) else "" for v in pct_vals],
                textposition="outside",
            )
        )
        fig_pct.update_layout(
            title="日内涨跌幅",
            xaxis_title="代码",
            yaxis_title="涨跌幅(%)",
            height=400,
            showlegend=False,
        )
        st.plotly_chart(fig_pct, use_container_width=True, key="signal_pct_chart")

    # ---- 导出 CSV ----
    st.markdown("#### 导出信号")
    csv_data = topk_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="下载 TopK 信号 (CSV)",
        data=csv_data,
        file_name=f"topk_signals_{signal_date}.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Tab 2: 信号历史追踪
# ---------------------------------------------------------------------------

def _show_history_tab():
    """信号历史追踪标签页。"""
    st.markdown("### 信号历史追踪")

    # 获取已保存的信号历史
    if "signal_history" not in st.session_state:
        st.session_state.signal_history = []

    history = st.session_state.signal_history

    # 如果当前有信号，提供按钮添加到历史
    if st.session_state.get("signal_topk") is not None and st.session_state.get("signal_date"):
        signal_key = st.session_state.get("signal_date", "")
        already_saved = any(h.get("date") == signal_key for h in history)

        if not already_saved:
            col_btn1, col_btn2 = st.columns([1, 3])
            with col_btn1:
                if st.button("保存当前信号到历史", type="secondary"):
                    history.append({
                        "date": st.session_state.signal_date,
                        "model_name": st.session_state.get("signal_model_name", ""),
                        "instruments": st.session_state.get("signal_instruments", ""),
                        "topk_df": st.session_state.signal_topk.copy(),
                    })
                    st.session_state.signal_history = history
                    st.success("信号已保存到历史")
                    st.rerun()

    if not history:
        st.info(
            "暂无信号历史记录。在 **生成今日信号** 标签页生成信号后，"
            "点击 **保存当前信号到历史** 将其加入此处追踪。"
        )
        return

    # ---- 选择信号 ----
    date_options = [f"{h['date']} - {h.get('model_name', '未知模型')}" for h in history]
    selected_idx = st.selectbox(
        "选择历史信号日期",
        options=range(len(date_options)),
        format_func=lambda x: date_options[x],
    )

    selected = history[selected_idx]
    if selected.get("topk_df") is None:
        st.warning("该信号记录无效，请重新生成信号。")
        return
    hist_df: pd.DataFrame = selected["topk_df"].copy()

    st.markdown(f"**信号日期**: {selected['date']} | **模型**: {selected.get('model_name', 'N/A')}")
    st.markdown(f"**股票池**: {POOL_LABELS.get(selected.get('instruments', ''), selected.get('instruments', 'N/A'))}")

    # ---- 计算 forward returns ----
    st.markdown("#### 前向收益率追踪")

    forward_days = st.multiselect(
        "向前天数",
        options=[1, 3, 5, 10, 20],
        default=[1, 3, 5],
        help="选择需要计算的前向持有期",
    )

    if st.button("计算前向收益率", type="primary"):
        with st.spinner("正在获取价格数据并计算前向收益率..."):
            try:
                engine = _get_engine()
                tracked = engine.track_performance(
                    signal_date=selected["date"],
                    signals=hist_df,
                    forward_days=forward_days,
                )
                st.session_state.tracked_result = tracked
                st.session_state.tracked_date = selected["date"]
                st.session_state.tracked_forward_days = forward_days
            except Exception as exc:
                st.error(f"计算前向收益率失败: {exc}")

    # ---- 显示追踪结果 ----
    if st.session_state.get("tracked_result") is None:
        return

    tracked = st.session_state.tracked_result
    tracked_date = st.session_state.get("tracked_date", "")

    display_df = tracked.copy()
    display_df = display_df.rename(
        columns={
            "rank": "排名",
            "instrument": "代码",
            "score": "模型分数",
            "close": "信号日收盘价",
            "pct_change": "信号日涨跌幅(%)",
        }
    )

    # 格式化
    display_df["模型分数"] = display_df["模型分数"].apply(
        lambda x: f"{x:.4f}" if pd.notna(x) else "N/A"
    )

    _render_signal_table(display_df)

    # ---- 前向收益汇总 ----
    st.markdown("#### 前向收益率汇总")
    forward_days_used = st.session_state.get("tracked_forward_days", [])

    col_metrics = st.columns(len(forward_days_used) + 1)

    with col_metrics[0]:
        st.metric("信号数量", len(tracked))

    for i, days in enumerate(forward_days_used):
        col_name = f"return_T+{days}"
        if col_name in tracked.columns:
            series = tracked[col_name].dropna()
            if len(series) > 0:
                win_rate = (series > 0).mean() * 100
                avg_ret = series.mean()
                with col_metrics[i + 1]:
                    st.metric(
                        f"T+{days} 平均收益",
                        f"{avg_ret:.2f}%",
                        delta=f"胜率 {win_rate:.0f}%",
                    )

    # ---- 前向收益图表 ----
    if forward_days_used:
        st.markdown("#### 前向收益率分布")
        chart_data = []
        for days in forward_days_used:
            col_name = f"return_T+{days}"
            if col_name in tracked.columns:
                series = tracked[col_name].dropna()
                for val in series:
                    chart_data.append({"持有期": f"T+{days}", "收益率(%)": val})

        if chart_data:
            chart_df = pd.DataFrame(chart_data)
            fig_box = go.Figure()
            for hold in [f"T+{d}" for d in forward_days_used]:
                sub = chart_df[chart_df["持有期"] == hold]
                fig_box.add_trace(
                    go.Box(
                        y=sub["收益率(%)"],
                        name=hold,
                        boxmean="sd",
                    )
                )
            fig_box.add_hline(
                y=0,
                line_dash="dash",
                line_color="gray",
                annotation_text="零收益线",
            )
            fig_box.update_layout(
                title=f"信号 {tracked_date} 前向收益率分布",
                yaxis_title="收益率 (%)",
                height=400,
            )
            st.plotly_chart(fig_box, use_container_width=True, key="history_box_chart")


# ---------------------------------------------------------------------------
# Tab 3: 模型状态
# ---------------------------------------------------------------------------

def _show_model_status_tab():
    """模型状态标签页。"""
    st.markdown("### 模型状态一览")

    engine = _get_engine()
    models = engine.list_available_models()

    if not models:
        st.warning("当前没有已训练的模型记录。")
        return

    st.markdown(f"共发现 **{len(models)}** 个模型记录")

    status_rows = []
    for m in models:
        created_at = m.get("created_at", "未知")
        try:
            ct = pd.to_datetime(created_at)
            days_ago = (pd.Timestamp.now() - ct).days
            stale = "过期" if days_ago > 30 else "正常"
        except Exception:
            days_ago = "N/A"
            stale = "未知"

        status_rows.append({
            "模型名称": m.get("name", ""),
            "模型类型": m.get("model_type", ""),
            "因子集": m.get("handler", ""),
            "IC": f"{m.get('ic', 0):.4f}",
            "ICIR": f"{m.get('icir', 0):.4f}",
            "Rank IC": f"{m.get('rank_ic', 0):.4f}",
            "创建时间": str(created_at),
            "距今天数": days_ago,
            "状态": stale,
        })

    status_df = pd.DataFrame(status_rows)

    # 状态着色
    def _style_status(val):
        if val == "过期":
            return "background-color: #f8d7da; color: #721c24"
        return "background-color: #d4edda; color: #155724"

    styled_df = status_df.style.applymap(
        _style_status, subset=["状态"]
    )
    st.dataframe(styled_df, use_container_width=True)

    # 时效性分布图
    valid_models = [r for r in status_rows if isinstance(r["距今天数"], (int, float))]
    if valid_models:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=[r["实验名称"] for r in valid_models],
                y=[r["距今天数"] for r in valid_models],
                marker_color=[
                    "red" if r["距今天数"] > 30 else "green"
                    for r in valid_models
                ],
                text=[f"{r['距今天数']}天" for r in valid_models],
                textposition="outside",
            )
        )
        fig.add_hline(
            y=30,
            line_dash="dash",
            line_color="orange",
            annotation_text="30天过期线",
        )
        fig.update_layout(
            title="模型距今天数",
            xaxis_title="模型",
            yaxis_title="距今天数",
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True, key="model_staleness_chart")


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _init_session_state():
    """初始化 Streamlit 会话状态。"""
    defaults = {
        "signal_engine": None,
        "signal_topk": None,
        "signal_date": None,
        "signal_model_name": None,
        "signal_instruments": None,
        "signal_history": [],
        "tracked_result": None,
        "tracked_date": None,
        "tracked_forward_days": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _get_engine() -> SignalEngine:
    """懒加载 SignalEngine 单例。"""
    if st.session_state.signal_engine is None:
        st.session_state.signal_engine = SignalEngine()
    return st.session_state.signal_engine


def _score_colors(indices, total: int) -> list:
    """生成从绿到红的渐变颜色列表（绿色=高排名，红色=低排名）。"""
    import matplotlib.colors as mcolors
    if total <= 1:
        return ["green"]
    colors = []
    for i in indices if hasattr(indices, "__iter__") else range(total):
        ratio = i / max(total - 1, 1)
        # green at 0, yellow at 0.5, red at 1
        if ratio <= 0.5:
            r = int(255 * (ratio * 2))
            g = 255
        else:
            r = 255
            g = int(255 * (2 - ratio * 2))
        colors.append(f"rgb({r},{g},0)")
    return colors


def _render_signal_table(display_df: pd.DataFrame):
    """渲染信号表格。"""
    if len(display_df) == 0:
        st.info("无信号数据")
        return
    st.dataframe(display_df, use_container_width=True, hide_index=True)
