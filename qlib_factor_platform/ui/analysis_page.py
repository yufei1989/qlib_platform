# -*- coding: utf-8 -*-
"""
因子分析页面 — IC分析 / 分层分析 / 相关性分析

依赖：需先在「因子管理 → 因子计算」中计算出因子值（存入 session_state.factor_results）
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from qlib_factor_platform.data.manager import DataManager


def show_analysis_page():
    st.markdown('<h1 class="main-header">📊 因子分析</h1>', unsafe_allow_html=True)

    if "data_manager" not in st.session_state:
        st.session_state.data_manager = DataManager()
    dm = st.session_state.data_manager

    if "factor_results" not in st.session_state:
        st.warning("请先在「因子管理 → 因子计算」中计算因子")
        return

    tab1, tab2, tab3 = st.tabs(["📈 IC分析", "📊 分层分析", "🔗 相关性分析"])
    with tab1:
        show_ic_analysis(dm)
    with tab2:
        show_layer_analysis(dm)
    with tab3:
        show_correlation_analysis(dm)


# ═══════════════════════════════════════════════════════
# 工具：从 Qlib 读收盘价
# ═══════════════════════════════════════════════════════

def _get_qlib_close(instruments, start_date, end_date):
    """从 Qlib 读取收盘价，返回 (date × instrument) 的 DataFrame"""
    from qlib.data import D

    # 转 Qlib 格式
    qlib_instrs = []
    for s in instruments:
        if s.endswith(".SH"):
            qlib_instrs.append("SH" + s[:-3])
        elif s.endswith(".SZ"):
            qlib_instrs.append("SZ" + s[:-3])
        else:
            qlib_instrs.append(s)

    df = D.features(
        instruments=qlib_instrs,
        fields=["$close"],
        start_time=start_date,
        end_time=end_date,
        freq="day",
    )
    if df is None or df.empty:
        return pd.DataFrame()
    # D.features 返回 multi-index (instrument, datetime), unstack 成 date × instrument
    return df.iloc[:, 0].unstack("instrument")


def _calc_forward_returns(close_df, forward_period):
    """从收盘价 DataFrame 计算未来收益率"""
    return close_df.pct_change(forward_period).shift(-forward_period)


# ═══════════════════════════════════════════════════════
# IC 分析
# ═══════════════════════════════════════════════════════

def show_ic_analysis(dm):
    st.markdown("### 📈 IC分析")

    factor_results = st.session_state.factor_results
    if not factor_results:
        st.warning("没有可分析的因子数据")
        return

    selected_factor = st.selectbox(
        "选择要分析的因子", list(factor_results.keys()), key="ic_factor"
    )
    if not selected_factor:
        return

    factor_data = factor_results[selected_factor]
    if factor_data.empty:
        st.error("因子数据为空")
        return

    st.markdown("#### ⚙️ 分析配置")
    col1, col2, col3 = st.columns(3)
    with col1:
        forward_period = st.selectbox("预测周期", [1, 5, 10, 20], index=1, key="ic_period")
    with col2:
        ic_method = st.selectbox("IC方法", ["Pearson", "Spearman"], index=0, key="ic_method")
    with col3:
        rolling_window = st.slider("滚动窗口", 5, 60, 20, key="ic_window")

    if st.button("🧮 计算IC", type="primary"):
        with st.spinner("从 Qlib 读取价格数据并计算 IC..."):
            try:
                # 因子数据已是 行=日期 × 列=股票 结构
                start = str(factor_data.index.min())[:10]
                end = str(factor_data.index.max())[:10]
                stocks = list(factor_data.columns)
                close_df = _get_qlib_close(stocks, start, end)
                if close_df.empty:
                    st.error("无法从 Qlib 读取价格数据")
                    return

                # 计算未来收益率
                returns_df = _calc_forward_returns(close_df, forward_period)
                if returns_df.empty:
                    st.error("无法计算收益率")
                    return

                # 对齐因子与收益率
                common_dates = factor_data.index.intersection(returns_df.index)
                common_stocks = factor_data.columns.intersection(returns_df.columns)
                if len(common_dates) < 5 or len(common_stocks) < 10:
                    st.error("因子数据与价格数据交集不足")
                    return

                fac = factor_data.loc[common_dates, common_stocks]
                ret = returns_df.loc[common_dates, common_stocks]

                # 逐日计算 IC
                ic_rows = []
                for dt in common_dates:
                    fv = fac.loc[dt].dropna()
                    rv = ret.loc[dt].dropna()
                    shared = fv.index.intersection(rv.index)
                    if len(shared) < 10:
                        continue
                    a, b = fv[shared].values, rv[shared].values
                    r, p = (stats.pearsonr(a, b) if ic_method == "Pearson" else stats.spearmanr(a, b))
                    ic_rows.append({"date": dt, "ic": r, "p_value": p, "count": len(shared)})

                if not ic_rows:
                    st.error("没有足够的数据点计算IC")
                    return

                ic_df = pd.DataFrame(ic_rows).set_index("date")
                ic_df["ic_rolling"] = ic_df["ic"].rolling(rolling_window, min_periods=5).mean()

                st.session_state.ic_results = {
                    "ic_series": ic_df,
                    "ic_mean": ic_df["ic"].mean(),
                    "ic_std": ic_df["ic"].std(),
                    "ic_ir": ic_df["ic"].mean() / max(ic_df["ic"].std(), 1e-12),
                    "ic_positive_rate": (ic_df["ic"] > 0).mean(),
                    "ic_abs_mean": ic_df["ic"].abs().mean(),
                    "total_observations": len(ic_df),
                }
                st.success("IC 计算完成")
            except Exception as e:
                st.error(f"IC 计算失败: {e}")

    if "ic_results" in st.session_state:
        _display_ic_results(st.session_state.ic_results, selected_factor)


def _display_ic_results(ic_results, factor_name):
    ic_df = ic_results["ic_series"]
    st.markdown("#### 📊 IC统计摘要")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("IC均值", f"{ic_results['ic_mean']:.4f}")
    c2.metric("IC标准差", f"{ic_results['ic_std']:.4f}")
    c3.metric("IC_IR", f"{ic_results['ic_ir']:.4f}")
    c4.metric("IC胜率", f"{ic_results['ic_positive_rate']:.2%}")

    st.markdown("#### 📈 IC时间序列")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("IC值", "滚动IC均值"), row_heights=[0.6, 0.4])
    fig.add_trace(go.Scatter(x=ic_df.index, y=ic_df["ic"], mode="lines+markers",
                              name="IC", line=dict(color="blue")), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
    fig.add_trace(go.Scatter(x=ic_df.index, y=ic_df["ic_rolling"], mode="lines",
                              name="滚动IC", line=dict(color="green")), row=2, col=1)
    fig.update_layout(title=f"{factor_name} - IC分析", height=600, showlegend=True)
    st.plotly_chart(fig, width="stretch", key=f"ic_chart_{factor_name}")

    st.markdown("#### 📊 IC分布")
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(x=ic_df["ic"], nbinsx=30, name="IC分布"))
    fig2.add_vline(x=ic_results["ic_mean"], line_dash="dash", line_color="red",
                   annotation_text=f"均值: {ic_results['ic_mean']:.4f}")
    fig2.update_layout(title="IC值分布", xaxis_title="IC值", yaxis_title="频次", height=400)
    st.plotly_chart(fig2, width="stretch", key=f"ic_dist_{factor_name}")


# ═══════════════════════════════════════════════════════
# 分层分析
# ═══════════════════════════════════════════════════════

def show_layer_analysis(dm):
    st.markdown("### 📊 分层分析")

    factor_results = st.session_state.factor_results
    if not factor_results:
        st.warning("没有可分析的因子数据")
        return

    selected_factor = st.selectbox("选择要分析的因子", list(factor_results.keys()), key="layer_factor")
    if not selected_factor:
        return

    factor_data = factor_results[selected_factor]
    if factor_data.empty:
        st.error("因子数据为空")
        return

    st.markdown("#### ⚙️ 分析配置")
    col1, col2, col3 = st.columns(3)
    with col1:
        n_layers = st.selectbox("分层数量", [3, 5, 10], index=1, key="layer_n")
    with col2:
        forward_period = st.selectbox("预测周期", [1, 5, 10, 20], index=1, key="layer_period")
    with col3:
        weight_method = st.selectbox("加权方法", ["等权重"], index=0, key="layer_weight")

    if st.button("📊 开始分层分析", type="primary"):
        with st.spinner("从 Qlib 读取价格数据并进行分层分析..."):
            try:
                start = str(factor_data.index.min())[:10]
                end = str(factor_data.index.max())[:10]
                stocks = list(factor_data.columns)
                close_df = _get_qlib_close(stocks, start, end)
                if close_df.empty:
                    st.error("无法从 Qlib 读取价格数据")
                    return

                returns_df = _calc_forward_returns(close_df, forward_period)
                if returns_df.empty:
                    st.error("无法计算收益率")
                    return

                # 对齐
                common_dates = factor_data.index.intersection(returns_df.index)
                common_stocks = factor_data.columns.intersection(returns_df.columns)
                fac = factor_data.loc[common_dates, common_stocks]
                ret = returns_df.loc[common_dates, common_stocks]

                layers = {}
                for dt in common_dates:
                    fv = fac.loc[dt].dropna()
                    if len(fv) < n_layers * 2:
                        continue
                    qs = np.linspace(0, 1, n_layers + 1)
                    layer_ret = {}
                    for i in range(n_layers):
                        lo, hi = qs[i], qs[i + 1]
                        if i == n_layers - 1:
                            mask = (fv >= fv.quantile(lo)) & (fv <= fv.quantile(hi))
                        else:
                            mask = (fv >= fv.quantile(lo)) & (fv < fv.quantile(hi))
                        stock_r = ret.loc[dt, fv[mask].index].dropna()
                        if len(stock_r):
                            layer_ret[f"Layer_{i+1}"] = stock_r.mean()
                    if layer_ret:
                        layers[dt] = layer_ret

                if not layers:
                    st.error("没有足够的数据进行分层分析")
                    return

                layer_df = pd.DataFrame.from_dict(layers, orient="index")
                layer_cum = (1 + layer_df).cumprod()

                layer_stats = {}
                for col in layer_df.columns:
                    r = layer_df[col].dropna()
                    if len(r) > 0:
                        peak = layer_cum[col].expanding().max()
                        dd = (layer_cum[col] - peak) / peak
                        layer_stats[col] = {
                            "total_return": layer_cum[col].iloc[-1] - 1,
                            "annual_return": layer_cum[col].iloc[-1] ** (252 / len(layer_cum)) - 1,
                            "volatility": r.std() * np.sqrt(252),
                            "sharpe_ratio": r.mean() / max(r.std(), 1e-12) * np.sqrt(252),
                            "max_drawdown": dd.min(),
                        }

                st.session_state.layer_results = {
                    "layer_returns": layer_df,
                    "layer_cumulative": layer_cum,
                    "layer_stats": layer_stats,
                }
                st.success("分层分析完成")
            except Exception as e:
                st.error(f"分层分析失败: {e}")

    if "layer_results" in st.session_state:
        _display_layer_results(st.session_state.layer_results, selected_factor)


def _display_layer_results(rs, factor_name):
    lc = rs["layer_cumulative"]
    ls = rs["layer_stats"]
    st.markdown("#### 📈 分层收益曲线")
    colors = ["red", "orange", "yellow", "lightgreen", "green", "blue", "purple"]
    fig = go.Figure()
    for i, col in enumerate(lc.columns):
        fig.add_trace(go.Scatter(x=lc.index, y=lc[col], mode="lines",
                                  name=col, line=dict(color=colors[i % len(colors)])))
    fig.update_layout(title=f"{factor_name} - 分层收益", xaxis_title="日期",
                      yaxis_title="累计收益", height=500, showlegend=True)
    st.plotly_chart(fig, width="stretch", key=f"layer_chart_{factor_name}")

    st.markdown("#### 📊 分层统计")
    rows = []
    for ln, s in ls.items():
        rows.append({"分层": ln, "总收益率": f"{s['total_return']:.2%}",
                     "年化收益率": f"{s['annual_return']:.2%}",
                     "年化波动率": f"{s['volatility']:.2%}",
                     "夏普比率": f"{s['sharpe_ratio']:.4f}",
                     "最大回撤": f"{s['max_drawdown']:.2%}"})
    st.dataframe(pd.DataFrame(rows), width="stretch")

    st.markdown("#### 📊 收益对比")
    names = list(ls.keys())
    vals = [ls[n]["total_return"] for n in names]
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=names, y=vals, marker_color=["red" if v < 0 else "green" for v in vals]))
    fig2.update_layout(title="各层总收益率", xaxis_title="分层", yaxis_title="总收益率", height=400)
    st.plotly_chart(fig2, width="stretch", key=f"layer_bar_{factor_name}")


# ═══════════════════════════════════════════════════════
# 相关性分析（不依赖价格数据）
# ═══════════════════════════════════════════════════════

def show_correlation_analysis(dm):
    st.markdown("### 🔗 相关性分析")

    factor_results = st.session_state.factor_results
    if not factor_results:
        st.warning("没有可分析的因子数据")
        return

    selected = st.multiselect("选择因子（2-10个）", list(factor_results.keys()),
                              default=list(factor_results.keys())[:5], key="corr_factors")
    if len(selected) < 2:
        st.warning("至少选 2 个因子")
        return
    if len(selected) > 10:
        st.warning("最多选 10 个")
        return

    if st.button("🔗 计算相关性", type="primary"):
        with st.spinner("计算中..."):
            aligned = {}
            for fn in selected:
                flat = factor_results[fn].stack().dropna()
                aligned[fn] = flat
            corr = pd.DataFrame(aligned).corr()

            st.markdown("#### 📊 因子相关性热力图")
            fig = go.Figure(data=go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.columns,
                colorscale="RdBu", zmid=0, text=corr.round(3).values,
                texttemplate="%{text}", textfont={"size": 10}))
            fig.update_layout(title="相关性矩阵", width=600, height=600)
            st.plotly_chart(fig, width="stretch", key="corr_heatmap")

            # 高相关对
            pairs = []
            for i in range(len(corr.columns)):
                for j in range(i + 1, len(corr.columns)):
                    v = corr.iloc[i, j]
                    if abs(v) > 0.7:
                        pairs.append({"因子对": f"{corr.columns[i]} - {corr.columns[j]}",
                                      "相关系数": f"{v:.4f}",
                                      "方向": "强正相关" if v > 0.7 else "强负相关"})
            if pairs:
                st.warning(f"{len(pairs)} 对高相关因子 (|r|>0.7)")
                st.dataframe(pd.DataFrame(pairs), width="stretch")
            else:
                st.success("未发现高相关因子对")

            # 分布
            vals = [corr.iloc[i, j] for i in range(len(corr.columns))
                    for j in range(i + 1, len(corr.columns))]
            if vals:
                fig2 = go.Figure()
                fig2.add_trace(go.Histogram(x=vals, nbinsx=20))
                fig2.update_layout(title="相关系数分布", xaxis_title="相关系数",
                                   yaxis_title="频次", height=400)
                st.plotly_chart(fig2, width="stretch", key="corr_dist")
                c1, c2, c3 = st.columns(3)
                c1.metric("平均相关系数", f"{np.mean(vals):.4f}")
                c2.metric("相关系数标准差", f"{np.std(vals):.4f}")
                c3.metric("高相关比例", f"{sum(1 for x in vals if abs(x)>0.7)/len(vals):.2%}")
