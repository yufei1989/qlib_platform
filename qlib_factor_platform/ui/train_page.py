# -*- coding: utf-8 -*-
"""
模型训练页面
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import traceback

from qlib_factor_platform.data import DataManager

# 股票代码 → Qlib 格式: 000001.SZ → SZ000001
def _to_qlib_instruments(stocks):
    result = []
    for s in stocks:
        if s.endswith(".SH"):
            result.append("SH" + s[:-3])
        elif s.endswith(".SZ"):
            result.append("SZ" + s[:-3])
        else:
            result.append(s)
    return result
from qlib_factor_platform.model.trainer import ModelTrainer
from qlib_factor_platform.config import get_settings


# ---------------------------------------------------------------------------
# 常量映射
# ---------------------------------------------------------------------------

from qlib_factor_platform.config.pools import POOL_LABELS
POOL_MAP = {l: l for l in POOL_LABELS}

# 模型类型 -> 显示名称 / 内部标识
MODEL_OPTIONS = {
    "LightGBM": "lightgbm",
    "XGBoost": "xgboost",
    "CatBoost": "catboost",
}

# 因子集选项
FACTOR_SET_OPTIONS = {
    "Alpha158": "Alpha158",
    "Alpha360": "Alpha360",
}


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def show_train_page():
    """显示模型训练页面。"""
    st.markdown('<h1 class="main-header">🎓 模型训练</h1>', unsafe_allow_html=True)

    # ---------- 初始化 session state ----------
    if "trainer" not in st.session_state:
        try:
            st.session_state.trainer = ModelTrainer(get_settings())
        except Exception as e:
            st.session_state.trainer = None
            st.session_state.trainer_error = str(e)

    if "train_results" not in st.session_state:
        st.session_state.train_results = None

    if "training_in_progress" not in st.session_state:
        st.session_state.training_in_progress = False

    trainer: ModelTrainer = st.session_state.trainer

    # ---------- Qlib 状态检查 ----------
    if trainer is None or not trainer._qlib_initialized:
        st.error(
            "QLib 数据未就绪，无法进行模型训练。\n\n"
            "请先前往 **数据管理** 页面拉取数据。"
        )
        if hasattr(st.session_state, "trainer_error"):
            with st.expander("详细错误信息"):
                st.code(st.session_state.trainer_error)
        return

    # ---------- 侧边栏配置 ----------
    with st.sidebar:
        st.markdown("### ⚙️ 训练配置")

        # 因子集
        factor_set_label = st.selectbox(
            "因子集",
            list(FACTOR_SET_OPTIONS.keys()),
            index=0,
            key="train_factor_set",
        )
        dataset_handler = FACTOR_SET_OPTIONS[factor_set_label]

        st.markdown("---")

        # 模型选择
        model_label = st.selectbox(
            "模型",
            list(MODEL_OPTIONS.keys()),
            index=0,
            key="train_model_type",
        )
        model_type = MODEL_OPTIONS[model_label]

        st.markdown("---")

        # 模型超参数 (可折叠)
        with st.expander("🔧 模型超参数", expanded=False):
            learning_rate = st.number_input(
                "learning_rate",
                min_value=0.001,
                max_value=0.5,
                value=0.05,
                step=0.005,
                format="%.3f",
                key="hp_learning_rate",
                help="学习率",
            )

            if model_label == "LightGBM":
                num_leaves = st.slider(
                    "num_leaves",
                    min_value=16,
                    max_value=512,
                    value=128,
                    step=16,
                    key="hp_num_leaves",
                    help="叶子节点数",
                )
                max_depth = st.slider(
                    "max_depth",
                    min_value=2,
                    max_value=20,
                    value=8,
                    step=1,
                    key="hp_max_depth",
                    help="最大深度",
                )
                num_boost_round = st.slider(
                    "num_boost_round",
                    min_value=50,
                    max_value=2000,
                    value=300,
                    step=50,
                    key="hp_num_boost_round",
                    help="迭代轮数",
                )
            elif model_label == "XGBoost":
                max_depth = st.slider(
                    "max_depth",
                    min_value=2,
                    max_value=20,
                    value=6,
                    step=1,
                    key="hp_max_depth",
                )
                num_boost_round = st.slider(
                    "n_estimators",
                    min_value=50,
                    max_value=2000,
                    value=300,
                    step=50,
                    key="hp_num_boost_round",
                )
            elif model_label == "CatBoost":
                max_depth = st.slider(
                    "max_depth",
                    min_value=2,
                    max_value=16,
                    value=6,
                    step=1,
                    key="hp_max_depth",
                )
                num_boost_round = st.slider(
                    "iterations",
                    min_value=50,
                    max_value=2000,
                    value=300,
                    step=50,
                    key="hp_num_boost_round",
                )

        st.markdown("---")

        # 时间范围
        st.markdown("**时间范围**")
        today = datetime.today()

        train_start = st.date_input(
            "训练开始",
            value=datetime(2023, 1, 1),
            key="train_start",
        )
        train_end = st.date_input(
            "训练结束",
            value=datetime(2024, 12, 31),
            key="train_end",
        )
        valid_start = st.date_input(
            "验证开始",
            value=datetime(2025, 1, 1),
            key="valid_start",
        )
        valid_end = st.date_input(
            "验证结束",
            value=datetime(2025, 9, 30),
            key="valid_end",
        )

        st.markdown("---")

        # 股票池
        stock_pool_label = st.selectbox(
            "股票池",
            list(POOL_MAP.keys()),
            index=0,
            key="train_stock_pool",
        )
        pool = POOL_MAP[stock_pool_label]

        # 获取该池子的实际股票列表
        if "data_manager" not in st.session_state:
            st.session_state.data_manager = DataManager(get_settings())
        raw_stocks = st.session_state.data_manager.get_stock_list(pool)
        instruments = _to_qlib_instruments(raw_stocks)

    # ---------- 主要内容区: 两栏布局 ----------
    tab1, tab2, tab3 = st.tabs(["🚀 开始训练", "📊 训练结果", "📋 模型列表"])

    # =======================================================================
    # Tab 1: 训练
    # =======================================================================
    with tab1:
        st.markdown("### 🚀 开始训练")

        # 汇总当前设置
        col_info_1, col_info_2, col_info_3 = st.columns(3)
        with col_info_1:
            st.markdown(
                f"**因子集**: {factor_set_label}\n\n"
                f"**模型**: {model_label}\n\n"
                f"**股票池**: {stock_pool_label}"
            )
        with col_info_2:
            st.markdown(
                f"**训练期**: {train_start} ~ {train_end}\n\n"
                f"**验证期**: {valid_start} ~ {valid_end}"
            )
        with col_info_3:
            test_start_dt = valid_end + timedelta(days=1)
            test_end_dt = today
            st.markdown(
                f"**测试期**: {test_start_dt} ~ {test_end_dt.date()}\n\n"
                f"(自动 = 验证结束次日 ~ 今天)"
            )

        # 训练按钮
        can_train = not st.session_state.training_in_progress
        if st.button("🎯 开始训练", type="primary", disabled=not can_train, width='stretch'):
            st.session_state.training_in_progress = True
            st.session_state.train_results = None

            # 构建模型参数
            model_params = {
                "learning_rate": st.session_state.get("hp_learning_rate", 0.05),
                "num_boost_round": st.session_state.get("hp_num_boost_round", 300),
            }
            if model_label == "LightGBM":
                model_params["num_leaves"] = st.session_state.get("hp_num_leaves", 128)
                model_params["max_depth"] = st.session_state.get("hp_max_depth", 8)
            elif model_label in ("XGBoost", "CatBoost"):
                model_params["max_depth"] = st.session_state.get("hp_max_depth", 6)
            if model_label == "XGBoost":
                model_params["n_estimators"] = model_params.pop("num_boost_round", 300)

            # 进度条
            progress_bar = st.progress(0)
            status_text = st.empty()

            def _on_progress(pct):
                progress_bar.progress(min(pct, 1.0))

            try:
                status_text.text("正在创建数据处理器...")
                _on_progress(0.05)

                test_start_str = (valid_end + timedelta(days=1)).strftime("%Y-%m-%d")
                test_end_str = today.strftime("%Y-%m-%d")

                results = trainer.train(
                    dataset_handler=dataset_handler,
                    model_type=model_type,
                    model_params=model_params,
                    train_start=train_start.strftime("%Y-%m-%d"),
                    train_end=train_end.strftime("%Y-%m-%d"),
                    valid_start=valid_start.strftime("%Y-%m-%d"),
                    valid_end=valid_end.strftime("%Y-%m-%d"),
                    test_start=test_start_str,
                    test_end=test_end_str,
                    instruments=instruments,
                    progress_callback=_on_progress,
                )

                _on_progress(0.9)
                status_text.text("训练完成，计算指标...")

                st.session_state.train_results = results
                _on_progress(1.0)
                status_text.text("训练完成！")

                # 显示核心指标
                st.success("模型训练成功！")
                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("IC", f"{results.get('ic', 0):.4f}")
                with metric_cols[1]:
                    st.metric("ICIR", f"{results.get('icir', 0):.4f}")
                with metric_cols[2]:
                    st.metric("Rank IC", f"{results.get('rank_ic', 0):.4f}")
                with metric_cols[3]:
                    model_path = results.get("model_path", "")
                    if model_path:
                        import os
                        dir_name = os.path.basename(model_path)
                        st.metric("模型", dir_name[:20] + "..." if len(dir_name) > 20 else dir_name)

                st.balloons()

            except Exception as e:
                st.error(f"训练失败: {str(e)}")
                with st.expander("详细错误信息"):
                    st.code(traceback.format_exc())
                progress_bar.empty()
                status_text.empty()

            finally:
                st.session_state.training_in_progress = False

    # =======================================================================
    # Tab 2: 训练结果
    # =======================================================================
    with tab2:
        st.markdown("### 📊 训练结果")

        results = st.session_state.get("train_results")
        if results is None:
            st.info("请先在 **开始训练** 选项卡中训练模型")
        else:
            _render_results(results, trainer)

    # =======================================================================
    # Tab 3: 已保存模型
    # =======================================================================
    with tab3:
        st.markdown("### 📋 已保存模型")
        _render_model_list(trainer)


# ---------------------------------------------------------------------------
# 结果渲染
# ---------------------------------------------------------------------------

def _render_results(results: dict, trainer: ModelTrainer):
    """渲染训练结果面板。"""
    ic = results.get("ic", 0)
    icir = results.get("icir", 0)
    rank_ic = results.get("rank_ic", 0)
    predictions = results.get("predictions")
    model_path = results.get("model_path", "")

    # ---- 指标卡片 ----
    st.markdown("#### 📈 核心指标")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("IC (Pearson)", f"{ic:.4f}")
    with c2:
        st.metric("ICIR", f"{icir:.4f}")
    with c3:
        st.metric("Rank IC (Spearman)", f"{rank_ic:.4f}")
    with c4:
        st.metric("模型路径", model_path if model_path else "N/A")

    # ---- IC 时序曲线 ----
    metrics = results if isinstance(results, dict) else {}
    ic_series = metrics.get("ic_series")
    rank_ic_series = metrics.get("rank_ic_series")

    if isinstance(ic_series, pd.Series) and len(ic_series) > 0:
        st.markdown("#### 📈 IC 时序曲线")
        fig_ic = go.Figure()
        fig_ic.add_trace(go.Scatter(
            x=ic_series.index.astype(str) if hasattr(ic_series.index, "astype") else list(range(len(ic_series))),
            y=ic_series.values,
            mode="lines+markers",
            name="IC",
            line=dict(color="#1f77b4"),
        ))
        if isinstance(rank_ic_series, pd.Series) and len(rank_ic_series) > 0:
            fig_ic.add_trace(go.Scatter(
                x=rank_ic_series.index.astype(str) if hasattr(rank_ic_series.index, "astype") else list(range(len(rank_ic_series))),
                y=rank_ic_series.values,
                mode="lines+markers",
                name="Rank IC",
                line=dict(color="#ff7f0e"),
            ))
        fig_ic.add_hline(y=0, line_dash="dot", line_color="gray")
        fig_ic.update_layout(
            title="IC and Rank IC Over Time",
            xaxis_title="Period",
            yaxis_title="IC",
            height=400,
        )
        st.plotly_chart(fig_ic, width='stretch', key="ic_timeseries_chart")

    # ---- 特征重要性 ----
    fi = trainer.get_feature_importance()
    if fi is not None and len(fi) > 0:
        st.markdown("#### 🔑 特征重要性 (Top 20)")
        fi_sorted = fi.sort_values(ascending=False).head(20)
        fig_fi = go.Figure()
        fig_fi.add_trace(go.Bar(
            y=fi_sorted.index.tolist()[::-1],
            x=fi_sorted.values.tolist()[::-1],
            orientation="h",
            marker_color="#2ca02c",
        ))
        fig_fi.update_layout(
            title="Feature Importance (Top 20)",
            xaxis_title="Importance",
            yaxis_title="Feature",
            height=500,
            margin=dict(l=200),
        )
        st.plotly_chart(fig_fi, width='stretch', key="feature_importance_chart")

    # ---- 预测分布 ----
    if predictions is not None and isinstance(predictions, pd.Series) and len(predictions) > 0:
        st.markdown("#### 📊 预测值分布")
        vals = predictions.dropna()
        if len(vals) > 0:
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(
                x=vals.values,
                nbinsx=80,
                marker_color="#1f77b4",
                name="Predictions",
            ))
            fig_dist.update_layout(
                title="Prediction Distribution (Test Set)",
                xaxis_title="Predicted Return",
                yaxis_title="Count",
                height=350,
            )
            st.plotly_chart(fig_dist, width='stretch', key="pred_dist_chart")

    # ---- 预测数据预览 ----
    if predictions is not None and isinstance(predictions, pd.Series) and len(predictions) > 0:
        st.markdown("#### 📋 预测数据预览")
        st.dataframe(predictions.head(20), width='stretch')


# ---------------------------------------------------------------------------
# 模型列表
# ---------------------------------------------------------------------------

def _render_model_list(trainer: ModelTrainer):
    """渲染已保存模型列表。"""
    models = trainer.list_saved_models()

    if not models:
        st.info("暂无已保存的模型")
        return

    st.markdown(f"共 **{len(models)}** 个已保存模型")

    # 构建表格
    rows = []
    for m in models:
        rows.append({
            "模型名称": m.get("name", "N/A"),
            "类型": m.get("model_type", "N/A"),
            "因子集": m.get("handler", "N/A"),
            "IC": f"{m.get('ic', 0):.4f}",
            "ICIR": f"{m.get('icir', 0):.4f}",
            "Rank IC": f"{m.get('rank_ic', 0):.4f}",
            "创建时间": m.get("created_at", "N/A"),
            "路径": m.get("path", ""),
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, width='stretch', column_config={
        "路径": st.column_config.TextColumn("路径", width=None),
    })

    # 操作按钮
    st.markdown("---")
    model_names = [m.get("name", "") for m in models]
    selected_name = st.selectbox("选择模型执行操作", options=model_names, key="saved_model_select")

    if selected_name:
        selected_model = next((m for m in models if m.get("name") == selected_name), None)
        if selected_model:
            model_path = selected_model.get("path", "")
            st.code(f"模型路径: {model_path}", language=None)
            if st.button("🗑️ 删除此模型", key="delete_selected_model"):
                import shutil
                try:
                    shutil.rmtree(model_path)
                    st.success(f"已删除模型: {selected_name}")
                    st.rerun()
                except Exception as e:
                    st.error(f"删除失败: {e}")
