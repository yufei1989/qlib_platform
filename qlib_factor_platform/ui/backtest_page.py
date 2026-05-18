# -*- coding: utf-8 -*-
"""
策略回测页面 — Qlib 原生回测引擎

使用 Qlib 的 backtest() + TopkDropoutStrategy 进行策略回测与绩效分析。
Page entry: show_backtest_page()
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import logging
import traceback
from pathlib import Path
from typing import Dict, Optional, Any, List

from qlib_factor_platform.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Qlib / 内部依赖 — 延迟导入，避免初始化时的 Gym 警告
# ---------------------------------------------------------------------------

_QLIB_AVAILABLE = False
_qlib = None
_D = None
_TopkDropoutStrategy = None
_risk_analysis = None
_backtest_func = None
_SimulatorExecutor = None
_init_instance_by_config = None
_SignalWCache = None


def _lazy_import_qlib():
    """延迟导入 Qlib 相关模块，避免启动时的 Gym 弃用警告。"""
    global _QLIB_AVAILABLE, _qlib, _D
    global _TopkDropoutStrategy, _risk_analysis, _backtest_func
    global _SimulatorExecutor, _init_instance_by_config, _SignalWCache

    if _QLIB_AVAILABLE:
        return True

    try:
        import qlib as _qlib_mod
        from qlib.data import D as _D_mod
        from qlib.constant import REG_CN
        from qlib.backtest import backtest as _bt
        from qlib.backtest.executor import SimulatorExecutor as _SE
        from qlib.utils import init_instance_by_config as _iibc
        from qlib.contrib.strategy import TopkDropoutStrategy as _TDS
        from qlib.contrib.evaluate import risk_analysis as _ra
        from qlib.backtest.signal import SignalWCache as _SWC

        _qlib = _qlib_mod
        _D = _D_mod
        _backtest_func = _bt
        _SimulatorExecutor = _SE
        _init_instance_by_config = _iibc
        _TopkDropoutStrategy = _TDS
        _risk_analysis = _ra
        _SignalWCache = _SWC

        # 尝试初始化 Qlib（避免重复初始化）
        settings = get_settings()
        provider_uri = str(Path(settings.qlib_provider_uri).expanduser())
        features_dir = Path(provider_uri) / "features"

        if not features_dir.exists() or not any(features_dir.glob("**/*")):
            logger.warning("Qlib features 目录为空，需要先初始化数据")
            _QLIB_AVAILABLE = False
            return False

        # 如果 Qlib 已由其他模块（如 DataManager）初始化，直接复用
        try:
            _D_mod.calendar()
            _QLIB_AVAILABLE = True
            return True
        except Exception:
            pass

        _qlib_mod.init(
            provider_uri=provider_uri,
            region=REG_CN,
            expression_cache=None,
            logging_level="INFO",
            auto_mount=True,
        )
        _QLIB_AVAILABLE = True
        return True

    except ImportError as e:
        logger.warning("Qlib 未安装: %s", e)
        _QLIB_AVAILABLE = False
        return False
    except Exception as e:
        logger.warning("Qlib 初始化失败: %s", e)
        _QLIB_AVAILABLE = False
        return False


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

BENCHMARK_MAP = {
    "沪深300": "SH000300",
    "中证500": "SZ000905",
    "中证800": "SZ000906",
    "中证1000": "SZ000852",
    "创业板指": "SZ399006",
    "科创50": "SH000688",
}

FREQ_MAP = {
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
}

FREQ_LABELS = {
    "daily": "每日",
    "weekly": "每周",
    "monthly": "每月",
}

# 默认回测范围：最近 1 年
_DEFAULT_END = datetime.now().date()
_DEFAULT_START = _DEFAULT_END - timedelta(days=365)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def show_backtest_page():
    """显示 Qlib 原生策略回测页面。"""
    st.markdown('<h1 class="main-header">🎯 策略回测</h1>', unsafe_allow_html=True)

    # ---- 检查 Qlib 状态 ----
    if not _lazy_import_qlib():
        st.warning(
            "QLib 数据尚未初始化，请先在 **数据管理** 页面拉取数据，"
            "然后刷新本页面。"
        )
        return

    # ---- 初始化会话状态 ----
    if "bt_results" not in st.session_state:
        st.session_state.bt_results = None

    # ---- 左右两栏布局：左侧配置，右侧结果 ----
    col_config, col_results = st.columns([1, 2], gap="large")

    with col_config:
        _render_config_panel()

    with col_results:
        _render_results_panel()


# ===================================================================
# 配置面板
# ===================================================================

def _render_config_panel():
    """渲染回测配置面板。"""
    st.markdown("### ⚙️ 回测配置")

    # --- 预测区间 ---
    st.markdown("#### 📅 预测区间")
    st.caption("模型打分的时间范围")
    c1, c2 = st.columns(2)
    with c1:
        pred_start = st.date_input("预测开始", value=_DEFAULT_START, key="bt_pred_start")
    with c2:
        pred_end = st.date_input("预测结束", value=_DEFAULT_END, key="bt_pred_end")

    # --- 信号来源 ---
    st.markdown("#### 📡 信号来源")
    signal_source = st.radio(
        "选择信号来源",
        options=["已训练模型预测", "上传外部CSV"],
        index=0,
        key="bt_signal_source",
    )

    predictions_df: Optional[pd.DataFrame] = None

    if signal_source == "已训练模型预测":
        predictions_df = _render_model_signal_section(pred_start, pred_end)
    else:
        predictions_df = _render_csv_upload_section()

    # --- 回测区间 ---
    st.markdown("#### ⏮ 回测区间")
    st.caption("模拟交易的时间范围")
    c1, c2 = st.columns(2)
    with c1:
        bt_start = st.date_input("回测开始", value=_DEFAULT_START, key="bt_bt_start")
    with c2:
        bt_end = st.date_input("回测结束", value=_DEFAULT_END, key="bt_bt_end")

    # 提示：回测结束日不能为最后交易日（需后一日做调仓收尾）
    try:
        from qlib.data import D as _D
        cal = _D.calendar()
        if len(cal) > 0:
            safe_end = cal[-2]
            if bt_end > safe_end.date():
                st.warning(
                    f"回测结束日期不能晚于 **{safe_end.strftime('%Y-%m-%d')}**"
                    f"（数据最后交易日 {cal[-1].strftime('%Y-%m-%d')}，回测需预留一日做调仓收尾）"
                )
    except Exception:
        pass

    # --- 策略参数 ---
    st.markdown("#### 📊 策略参数")
    topk = st.slider("持仓数 (topk)", min_value=5, max_value=100, value=30, step=5, key="bt_topk")
    n_drop = st.slider("调仓替换数 (n_drop)", min_value=1, max_value=20, value=5, step=1, key="bt_n_drop")
    freq_label = st.selectbox("调仓频率", options=list(FREQ_LABELS.values()), index=0, key="bt_freq")
    freq_key = {v: k for k, v in FREQ_LABELS.items()}.get(freq_label, "daily")

    # --- 账户与基准 ---
    st.markdown("#### 💰 账户与基准")
    initial_capital = st.number_input(
        "初始资金",
        min_value=100_000,
        max_value=1_000_000_000,
        value=1_000_000,
        step=100_000,
        format="%d",
        key="bt_capital",
    )
    benchmark_label = st.selectbox(
        "基准指数",
        options=list(BENCHMARK_MAP.keys()),
        index=0,
        key="bt_benchmark",
    )
    benchmark_code = BENCHMARK_MAP[benchmark_label]

    # --- 交易成本 ---
    st.markdown("#### 💸 交易成本")
    c1, c2 = st.columns(2)
    with c1:
        open_cost_pct = st.number_input(
            "开仓成本 (%)", min_value=0.0, max_value=1.0, value=0.05, step=0.01, key="bt_open_cost"
        )
    with c2:
        close_cost_pct = st.number_input(
            "平仓成本 (%)", min_value=0.0, max_value=1.0, value=0.15, step=0.01, key="bt_close_cost"
        )
    c3, c4 = st.columns(2)
    with c3:
        min_cost = st.number_input(
            "最小成本 (元)", min_value=0.0, max_value=100.0, value=5.0, step=1.0, key="bt_min_cost"
        )
    with c4:
        slippage_pct = st.number_input(
            "滑点 (%)", min_value=0.0, max_value=1.0, value=0.1, step=0.01, key="bt_slippage"
        )

    # --- 开始回测按钮 ---
    st.markdown("---")
    can_start = predictions_df is not None and len(predictions_df) > 0

    if not can_start:
        st.info("请先选择信号来源以开始回测。")

    if st.button("🚀 开始回测", type="primary", disabled=not can_start, use_container_width=True):
        if predictions_df is None or predictions_df.empty:
            st.error("没有可用的预测数据。")
            return

        _validate_and_run(
            predictions_df=predictions_df,
            topk=topk,
            n_drop=n_drop,
            freq_key=freq_key,
            start_date=bt_start,
            end_date=bt_end,
            initial_capital=initial_capital,
            benchmark_code=benchmark_code,
            open_cost_pct=open_cost_pct,
            close_cost_pct=close_cost_pct,
            min_cost=min_cost,
            slippage_pct=slippage_pct,
        )


# ===================================================================
# 信号来源：已训练模型
# ===================================================================

def _render_model_signal_section(start_date, end_date) -> Optional[pd.DataFrame]:
    """渲染「已训练模型预测」选择区，返回预测 DataFrame 或 None。"""
    start_str = start_date.strftime("%Y-%m-%d") if not isinstance(start_date, str) else start_date
    end_str = end_date.strftime("%Y-%m-%d") if not isinstance(end_date, str) else end_date

    # ── 收集可用模型来源 ──
    train_results = st.session_state.get("train_results")
    has_session = (
        train_results and isinstance(train_results, dict)
        and train_results.get("predictions") is not None
        and len(train_results["predictions"]) > 0
    )

    model_dir = Path(get_settings().cache_dir).expanduser() / "models"
    saved = sorted(model_dir.iterdir(), key=lambda p: p.name, reverse=True) if model_dir.exists() else []
    model_names = [p.name for p in saved if p.is_dir()]
    has_disk = len(model_names) > 0

    if not has_session and not has_disk:
        st.info("暂无已保存的模型。请先在 **模型训练** 页面训练模型。")
        return None

    # ── 让用户选择来源 ──
    source = None
    if has_session and has_disk:
        source = st.radio(
            "模型来源",
            options=["使用刚训练的模型", "从已保存模型加载"],
            index=0,
            key="bt_model_source",
        )
    elif has_session:
        source = "使用刚训练的模型"
    else:
        source = "从已保存模型加载"

    # ── 分支 1: 使用 session 中的模型 ──
    if source == "使用刚训练的模型":
        info = train_results.get("model_type", "未知")
        ic = train_results.get("ic", 0)
        st.success(f"已加载训练结果: {info} 模型 | IC={ic:.4f}")
        st.caption(f"预测样本数: {len(train_results['predictions'])}")
        return _normalize_predictions(train_results["predictions"])

    # ── 分支 2: 从磁盘加载 ──
    from qlib_factor_platform.data import DataManager as _DM
    selected = st.selectbox("选择已保存模型", model_names, key="bt_saved_model")
    pool_names = list(_DM().stock_pools.keys())
    pool_label = st.selectbox("股票池", pool_names, key="bt_pred_pool")

    # 解析模型元信息
    parts = selected.split("_")  # lightgbm_Alpha158_20260513_081148
    handler_name = parts[1] if len(parts) > 1 else "Alpha158"
    model_path = model_dir / selected
    pred_file = model_path / f"{pool_label}_{start_str}_{end_str}.parquet"

    # ── 已有预测结果 → 直接加载 ──
    if pred_file.exists():
        st.success(f"📦 加载已有预测结果: {pred_file.name}")
        if st.button("🔄 重新计算", key="bt_recompute"):
            pred_file.unlink()
            st.rerun()
        return _normalize_predictions(pd.read_parquet(pred_file))

    if not st.button("📥 加载模型并生成预测", key="bt_load_model"):
        return None

    with st.spinner(f"加载模型 {selected} 并生成预测..."):
        try:
            import pickle
            from qlib.contrib.data.handler import Alpha158, Alpha360
            from qlib.data.dataset import DatasetH

            m = pickle.load(open(model_path / "model.pkl", "rb"))

            dm = st.session_state.get("data_manager")
            if dm is None:
                dm = _DM(get_settings())
                st.session_state.data_manager = dm
            stocks = dm.get_stock_list(pool_label)
            qlib_stocks = []
            for s in stocks:
                if s.endswith(".SH"): qlib_stocks.append("SH" + s[:-3])
                elif s.endswith(".SZ"): qlib_stocks.append("SZ" + s[:-3])
                else: qlib_stocks.append(s)

            HandlerCls = Alpha360 if handler_name == "Alpha360" else Alpha158
            handler = HandlerCls(instruments=qlib_stocks, start_time="2023-01-01",
                                 end_time=end_str, freq="day",
                                 fit_start_time="2023-01-01", fit_end_time=end_str)
            ds = DatasetH(handler=handler, segments={"test": (start_str, end_str)})
            pred = m.predict(ds, segment="test")

            # 保存到模型目录
            pred_df = _normalize_predictions(pred)
            pred_df.to_parquet(pred_file, index=True)

            st.success(f"模型 {selected} 加载成功，预测 {len(pred)} 条 → 已保存 {pred_file.name}")
            return pred_df
        except Exception as e:
            st.error(f"加载失败: {e}")
            return None


def _normalize_predictions(predictions) -> pd.DataFrame:
    """将不同格式的预测数据统一为 (datetime, instrument) MultiIndex DataFrame。"""
    if isinstance(predictions, pd.Series):
        df = predictions.to_frame("score")
    elif isinstance(predictions, pd.DataFrame):
        df = predictions.copy()
        if df.shape[1] >= 1:
            df.columns = [df.columns[0]] + list(df.columns[1:])
        # 重命名第一列为 score
        cols = list(df.columns)
        cols[0] = "score"
        df.columns = cols
    else:
        raise ValueError(f"不支持的预测数据类型: {type(predictions)}")

    # 确保有 (datetime, instrument) 双级索引
    if not isinstance(df.index, pd.MultiIndex):
        if isinstance(df.index, pd.DatetimeIndex):
            # 单级 DatetimeIndex → 无 instrument
            raise ValueError("预测数据缺少 instrument 维度的索引，请检查数据格式。")
    return df


# ===================================================================
# 信号来源：上传 CSV
# ===================================================================

def _render_csv_upload_section() -> Optional[pd.DataFrame]:
    """渲染 CSV 上传区域，返回标准化后的预测 DataFrame 或 None。"""
    st.markdown("上传包含预测信号的 CSV 文件。")
    st.caption("必须包含列: `datetime`, `instrument`, `score`")

    uploaded_file = st.file_uploader(
        "选择 CSV 文件",
        type=["csv"],
        key="bt_csv_upload",
    )

    if uploaded_file is None:
        return None

    try:
        raw = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"CSV 解析失败: {e}")
        return None

    # 验证必要列
    required = {"datetime", "instrument", "score"}
    missing = required - set(raw.columns)
    if missing:
        st.error(f"CSV 缺少必要列: {', '.join(sorted(missing))}")
        return None

    # 构建 MultiIndex DataFrame
    raw["datetime"] = pd.to_datetime(raw["datetime"])
    df = raw.set_index(["datetime", "instrument"])[["score"]]
    st.success(f"成功加载 {len(df)} 条预测记录，{df.index.get_level_values('instrument').nunique()} 只股票。")
    return df


# ===================================================================
# 校验 & 执行
# ===================================================================

def _validate_and_run(
    predictions_df: pd.DataFrame,
    topk: int,
    n_drop: int,
    freq_key: str,
    start_date,
    end_date,
    initial_capital: float,
    benchmark_code: str,
    open_cost_pct: float,
    close_cost_pct: float,
    min_cost: float,
    slippage_pct: float,
):
    """校验参数后执行 Qlib 原生回测。"""
    start_str = start_date.strftime("%Y-%m-%d") if not isinstance(start_date, str) else start_date
    end_str = end_date.strftime("%Y-%m-%d") if not isinstance(end_date, str) else end_date
    start_dt = pd.Timestamp(start_str)
    end_dt = pd.Timestamp(end_str)

    # 基本校验
    if start_dt >= end_dt:
        st.error("开始日期必须早于结束日期。")
        return
    if topk <= n_drop:
        st.error("topk 必须大于 n_drop。")
        return
    if initial_capital <= 0:
        st.error("初始资金必须大于 0。")
        return

    # 检查预测数据时间范围
    pred_dates = predictions_df.index.get_level_values("datetime")
    pred_min = pd.Timestamp(pred_dates.min())
    pred_max = pd.Timestamp(pred_dates.max())

    if end_dt < pred_min or start_dt > pred_max:
        st.error(
            f"预测数据范围 ({pred_min.date()} ~ {pred_max.date()}) "
            f"与回测周期 ({start_str} ~ {end_str}) 无交集。"
        )
        return

    # 裁切预测数据到回测期
    mask = (pred_dates >= start_dt) & (pred_dates <= end_dt)
    bt_pred = predictions_df.loc[mask].copy()
    if bt_pred.empty:
        st.error("回测周期内没有预测数据。")
        return

    st.info(
        f"回测 {start_str} ~ {end_str} | "
        f"topk={topk}, n_drop={n_drop} | "
        f"预测记录 {len(bt_pred)} 条"
    )

    # 执行回测
    with st.spinner("正在执行 Qlib 原生回测，请稍候..."):
        try:
            result = _run_qlib_backtest(
                predictions_df=bt_pred,
                start_date=start_str,
                end_date=end_str,
                topk=topk,
                n_drop=n_drop,
                freq_key=freq_key,
                initial_capital=initial_capital,
                benchmark_code=benchmark_code,
                open_cost=open_cost_pct / 100.0,
                close_cost=close_cost_pct / 100.0,
                min_cost=min_cost,
                slippage=slippage_pct / 100.0,
            )
            st.session_state.bt_results = result
            st.success("回测完成！")

        except Exception as e:
            st.error(f"回测执行失败: {e}")
            st.code(traceback.format_exc())
            st.session_state.bt_results = None


# ===================================================================
# Qlib 原生回测核心
# ===================================================================

def _run_qlib_backtest(
    predictions_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    topk: int = 30,
    n_drop: int = 5,
    freq_key: str = "daily",
    initial_capital: float = 1_000_000,
    benchmark_code: str = "SH000300",
    open_cost: float = 0.0005,
    close_cost: float = 0.0015,
    min_cost: float = 5.0,
    slippage: float = 0.001,
) -> Dict[str, Any]:
    """
    使用 Qlib 原生 backtest() 执行回测。

    Parameters
    ----------
    predictions_df : pd.DataFrame
        MultiIndex (datetime, instrument)，至少一列 score。
    start_date, end_date : str
        回测起止日期 'YYYY-MM-DD'。
    topk : int
        持仓股票数。
    n_drop : int
        每次调仓替换股票数。
    freq_key : str
        调仓频率键: "daily" / "weekly" / "monthly"。
    initial_capital : float
        初始资金。
    benchmark_code : str
        Qlib 基准代码，如 'SH000300'。
    open_cost, close_cost, min_cost, slippage : float
        交易成本参数（小数，非百分比）。

    Returns
    -------
    dict
        equity_curve, metrics, monthly_returns, turnover, ...
    """
    # 确保预测数据是 DataFrame（不是 Series）
    if isinstance(predictions_df, pd.Series):
        pred_for_signal = predictions_df.to_frame("score")
    else:
        pred_for_signal = predictions_df.copy()
        # 确保第一列名为 score
        if pred_for_signal.columns[0] != "score":
            pred_for_signal = pred_for_signal.rename(columns={pred_for_signal.columns[0]: "score"})

    # 确保 Qlib 已初始化
    if not _QLIB_AVAILABLE or _backtest_func is None:
        if not _lazy_import_qlib():
            raise RuntimeError("QLib 未初始化，无法执行回测。请先初始化 Qlib 数据。")

    time_per_step = FREQ_MAP.get(freq_key, "day")

    # ---- 策略配置 ----
    strategy_config = {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy",
        "kwargs": {
            "signal": pred_for_signal,
            "topk": topk,
            "n_drop": n_drop,
            "risk_degree": 1.0,
        },
    }

    # ---- 执行器配置 ----
    executor_config = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {
            "time_per_step": time_per_step,
            "generate_portfolio_metrics": True,
        },
    }

    # ---- 交易所费用 ----
    # 注意: limit_threshold 不传则使用 Qlib 默认值 (0.1, 对应 A 股涨跌停限制)。
    exchange_kwargs = {
        "open_cost": open_cost,
        "close_cost": close_cost,
        "min_cost": min_cost,
        "impact_cost": slippage,
        "deal_price": "close",
    }

    # ---- 运行回测 ----
    portfolio_dict, indicator_dict = _backtest_func(
        start_time=start_date,
        end_time=end_date,
        strategy=strategy_config,
        executor=executor_config,
        benchmark=benchmark_code,
        account=initial_capital,
        exchange_kwargs=exchange_kwargs,
    )

    # ---- 解析回测结果 ----
    return _parse_backtest_results(portfolio_dict, indicator_dict, initial_capital)


def _parse_backtest_results(
    portfolio_dict: dict,
    indicator_dict: dict,
    initial_capital: float,
) -> Dict[str, Any]:
    """从 Qlib 回测返回的 portfolio_dict / indicator_dict 中提取所需指标。

    portfolio_dict: Dict[str, Tuple[pd.DataFrame, dict]]
        key 通常为频率字符串如 "day"，value 为 (report_df, extra)。
    indicator_dict: Dict[str, Tuple[pd.DataFrame, Indicator]]
    """
    # ---- 提取投资组合报告 ----
    report_df: Optional[pd.DataFrame] = None
    if portfolio_dict:
        # 取第一个可用报告
        for key, (df, extra) in portfolio_dict.items():
            if isinstance(df, pd.DataFrame) and not df.empty:
                report_df = df
                break

    if report_df is None or report_df.empty:
        raise RuntimeError("回测未产生任何投资组合报告。请检查 Qlib 数据是否就绪。")

    # ---- 构建净值曲线 ----
    # report_df 含列: account, return, total_turnover, turnover, total_cost, cost, value, cash, bench
    equity_curve: List[Tuple[str, float]] = []
    for idx, row in report_df.iterrows():
        date_str = str(idx).split(" ")[0] if hasattr(idx, "strftime") else str(idx)
        equity_curve.append((date_str, float(row["account"])))

    # ---- 基准净值曲线 ----
    bench_curve: List[Tuple[str, float]] = []
    if "bench" in report_df.columns:
        bench_value = initial_capital
        for idx, row in report_df.iterrows():
            date_str = str(idx).split(" ")[0] if hasattr(idx, "strftime") else str(idx)
            bench_ret = float(row.get("bench", 0.0))
            bench_value *= (1.0 + bench_ret)
            bench_curve.append((date_str, bench_value))

    # ---- 日收益率序列 ----
    daily_returns = report_df["return"].dropna().astype(float) if "return" in report_df.columns else pd.Series(dtype=float)

    # ---- 风险分析 ----
    metrics = _compute_risk_metrics(daily_returns, report_df, initial_capital)

    # ---- 月度收益热力图 ----
    monthly_returns_df = _compute_monthly_returns(daily_returns)

    # ---- 交易统计 ----
    trade_stats = _compute_trade_stats(report_df)

    return {
        "equity_curve": equity_curve,
        "bench_curve": bench_curve,
        "daily_returns": daily_returns,
        "annual_return": metrics["annual_return"],
        "sharpe_ratio": metrics["sharpe_ratio"],
        "max_drawdown": metrics["max_drawdown"],
        "information_ratio": metrics["information_ratio"],
        "total_return": metrics["total_return"],
        "volatility": metrics["volatility"],
        "win_rate": metrics["win_rate"],
        "monthly_returns": monthly_returns_df,
        "turnover": trade_stats["turnover"],
        "avg_holding_period": trade_stats["avg_holding_period"],
        "turnover_series": trade_stats["turnover_series"],
        "report_df": report_df,
    }


def _compute_risk_metrics(
    daily_returns: pd.Series,
    report_df: pd.DataFrame,
    initial_capital: float,
) -> Dict[str, float]:
    """计算风险与绩效指标（全部手动计算，避免依赖 Qlib 非标准命名）。"""
    n_days = len(daily_returns)

    # ---- 总收益 & 年化收益 ----
    if "account" in report_df.columns and len(report_df) > 0:
        final_value = float(report_df["account"].iloc[-1])
        total_return = (final_value / initial_capital) - 1.0
    else:
        total_return = 0.0

    if n_days > 0 and total_return > -1.0:
        annual_return = (1.0 + total_return) ** (252.0 / max(n_days, 1)) - 1.0
    else:
        annual_return = 0.0

    # ---- 年化波动率 ----
    if n_days > 1:
        daily_std = float(daily_returns.std(ddof=0))
        volatility = daily_std * np.sqrt(252)
    else:
        volatility = 0.0

    # ---- 夏普比率 (年化) ----
    # risk_free 假设为 0
    if volatility > 0:
        sharpe_ratio = annual_return / volatility
    else:
        sharpe_ratio = 0.0

    # ---- 最大回撤（从账户净值序列计算） ----
    if "account" in report_df.columns and len(report_df) > 1:
        account_vals = report_df["account"].values
        peak = np.maximum.accumulate(account_vals)
        drawdowns = (account_vals - peak) / peak
        max_drawdown_val = float(np.min(drawdowns))
    else:
        max_drawdown_val = 0.0

    # ---- 日胜率 ----
    if n_days > 0:
        win_rate = float((daily_returns > 0).mean())
    else:
        win_rate = 0.0

    # ---- 信息比率（相对于基准） ----
    information_ratio = 0.0
    if "bench" in report_df.columns and n_days > 1:
        bench_rets = report_df["bench"].fillna(0).astype(float)
        excess = daily_returns - bench_rets
        if len(excess) > 1:
            excess_mean = float(excess.mean())
            excess_std = float(excess.std(ddof=0))
            if excess_std > 0:
                information_ratio = excess_mean / excess_std * np.sqrt(252)

    return {
        "total_return": round(total_return, 6),
        "annual_return": round(annual_return, 6),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "max_drawdown": round(max_drawdown_val, 6),
        "information_ratio": round(information_ratio, 4),
        "volatility": round(volatility, 6),
        "win_rate": round(win_rate, 4),
    }


def _compute_monthly_returns(daily_returns: pd.Series) -> pd.DataFrame:
    """从日收益序列构建月度收益透视表。"""
    if daily_returns.empty:
        return pd.DataFrame()

    daily_returns = daily_returns.copy()
    daily_returns.index = pd.to_datetime(daily_returns.index)

    # 按月累计
    monthly = daily_returns.resample("ME").apply(lambda x: np.prod(1.0 + x) - 1.0)

    # 透视：行=年，列=月
    pivot = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "return": monthly.values})
    pivot_table = pivot.pivot(index="year", columns="month", values="return")

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot_table.columns = [month_names[int(c) - 1] for c in pivot_table.columns]

    return pivot_table


def _compute_trade_stats(report_df: pd.DataFrame) -> Dict[str, Any]:
    """从回测报告中提取交易统计信息。"""
    turnover_series = report_df.get("turnover", pd.Series(dtype=float)).dropna().astype(float)

    avg_turnover = float(turnover_series.mean()) if len(turnover_series) > 0 else 0.0

    # 平均持仓周期（简化：1 / turnover_rate 如果按日调仓）
    if avg_turnover > 0 and avg_turnover < 1.0:
        avg_holding = round(1.0 / avg_turnover, 1)
    else:
        avg_holding = 0.0

    return {
        "turnover": avg_turnover,
        "avg_holding_period": avg_holding,
        "turnover_series": turnover_series,
    }


# ===================================================================
# 结果面板
# ===================================================================

def _render_results_panel():
    """渲染回测结果区域。"""
    results = st.session_state.get("bt_results")
    if results is None:
        st.markdown("### 📊 回测结果")
        st.info("配置左侧参数后点击「开始回测」，结果将显示在此处。")
        return

    st.markdown("### 📊 绩效指标")

    # ---- 1. 绩效仪表盘（4 指标卡片） ----
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("年化收益率", f"{results['annual_return']:.2%}")
    with c2:
        st.metric("夏普比率", f"{results['sharpe_ratio']:.4f}")
    with c3:
        st.metric("最大回撤", f"{results['max_drawdown']:.2%}")
    with c4:
        st.metric("信息比率", f"{results['information_ratio']:.4f}")

    # 辅助指标行
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("总收益率", f"{results['total_return']:.2%}")
    with c2:
        st.metric("年化波动率", f"{results['volatility']:.2%}")
    with c3:
        st.metric("胜率", f"{results['win_rate']:.2%}")
    with c4:
        turnover_display = f"{results['turnover']:.4f}" if results['turnover'] else "-"
        st.metric("平均换手率", turnover_display)

    st.markdown("---")

    # ---- 2. 净值曲线 ----
    st.markdown("### 📈 净值曲线")
    fig_equity = _create_equity_chart(results)
    st.plotly_chart(fig_equity, use_container_width=True, key="bt_equity_chart")

    # ---- 3. 回撤曲线 ----
    st.markdown("### 📉 回撤曲线")
    fig_dd = _create_drawdown_chart(results)
    st.plotly_chart(fig_dd, use_container_width=True, key="bt_drawdown_chart")

    # ---- 4. 月度收益热力图 ----
    st.markdown("### 🗓️ 月度收益热力图")
    monthly = results.get("monthly_returns")
    if monthly is not None and not monthly.empty:
        fig_heat = _create_monthly_heatmap(monthly)
        st.plotly_chart(fig_heat, use_container_width=True, key="bt_heatmap_chart")
    else:
        st.caption("月度收益数据不足，无法生成热力图。")

    # ---- 5. 交易统计 ----
    st.markdown("### 📋 交易概况")
    _render_trade_breakdown(results)


# ===================================================================
# 图表构建
# ===================================================================

def _create_equity_chart(results: Dict[str, Any]) -> go.Figure:
    """策略 vs 基准净值曲线。"""
    fig = go.Figure()

    equity = results.get("equity_curve", [])
    bench = results.get("bench_curve", [])

    if equity:
        dates_e, vals_e = zip(*equity)
        fig.add_trace(go.Scatter(
            x=dates_e, y=vals_e,
            mode="lines",
            name="策略净值",
            line=dict(color="#1f77b4", width=2),
        ))

    if bench:
        dates_b, vals_b = zip(*bench)
        fig.add_trace(go.Scatter(
            x=dates_b, y=vals_b,
            mode="lines",
            name="基准净值",
            line=dict(color="#d62728", width=2, dash="dash"),
        ))

    fig.update_layout(
        title="策略净值 vs 基准",
        xaxis_title="日期",
        yaxis_title="净值",
        height=450,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def _create_drawdown_chart(results: Dict[str, Any]) -> go.Figure:
    """回撤曲线（填充面积图）。"""
    equity = results.get("equity_curve", [])
    if not equity:
        return go.Figure()

    dates, vals = zip(*equity)
    arr = np.array(vals)
    peak = np.maximum.accumulate(arr)
    drawdown = (arr - peak) / peak

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=drawdown,
        mode="lines",
        name="回撤",
        fill="tozeroy",
        fillcolor="rgba(214, 39, 40, 0.2)",
        line=dict(color="#d62728", width=1),
    ))

    fig.update_layout(
        title="策略回撤曲线",
        xaxis_title="日期",
        yaxis_title="回撤",
        yaxis_tickformat=".1%",
        height=400,
        hovermode="x unified",
    )
    return fig


def _create_monthly_heatmap(monthly_returns: pd.DataFrame) -> go.Figure:
    """月度收益热力图。"""
    # 使用 Plotly heatmap
    fig = go.Figure(data=go.Heatmap(
        z=monthly_returns.values,
        x=list(monthly_returns.columns),
        y=[str(int(y)) for y in monthly_returns.index],
        colorscale="RdBu",
        zmid=0,
        text=[[f"{v:.1%}" if pd.notna(v) else "" for v in row] for row in monthly_returns.values],
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False,
        colorbar=dict(title="收益率"),
    ))

    fig.update_layout(
        title="月度收益热力图",
        xaxis_title="月份",
        yaxis_title="年份",
        height=400,
    )
    return fig


def _render_trade_breakdown(results: Dict[str, Any]):
    """交易概况表格。"""
    c1, c2, c3 = st.columns(3)

    with c1:
        avg_to = results.get("turnover", 0)
        st.metric("平均换手率", f"{avg_to:.4f}" if avg_to else "N/A")

    with c2:
        hold = results.get("avg_holding_period", 0)
        display_hold = f"{hold:.1f} 天" if hold > 0 else "N/A"
        st.metric("平均持仓周期", display_hold)

    with c3:
        wr = results.get("win_rate", 0)
        st.metric("日胜率", f"{wr:.1%}")

    # 换手率时间序列图
    turnover_series = results.get("turnover_series")
    if turnover_series is not None and len(turnover_series) > 0:
        fig_to = go.Figure()
        fig_to.add_trace(go.Scatter(
            x=turnover_series.index.astype(str),
            y=turnover_series.values,
            mode="lines",
            name="换手率",
            line=dict(color="#9467bd", width=1.5),
        ))
        fig_to.update_layout(
            title="换手率时序",
            xaxis_title="日期",
            yaxis_title="换手率",
            height=300,
            hovermode="x unified",
        )
        st.plotly_chart(fig_to, use_container_width=True, key="bt_turnover_chart")
