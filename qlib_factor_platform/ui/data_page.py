# -*- coding: utf-8 -*-
"""
数据管理页面 — Qlib 数据初始化与状态

功能:
  1. 年份范围选择（2019-2026）
  2. 一键拉取全 A 股日线 + 转为 Qlib 二进制格式
  3. 数据状态面板（交易日数 / 股票数 / 字段覆盖）
  4. 每日增量更新
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import time

from qlib_factor_platform.data import DataManager, QlibDataConverter
from qlib_factor_platform.config import get_settings


def show_data_page():
    st.markdown('<h1 class="main-header">📈 数据管理</h1>', unsafe_allow_html=True)

    settings = get_settings()

    if "data_manager" not in st.session_state:
        st.session_state.data_manager = DataManager(settings)
    dm = st.session_state.data_manager

    # ── 侧边栏：年份范围 + 操作 ──────────────────────────
    with st.sidebar:
        st.markdown("### 📅 数据范围")

        col1, col2 = st.columns(2)
        with col1:
            start_year = st.selectbox(
                "起始年份", list(range(2010, 2027)),
                index=9,  # 2019
                key="data_start_year",
            )
        with col2:
            end_year = st.selectbox(
                "结束年份", list(range(2010, 2027)),
                index=16,  # 2026
                key="data_end_year",
            )

        if start_year > end_year:
            st.error("起始年份不能大于结束年份")

        st.markdown("---")
        st.markdown("### ⚡ 操作")

        if st.button("🚀 初始化 / 重建 Qlib 数据", type="primary", use_container_width=True):
            _run_initialization(dm, start_year, end_year)

        if st.button("🔄 更新今日数据", use_container_width=True):
            _run_incremental_update(dm)

    # ── 主区域 ──────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📊 数据状态", "📋 初始化向导", "🔍 数据预览"])

    with tab1:
        _show_status_panel(dm)

    with tab2:
        _show_init_guide(dm, start_year, end_year)

    with tab3:
        _show_preview(dm)


# ══════════════════════════════════════════════════════════════
# 状态面板
# ══════════════════════════════════════════════════════════════

def _show_status_panel(dm: DataManager):
    st.markdown("### 📊 Qlib 数据状态")

    status = dm.get_qlib_data_status()

    # 总体状态
    if status["initialized"]:
        st.success("✅ Qlib 数据已就绪 — 模型训练、回测、信号生成均可使用")
    else:
        st.warning("⚠️ Qlib 数据尚未初始化 — 请前往「初始化向导」拉取数据")

    # 指标卡片
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📅 交易日", f"{status['calendar_days']:,}" if status["calendar_days"] else "—")
    with col2:
        st.metric("📈 覆盖股票", f"{status['feature_stock_count']:,}" if status["feature_stock_count"] else "—")
    with col3:
        date_range = status.get("date_range", "—")
        st.metric("📆 日期范围", date_range[:16] + "…" if len(date_range) > 18 else date_range, help=date_range)
    with col4:
        from pathlib import Path
        provider = Path(status.get("provider_uri", "—")).expanduser()
        st.metric("💾 数据目录", provider.name, help=f"完整路径: {provider}")

    # 字段覆盖详情
    if status.get("field_coverage"):
        st.markdown("#### 字段覆盖")
        coverage = status["field_coverage"]
        cols = st.columns(len(coverage))
        for i, (field, ok) in enumerate(coverage.items()):
            with cols[i]:
                if ok:
                    st.success(f"**{field}** ✅")
                else:
                    st.error(f"**{field}** ❌")

    # 缺失提示
    if status.get("missing_fields"):
        missing = status["missing_fields"]
        st.warning(f"缺少字段: {', '.join(missing)} — 请重新初始化数据")


# ══════════════════════════════════════════════════════════════
# 初始化向导
# ══════════════════════════════════════════════════════════════

def _show_init_guide(dm: DataManager, start_year: int, end_year: int):
    st.markdown("### 📋 初始化向导")

    st.markdown(f"""
    **数据源**: 腾讯财经 API（Mootdx / 通达信）
    **时间范围**: {start_year} 年 ~ {end_year} 年
    **数据内容**: 全 A 股日线（开/高/低/收/量/额/均价）+ Qlib 二进制转换
    """)

    # 预估信息
    try:
        stock_list = dm.get_stock_list("全A股")
        stock_count = len(stock_list)
    except Exception:
        stock_count = "?"

    st.info(f"""
    **预计下载**: 约 {stock_count} 只股票 × {end_year - start_year + 1} 年日线数据
    **预计耗时**: 10-30 分钟（取决于网络）
    **输出目录**: `{dm.settings.qlib_provider_uri}`
    **输出格式**: Qlib 二进制 `.bin` 文件（calendars / instruments / features）
    """)

    status = dm.get_qlib_data_status()

    if status["initialized"]:
        st.success(f"✅ 已有数据：{status['feature_stock_count']:,} 只股票，{status['calendar_days']} 个交易日（{status['date_range']}）")
        st.caption(f"数据目录：`{status['data_dir']}`")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 重建（变更年份后点此）", use_container_width=True):
                _run_initialization(dm, start_year, end_year)
        with col2:
            if st.button("🗑️ 清空数据", use_container_width=True):
                import shutil
                from pathlib import Path
                data_dir = Path(status["data_dir"])
                for sub in ["calendars", "features", "instruments"]:
                    d = data_dir / sub
                    if d.exists():
                        shutil.rmtree(d)
                st.rerun()
    else:
        st.warning("⚠️ 尚未初始化 Qlib 数据")
        if st.button("🚀 开始初始化", type="primary", use_container_width=True):
            _run_initialization(dm, start_year, end_year)


# ══════════════════════════════════════════════════════════════
# 数据预览
# ══════════════════════════════════════════════════════════════

def _show_preview(dm: DataManager):
    st.markdown("### 🔍 数据预览（Qlib 二进制数据）")

    status = dm.get_qlib_data_status()
    if not status["initialized"]:
        st.info("请先初始化 Qlib 数据")
        return

    # 字段中文名映射
    FIELD_CN = {
        "open": "开盘价", "close": "收盘价", "high": "最高价",
        "low": "最低价", "volume": "成交量", "vwap": "均价",
        "amount": "成交额",
    }

    # 获取数据范围
    cal_start, cal_end = "N/A", "N/A"
    if " ~ " in str(status.get("date_range", "")):
        parts = str(status["date_range"]).split(" ~ ")
        cal_start, cal_end = parts[0], parts[-1]

    st.caption(f"数据范围：{status['date_range']}，共 {status['calendar_days']} 个交易日，{status['feature_stock_count']} 只股票")

    # 单只查询
    test_symbol = st.text_input("输入股票代码", "000001.SZ", key="preview_symbol",
                                help="格式如 000001.SZ、600000.SH")

    if st.button("查询", key="preview_query"):
        with st.spinner("从 Qlib 读取中..."):
            df = _read_qlib_data(test_symbol, cal_start, cal_end)
            if df is not None and not df.empty:
                # 翻译列名
                df_display = df.rename(columns={k: f"{v}({k})" for k, v in FIELD_CN.items() if k in df.columns})
                st.success(f"{test_symbol}：{len(df)} 条记录")
                st.dataframe(df_display.tail(10), use_container_width=True)
                if "close" in df.columns:
                    st.line_chart(df["close"], height=300)
            else:
                st.error(f"Qlib 中未找到 {test_symbol} 的数据")

    # 抽样验证
    st.markdown("---")
    if st.button("🎲 抽样验证（10只）", key="preview_sample"):
        stock_list = dm.get_stock_list("全A股")
        if stock_list:
            import random
            samples = random.sample(stock_list, min(10, len(stock_list)))
            ok = 0
            fail = 0
            progress = st.progress(0)
            for i, sym in enumerate(samples):
                df = _read_qlib_data(sym, cal_start, cal_end)
                ok += 1 if (df is not None and not df.empty) else 0
                fail += 0 if (df is not None and not df.empty) else 1
                progress.progress((i + 1) / len(samples))
            st.write(f"✅ {ok} 只  ❌ {fail} 只")
            if fail > 0:
                st.warning(f"{fail} 只股票在 Qlib 中无数据")


def _read_qlib_data(symbol: str, start_date: str = None, end_date: str = None):
    """从 Qlib 二进制数据读取单只股票"""
    import qlib
    from qlib.data import D

    # 确保 Qlib 已初始化
    try:
        D.calendar()
    except Exception:
        qlib.init(
            provider_uri="~/.qlib/qlib_data/cn_data",
            region="cn",
            auto_mount=True,
        )

    # 转 Qlib 格式: 000001.SZ → SZ000001
    if symbol.endswith(".SH"):
        qlib_sym = "SH" + symbol[:-3]
    elif symbol.endswith(".SZ"):
        qlib_sym = "SZ" + symbol[:-3]
    else:
        qlib_sym = symbol

    fields = ["$open", "$close", "$high", "$low", "$volume", "$vwap"]

    df = D.features(
        instruments=[qlib_sym],
        fields=fields,
        start_time=start_date,
        end_time=end_date,
        freq="day",
    )
    if df is None or df.empty:
        return None
    df = df.droplevel("instrument")
    df.columns = [c.lstrip("$") for c in df.columns]
    return df


# ══════════════════════════════════════════════════════════════
# 核心操作
# ══════════════════════════════════════════════════════════════

def _run_initialization(dm: DataManager, start_year: int, end_year: int):
    """执行数据初始化"""
    start_time = time.time()

    try:
        with st.spinner(f"正在下载全 A 股数据 ({start_year}-{end_year})... 预计 10-30 分钟"):
            result = dm.initialize_qlib_data(
                start_year=start_year,
                end_year=end_year,
            )

        elapsed = time.time() - start_time

        st.success(f"""
        ### 🎉 Qlib 数据初始化成功！

        | 项目 | 结果 |
        |------|------|
        | 下载股票 | {result['downloaded_stocks']:,} 只 |
        | 交易日 | {result['calendar_days']:,} 天 |
        | 日期范围 | {result['date_range']} |
        | 写入字段 | {', '.join(result['fields'])} |
        | 耗时 | {elapsed:.0f} 秒 |
        """)

        st.balloons()
        st.rerun()

    except ImportError as e:
        st.error(f"缺少依赖: {e}")
    except RuntimeError as e:
        st.error(f"初始化失败: {e}")
        import traceback
        st.code(traceback.format_exc())
    except Exception as e:
        st.error(f"未知错误: {type(e).__name__}: {e}")
        import traceback
        st.code(traceback.format_exc())


def _run_incremental_update(dm: DataManager):
    """增量更新今日数据"""
    status = dm.get_qlib_data_status()
    if not status["initialized"]:
        st.warning("请先初始化 Qlib 数据")
        return

    today = datetime.now().strftime("%Y-%m-%d")

    with st.spinner(f"更新今日数据 ({today})..."):
        stock_list = dm.get_stock_list("全A股")
        new_data = dm.download_all_stocks(
            start_date=today,
            end_date=today,
            stock_list=stock_list,
            max_workers=4,
        )

        if new_data:
            # 追加股票数据
            provider_uri = str(dm.settings.qlib_provider_uri)
            converter = QlibDataConverter(provider_uri)
            n = converter.append(new_data)
            # 追加指数数据
            index_data = dm._download_benchmark_indices()
            if index_data:
                converter.append(index_data)
            dm._reinit_qlib()
            st.success(f"✅ 已更新 {n} 只股票 + {len(index_data)} 个指数的今日数据")
        else:
            st.warning("今日暂无新数据（可能尚未收盘或网络问题）")
