# -*- coding: utf-8 -*-
"""
每日信号引擎

基于已训练的Qlib模型，对最新交易日生成TopK选股信号，
并追踪历史信号的实际表现。
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Any, Union
from datetime import datetime, timedelta
import logging
import os
import pickle
from pathlib import Path

try:
    import qlib
    from qlib.data import D
    from qlib.workflow import R
except ImportError:
    qlib = None
    D = None
    R = None

from qlib_factor_platform.data import DataManager
from qlib_factor_platform.config import get_settings
from qlib_factor_platform.utils.symbols import to_qlib_symbol
from qlib_factor_platform.config.pools import POOL_BY_KEY

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 股票池映射 (统一数据源: config/pools.py)
# ---------------------------------------------------------------------------
POOL_MAPPING: Dict[str, str] = {p.key: p.label for p in POOL_BY_KEY.values()}
POOL_INDEX_MAP: Dict[str, str] = {
    p.key: p.index_code for p in POOL_BY_KEY.values() if p.index_code
}

# ---------------------------------------------------------------------------
# SignalEngine
# ---------------------------------------------------------------------------


class SignalEngine:
    """每日选股信号生成器。

    使用已训练的Qlib模型，对最新交易日所有股票进行打分，
    生成TopK买入列表，并追踪历史信号的实际表现。
    """

    def __init__(self, settings=None):
        """初始化信号引擎。

        Args:
            settings: 可选的 Settings 配置对象。若为 None，则使用全局配置。
        """
        self.settings = settings or get_settings()
        self.data_manager: DataManager = DataManager(self.settings)
        self._qlib_ready: bool = self.data_manager.is_qlib_available()
        self._cached_calendar = None  # 懒加载缓存

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------

    def list_available_models(self) -> List[Dict[str, Any]]:
        """列出所有可用的已训练模型（扫描 cache/models/ 目录）。

        Returns:
            List[Dict]: 每个元素包含 ``name``, ``path``, ``model_type``,
                        ``handler``, ``ic``, ``icir``, ``rank_ic``,
                        ``created_at`` 等字段。
        """
        models: List[Dict[str, Any]] = []

        model_root = Path(get_settings().cache_dir).expanduser() / "models"
        if not model_root.exists():
            return models

        import json

        for model_dir in sorted(model_root.iterdir(), reverse=True):
            if not model_dir.is_dir():
                continue
            info_file = model_dir / "info.json"
            pkl_file = model_dir / "model.pkl"
            if not info_file.exists() or not pkl_file.exists():
                continue
            try:
                with open(info_file, "r") as f:
                    info = json.load(f)
                info["path"] = str(model_dir)
                models.append(info)
            except Exception as exc:
                logger.warning("读取模型信息失败 %s: %s", model_dir.name, exc)

        models.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return models

    def _load_model_from_dir(self, model_info: Dict[str, Any]) -> Optional[Any]:
        """从模型目录加载 model.pkl。

        Args:
            model_info: ``list_available_models()`` 返回的条目。

        Returns:
            模型对象，或 None。
        """
        model_dir = Path(model_info.get("path", ""))
        pkl_file = model_dir / "model.pkl"
        if not pkl_file.exists():
            logger.error("model.pkl 不存在: %s", pkl_file)
            return None
        try:
            with open(pkl_file, "rb") as f:
                return pickle.load(f)
        except Exception as exc:
            logger.error("加载模型失败 %s: %s", pkl_file, exc)
            return None

    def _load_latest_model(self) -> Optional[Any]:
        """加载最新的可用模型。"""
        models = self.list_available_models()
        if not models:
            return None
        return self._load_model_from_dir(models[0])

    def score_today(
        self,
        model: Any = None,
        instruments: str = "csi300",
        date: str = None,
    ) -> pd.DataFrame:
        """对指定交易日所有股票进行打分。

        Args:
            model: Qlib 模型对象。若为 None，自动加载最新的可用模型。
            instruments: 股票池标识符 (csi300 / csi500 / csi800 / csi1000 / all)。
            date: 交易日，格式 YYYY-MM-DD。若为 None，使用最新交易日。

        Returns:
            DataFrame，列为 instrument, score, close, pct_change。
        """
        if model is None:
            model = self._load_latest_model()
        if model is None:
            raise ValueError(
                "没有可用的已训练模型。请先在模型训练页面训练一个模型。"
            )

        latest_date = date or self._get_latest_trading_date()
        if latest_date is None:
            raise RuntimeError("无法获取最新交易日，请检查 Qlib 数据是否已初始化。")

        # ---- 获取股票列表 ----
        stock_list = self._get_instrument_list(instruments)
        if not stock_list:
            raise ValueError(f"股票池 {instruments} 没有可用股票。")

        logger.info(
            "开始打分: 日期=%s, 股票池=%s, 数量=%d",
            latest_date, instruments, len(stock_list),
        )

        # ---- 创建预测数据集（handler 往前拉 60 天算因子，预测只取最后一天）----
        dataset = None
        try:
            predict_start = self._shift_date(latest_date, -60)
            handler = self._build_handler(stock_list, predict_start, latest_date)
            from qlib.data.dataset import DatasetH
            dataset = DatasetH(
                handler=handler,
                segments={"test": (latest_date, latest_date)},
            )
        except Exception as exc:
            logger.warning("构建预测数据集失败: %s", exc)

        try:
            if dataset is not None:
                pred = model.predict(dataset)
            else:
                raise ValueError("无法构建预测数据集")
        except Exception as exc:
            logger.warning("模型 predict() 调用失败 (%s)，尝试 generate 方式", exc)
            pred = self._predict_via_generate(model, stock_list, latest_date)

        # ---- predict 结果自带代码索引，直接构建 DataFrame ----
        if isinstance(pred, pd.Series):
            result = pred.to_frame("score").reset_index()
            result = result.rename(columns={result.columns[-2]: "instrument"})
            result = result[["instrument", "score"]]
        elif isinstance(pred, pd.DataFrame):
            result = pred.iloc[:, 0].to_frame("score").reset_index()
            result = result.rename(columns={result.columns[-2]: "instrument"})
            result = result[["instrument", "score"]]
        else:
            result = pd.DataFrame({"instrument": stock_list, "score": np.asarray(pred)})
        # Qlib 返回小写代码 (sh600000)，统一转大写对齐行情接口
        result["instrument"] = result["instrument"].str.upper()

        # ---- 补全收盘价与涨跌幅（从 Qlib 读取）----
        price_info = self._get_qlib_price_info(result["instrument"].tolist(), latest_date)
        result["close"] = result["instrument"].map(lambda s: price_info.get(s, {}).get("close", np.nan))
        result["pct_change"] = result["instrument"].map(lambda s: price_info.get(s, {}).get("pct_change", np.nan))

        # 按 score 降序排列
        result = result.sort_values("score", ascending=False).reset_index(drop=True)

        # 保留有效 score 的行
        result = result[result["score"].notna()].copy()

        logger.info("打分完成，有效结果 %d 条", len(result))
        return result

    def generate_topk(
        self,
        model: Any = None,
        topk: int = 10,
        instruments: str = "csi300",
        date: str = None,
    ) -> pd.DataFrame:
        """生成 TopK 买入列表。

        Args:
            model: Qlib 模型对象。若为 None，自动加载最新的可用模型。
            topk: 选取前 K 只股票。
            instruments: 股票池标识符。
            date: 交易日，格式 YYYY-MM-DD。若为 None，使用最新交易日。

        Returns:
            DataFrame，列为 rank, instrument, score, close, pct_change。
        """
        full_scores = self.score_today(model=model, instruments=instruments, date=date)

        top_df = full_scores.head(topk).copy()
        top_df["rank"] = range(1, len(top_df) + 1)

        out_cols = ["rank", "instrument", "score", "close", "pct_change"]
        return top_df[out_cols].reset_index(drop=True)

    def track_performance(
        self,
        signal_date: str,
        signals: pd.DataFrame,
        forward_days: List[int] = None,
    ) -> pd.DataFrame:
        """追踪历史信号的实际表现。

        对每个信号中的股票，计算其在信号日之后 T+1 / T+3 / T+5 的实际收益率。

        Args:
            signal_date: 信号生成日期，格式 ``YYYY-MM-DD``。
            signals: ``generate_topk()`` 返回的 DataFrame，至少包含 ``instrument`` 列。
            forward_days: 向前天数列表。默认为 [1, 3, 5]。

        Returns:
            DataFrame，在输入信号的基础上附加 ``return_T+N`` 列。
        """
        if forward_days is None:
            forward_days = [1, 3, 5]

        result = signals.copy()
        instruments = signals["instrument"].tolist()

        for days in forward_days:
            result[f"return_T+{days}"] = np.nan

        if not instruments:
            return result

        try:
            max_forward = max(forward_days)
            end_date = self._shift_date(signal_date, max_forward + 1)
            start_date = signal_date

            if D is None:
                return result

            qlib_syms = [s.lower() for s in instruments]
            df = D.features(
                instruments=qlib_syms, fields=["$close"],
                start_time=start_date, end_time=end_date, freq="day",
            )
            if df is None or df.empty:
                logger.warning("track_performance: Qlib 价格数据为空")
                return result

            # pivot: (datetime, instrument) → datetime × instrument
            if isinstance(df.index, pd.MultiIndex):
                price_table = df["$close"].unstack("instrument")
                price_table.columns = [c.upper() for c in price_table.columns]
            else:
                price_table = df

            signal_closes = {}
            for inst in instruments:
                col = inst.upper()
                if col in price_table.columns:
                    row = price_table[col].dropna()
                    before = row.index[row.index <= signal_date]
                    if len(before) > 0:
                        signal_closes[inst] = float(row.loc[before[-1]])

            for days in forward_days:
                target_date = self._shift_date(signal_date, days)
                col_name = f"return_T+{days}"
                for idx, row in result.iterrows():
                    inst = row["instrument"]
                    col = inst.upper()
                    if col not in price_table.columns:
                        continue
                    pr = price_table[col].dropna()
                    after = pr.index[pr.index >= target_date]
                    if len(after) == 0:
                        continue
                    base_price = signal_closes.get(inst)
                    if base_price and base_price != 0:
                        result.at[idx, col_name] = round(
                            (float(pr.loc[after[0]]) / base_price - 1) * 100, 2
                        )

        except Exception as exc:
            logger.error("track_performance 失败: %s", exc)

        return result

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _get_latest_trading_date(self) -> Optional[str]:
        """从 Qlib 日历中获取最新交易日。"""
        if D is None:
            return None
        try:
            recent_start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
            cal = D.calendar(start_time=recent_start, end_time="2099-12-31")
            if cal is not None and len(cal) > 0:
                return cal[-1].strftime("%Y-%m-%d")
        except Exception as exc:
            logger.warning("获取最新交易日失败: %s", exc)
        return datetime.now().strftime("%Y-%m-%d")

    def _shift_date(self, base_date: str, offset_days: int) -> str:
        """对日期字符串进行天偏移 (使用 Qlib 日历，缓存日历避免重复加载)。

        正数 = 向后，负数 = 向前。
        """
        if D is None or offset_days == 0:
            dt = pd.to_datetime(base_date) + timedelta(days=offset_days)
            return dt.strftime("%Y-%m-%d")

        try:
            if self._cached_calendar is None:
                self._cached_calendar = list(D.calendar(
                    start_time="2000-01-01", end_time="2099-12-31"
                ))
            cal = self._cached_calendar
            if cal is None:
                raise ValueError("无交易日历")

            base_pd = pd.Timestamp(base_date)
            import bisect
            dates_pd = [pd.Timestamp(d) for d in cal]
            pos = bisect.bisect_left(dates_pd, base_pd)
            if pos >= len(dates_pd):
                pos = len(dates_pd) - 1
            target_pos = pos + offset_days
            if target_pos < 0:
                target_pos = 0
            if target_pos >= len(dates_pd):
                target_pos = len(dates_pd) - 1
            return dates_pd[target_pos].strftime("%Y-%m-%d")
        except Exception:
            dt = pd.to_datetime(base_date) + timedelta(days=offset_days)
            return dt.strftime("%Y-%m-%d")

    def _get_instrument_list(self, instruments: str) -> List[str]:
        """获取股票池代码列表（转换为 Qlib 格式 SH600000 / SZ000001）。"""
        pool_name = POOL_MAPPING.get(instruments, instruments)
        stocks = self.data_manager.get_stock_list(pool=pool_name)
        return [to_qlib_symbol(s) for s in stocks]

    def _build_handler(
        self,
        stock_list: List[str],
        start_date: str,
        end_date: str,
    ):
        """构建 Alpha158 处理器（与回测页一致）。"""
        from qlib.contrib.data.handler import Alpha158

        return Alpha158(
            instruments=stock_list,
            start_time=start_date,
            end_time=end_date,
            freq="day",
        )

    def _predict_via_generate(
        self,
        model: Any,
        stock_list: List[str],
        date: str,
    ) -> np.ndarray:
        """通过记录器 generate() 方法获取预测分数。

        这是调用 ``model.predict()`` 失败时的回退方案。
        """
        # 尝试使用 SignalRecord 方式
        try:
            from qlib.workflow.record_temp import SignalRecord
            from qlib.data.dataset import DatasetH
            predict_start = self._shift_date(date, -60)
            handler = self._build_handler(stock_list, predict_start, date)
            dataset = DatasetH(
                handler=handler,
                segments={"test": (date, date)},
            )
            sr = SignalRecord(model, dataset, None)
            sr.generate()
            pred = sr.load("pred")
            if isinstance(pred, pd.Series):
                return pred.values
            elif isinstance(pred, pd.DataFrame):
                return pred.iloc[:, 0].values
        except Exception:
            pass

        raise RuntimeError(
            "无法通过 predict() 和 generate() 获取预测分数。"
            "请检查模型文件是否完整、QLib 数据是否正常。"
        )

    def _get_qlib_price_info(
        self,
        stock_list: List[str],
        date: str,
    ) -> Dict[str, Dict[str, Any]]:
        """从 Qlib 读取收盘价并计算日涨跌幅（相对前一日）。

        Returns:
            {SYMBOL: {close, pct_change}, ...}
        """
        result: Dict[str, Dict[str, Any]] = {}
        for sym in stock_list:
            result[sym] = {"close": np.nan, "pct_change": np.nan}

        if D is None:
            return result

        try:
            # 取前一交易日
            cal = D.calendar()
            prev_date = None
            for i, d in enumerate(cal):
                if d.strftime("%Y-%m-%d") == date and i > 0:
                    prev_date = cal[i - 1].strftime("%Y-%m-%d")
                    break
            if prev_date is None:
                return result

            qlib_syms = [s.lower() for s in stock_list]
            # 一次查询拉两天收盘价
            df = D.features(
                instruments=qlib_syms, fields=["$close"],
                start_time=prev_date, end_time=date, freq="day",
            )
            if df is not None and not df.empty and isinstance(df.index, pd.MultiIndex):
                df = df["$close"].unstack("instrument")
                df.columns = [c.upper() for c in df.columns]
                for sym in result:
                    col = sym.upper()
                    if col in df.columns:
                        row = df[col].dropna()
                        if len(row) >= 2:
                            prev_c = float(row.iloc[-2])
                            today_c = float(row.iloc[-1])
                            result[sym]["close"] = today_c
                            if prev_c > 0:
                                result[sym]["pct_change"] = (today_c / prev_c - 1) * 100
                        elif len(row) == 1:
                            result[sym]["close"] = float(row.iloc[-1])
        except Exception as exc:
            logger.warning("从 Qlib 读取行情失败: %s", exc)

        return result

