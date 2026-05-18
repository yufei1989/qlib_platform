# -*- coding: utf-8 -*-
"""
CSV/DataFrame → Qlib 二进制格式转换器

将 Mootdx 下载的日线数据转换为 Qlib 可读取的二进制格式:
  {provider_uri}/
    calendars/day.txt          # 交易日历
    instruments/all.txt        # 股票列表
    features/{symbol}/         # 特征二进制文件
      open.day.bin
      close.day.bin
      high.day.bin
      low.day.bin
      volume.day.bin
      vwap.day.bin
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Set, Optional
import numpy as np
import pandas as pd
from qlib_factor_platform.utils.symbols import to_qlib_symbol

logger = logging.getLogger(__name__)

# Qlib 需要的原始字段
QLIB_REQUIRED_FIELDS = ["open", "close", "high", "low", "volume", "vwap", "factor"]

# 基准指数 Qlib 符号（不计入个股统计）
_BENCHMARK_INDEX_SYMBOLS = {
    "sh000300",  # 沪深300
    "sh000688",  # 科创50
    "sh000852",  # 中证1000
    "sh000905",  # 中证500
    "sh000906",  # 中证800
    "sz399006",  # 创业板指
}


class QlibDataConverter:
    """将 DataFrame 格式的股票数据转换为 Qlib 二进制格式。"""

    def __init__(self, output_dir: str = "~/.qlib/qlib_data/cn_data"):
        self.output_dir = Path(output_dir).expanduser()
        self.calendars_dir = self.output_dir / "calendars"
        self.instruments_dir = self.output_dir / "instruments"
        self.features_dir = self.output_dir / "features"

    def convert(
        self,
        stock_data_map: Dict[str, pd.DataFrame],
        progress_callback=None,
    ) -> Dict:
        """
        执行完整转换流程。

        Args:
            stock_data_map: {symbol: DataFrame}，DataFrame index=date(str YYYY-MM-DD)
            progress_callback: 可选, (step_name, progress_float) -> None

        Returns:
            dict with stats: calendar_days, stock_count, fields_written
        """
        # Step 1: 收集所有交易日
        if progress_callback:
            progress_callback("收集交易日历...", 0.0)

        all_dates = set()
        for symbol, df in stock_data_map.items():
            if df is not None and not df.empty:
                all_dates.update(str(d) for d in df.index)

        calendar = sorted(all_dates)
        logger.info(f"交易日历: {len(calendar)} 天 ({calendar[0]} ~ {calendar[-1]})")

        # Step 2: 创建目录
        self.calendars_dir.mkdir(parents=True, exist_ok=True)
        self.instruments_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

        # Step 3: 写交易日历
        if progress_callback:
            progress_callback("写入交易日历...", 0.05)
        self._write_calendar(calendar)

        # Step 4: 写股票列表
        if progress_callback:
            progress_callback("写入股票列表...", 0.1)
        qlib_symbols = self._write_instruments(stock_data_map, calendar)

        # Step 5: 写特征文件
        if progress_callback:
            progress_callback("写入特征文件...", 0.15)
        stats = self._write_features(stock_data_map, qlib_symbols, calendar, progress_callback)

        result = {
            "calendar_days": len(calendar),
            "date_range": f"{calendar[0]} ~ {calendar[-1]}" if calendar else "N/A",
            "stock_count": len(qlib_symbols),
            **stats,
        }
        logger.info(f"Qlib 数据转换完成: {result}")
        return result

    def _write_calendar(self, calendar: List[str]):
        """写入 calendars/day.txt"""
        path = self.calendars_dir / "day.txt"
        with open(path, "w") as f:
            for date in calendar:
                f.write(f"{date}\n")
        logger.info(f"日历写入: {path} ({len(calendar)} 天)")

    def _write_instruments(
        self,
        stock_data_map: Dict[str, pd.DataFrame],
        calendar: List[str],
    ) -> Dict[str, str]:
        """
        写入 instruments/all.txt
        返回 {原始symbol: qlib_symbol} 映射
        """
        symbol_map = {}
        path = self.instruments_dir / "all.txt"

        with open(path, "w") as f:
            for symbol, df in stock_data_map.items():
                if df is None or df.empty:
                    continue

                qlib_sym = to_qlib_symbol(symbol)
                symbol_map[symbol] = qlib_sym

                start_date = str(df.index.min())
                end_date = str(df.index.max())
                f.write(f"{qlib_sym}\t{start_date}\t{end_date}\n")

        logger.info(f"股票列表写入: {path} ({len(symbol_map)} 只)")
        return symbol_map

    def _write_features(
        self,
        stock_data_map: Dict[str, pd.DataFrame],
        qlib_symbols: Dict[str, str],
        calendar: List[str],
        progress_callback=None,
    ) -> Dict:
        """写入 features/{symbol}/*.bin 二进制文件"""
        date_to_idx = {d: i for i, d in enumerate(calendar)}
        total = len(qlib_symbols)
        written_fields = set()
        stock_count = 0

        for i, (symbol, df) in enumerate(stock_data_map.items()):
            if df is None or df.empty:
                continue

            qlib_sym = qlib_symbols.get(symbol)
            if not qlib_sym:
                continue

            symbol_dir = self.features_dir / qlib_sym.lower()
            symbol_dir.mkdir(parents=True, exist_ok=True)

            df_dates = set(str(d) for d in df.index)

            for field in QLIB_REQUIRED_FIELDS:
                if field not in df.columns:
                    continue

                values, start_idx = self._align_to_calendar(
                    df, field, calendar, df_dates, date_to_idx
                )

                if values is None or len(values) == 0:
                    continue

                bin_path = symbol_dir / f"{field}.day.bin"
                data_array = np.array(values, dtype="<f4")
                header = np.array([float(start_idx)], dtype="<f4")
                np.concatenate([header, data_array]).tofile(bin_path)

                written_fields.add(field)

            stock_count += 1

            if progress_callback and total > 0:
                progress_callback(
                    f"写入特征文件... ({stock_count}/{total})",
                    0.15 + 0.80 * (i + 1) / total,
                )

        return {
            "stock_count": stock_count,
            "fields_written": sorted(written_fields),
        }

    def _align_to_calendar(
        self,
        df: pd.DataFrame,
        field: str,
        calendar: List[str],
        df_dates: Set[str],
        date_to_idx: Dict[str, int],
    ) -> tuple:
        """将股票数据对齐到统一日历，返回 (values_list, start_idx)"""
        stock_start_date = str(df.index.min())
        stock_end_date = str(df.index.max())

        start_idx = date_to_idx.get(stock_start_date)
        end_idx = date_to_idx.get(stock_end_date)

        if start_idx is None or end_idx is None:
            return None, None

        values = []
        for i in range(start_idx, end_idx + 1):
            date = calendar[i]
            if date in df_dates:
                val = df.loc[date, field]
                values.append(float(val) if not pd.isna(val) else np.nan)
            else:
                values.append(np.nan)

        # 转换为 float32
        arr = np.array(values, dtype="<f4")
        # 前向填充 NaN（停牌日沿用前一日价格）
        arr = self._forward_fill(arr)

        return list(arr), start_idx

    @staticmethod
    def _forward_fill(arr: np.ndarray) -> np.ndarray:
        """前向填充 NaN"""
        mask = np.isnan(arr)
        if not mask.any():
            return arr
        idx = np.where(~mask, np.arange(len(arr)), 0)
        np.maximum.accumulate(idx, out=idx)
        return arr[idx]

    def append(self, stock_data_map: Dict[str, pd.DataFrame]) -> int:
        """增量追加数据，不覆盖日历和已有股票列表。返回新增股票数。"""
        if not stock_data_map:
            return 0

        # 加载已有日历
        cal_file = self.calendars_dir / "day.txt"
        calendar = []
        if cal_file.exists():
            with open(cal_file) as f:
                calendar = [l.strip() for l in f if l.strip()]

        # 合并新日期
        new_dates = set()
        for df in stock_data_map.values():
            if df is not None and not df.empty:
                new_dates.update(str(d) for d in df.index)
        added_dates = new_dates - set(calendar)
        if added_dates:
            calendar = sorted(set(calendar) | new_dates)
            with open(cal_file, "w") as f:
                for d in calendar:
                    f.write(f"{d}\n")
            logger.info(f"日历追加 {len(added_dates)} 天")

        date_to_idx = {d: i for i, d in enumerate(calendar)}
        updated = 0

        for symbol, df in stock_data_map.items():
            if df is None or df.empty:
                continue
            qlib_sym = to_qlib_symbol(symbol)
            sym_dir = self.features_dir / qlib_sym.lower()
            sym_dir.mkdir(parents=True, exist_ok=True)
            df_dates = set(str(d) for d in df.index)

            for field in QLIB_REQUIRED_FIELDS:
                if field not in df.columns:
                    continue
                bin_path = sym_dir / f"{field}.day.bin"

                # 读已有数据
                old_start, old_vals = 0, np.array([], dtype="<f4")
                if bin_path.exists():
                    raw = np.fromfile(bin_path, dtype="<f4")
                    old_start = int(raw[0])
                    old_vals = raw[1:]

                # 将新数据映射到日历位置
                for date_str in df_dates:
                    val = df.loc[date_str, field]
                    if pd.isna(val):
                        continue
                    ci = date_to_idx[date_str]
                    if old_start == 0 and len(old_vals) == 0:
                        # 新文件
                        old_start = ci
                        old_vals = np.array([float(val)], dtype="<f4")
                    elif ci < old_start:
                        # 数据比已有起始更早，前插
                        pad = np.full(old_start - ci - 1, np.nan, dtype="<f4")
                        old_vals = np.concatenate(
                            [np.array([float(val)], dtype="<f4"), pad, old_vals]
                        )
                        old_start = ci
                    elif ci - old_start < len(old_vals):
                        # 更新已有位置
                        old_vals[ci - old_start] = float(val)
                    else:
                        # 追尾
                        pad = np.full(ci - old_start - len(old_vals), np.nan, dtype="<f4")
                        old_vals = np.concatenate(
                            [old_vals, pad, np.array([float(val)], dtype="<f4")]
                        )

                # 前向填充 NaN（停牌日延续前值）
                arr = old_vals.copy()
                mask = np.isnan(arr)
                if mask.any():
                    idx = np.where(~mask, np.arange(len(arr)), 0)
                    np.maximum.accumulate(idx, out=idx)
                    arr = arr[idx]

                header = np.array([float(old_start)], dtype="<f4")
                np.concatenate([header, arr]).tofile(bin_path)

            updated += 1

        logger.info(f"增量更新完成: {updated} 只股票")
        return updated

    def check_existing(self) -> Dict:
        """检查已有 Qlib 数据的状态"""
        cal_file = self.calendars_dir / "day.txt"
        ins_file = self.instruments_dir / "all.txt"

        calendar_days = 0
        date_range = "N/A"
        if cal_file.exists():
            with open(cal_file) as f:
                dates = [line.strip() for line in f if line.strip()]
            calendar_days = len(dates)
            date_range = f"{dates[0]} ~ {dates[-1]}" if dates else "N/A"

        stock_count = 0
        if ins_file.exists():
            with open(ins_file) as f:
                stock_count = sum(
                    1 for line in f
                    if line.strip() and line.strip().split("\t")[0].lower() not in _BENCHMARK_INDEX_SYMBOLS
                )

        # 检查特征文件覆盖
        features_exist = self.features_dir.exists()
        feature_stock_count = 0
        field_coverage = {}
        if features_exist:
            stock_dirs = list(self.features_dir.glob("*"))
            feature_stock_count = len([d for d in stock_dirs if d.is_dir() and d.name not in _BENCHMARK_INDEX_SYMBOLS])
            # 采样检查字段覆盖
            if stock_dirs:
                sample_dir = next(d for d in stock_dirs if d.is_dir())
                for field in QLIB_REQUIRED_FIELDS:
                    field_path = sample_dir / f"{field}.day.bin"
                    field_coverage[field] = field_path.exists()

        return {
            "initialized": cal_file.exists() and ins_file.exists() and feature_stock_count > 0,
            "calendar_days": calendar_days,
            "date_range": date_range,
            "stock_count": stock_count,
            "feature_stock_count": feature_stock_count,
            "field_coverage": field_coverage,
            "missing_fields": [f for f in QLIB_REQUIRED_FIELDS if f not in field_coverage or not field_coverage[f]],
            "data_dir": str(self.output_dir),
        }
