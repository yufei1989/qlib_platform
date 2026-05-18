# -*- coding: utf-8 -*-
"""
QLib模型训练引擎

封装Qlib原生的数据集处理、模型训练、预测评估流程。
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Union
import logging
import traceback
from datetime import datetime

from qlib_factor_platform.config import get_settings

logger = logging.getLogger(__name__)


class ModelTrainer:
    """QLib模型训练引擎

    使用Qlib workflow封装数据加载、模型训练、预测与IC评估的完整流程。

    Parameters
    ----------
    settings : Settings
        来自 qlib_factor_platform.config.get_settings() 的配置对象
    """

    def __init__(self, settings=None):
        self.settings = settings or get_settings()

        # 确保Qlib已初始化
        self._qlib_initialized = self._ensure_qlib()

        # 模型存储根目录
        self.models_dir = Path(self.settings.cache_dir).expanduser() / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # 运行时状态
        self._last_model = None
        self._last_dataset = None
        self._last_handler = None

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def train(
        self,
        dataset_handler: str = "Alpha158",
        model_type: str = "lightgbm",
        model_params: Optional[dict] = None,
        train_start: str = "2019-01-01",
        train_end: str = "2023-12-31",
        valid_start: str = "2024-01-01",
        valid_end: str = "2024-12-31",
        test_start: str = "2025-01-01",
        test_end: str = "2026-05-10",
        instruments: str = "csi300",
        progress_callback=None,
    ) -> dict:
        """训练模型并返回评估结果。

        Returns
        -------
        dict
            model       : 训练好的模型实例
            ic          : 信息系数 (Pearson)
            icir        : IC信息比率 (IC均值 / IC标准差)
            rank_ic     : 排名IC (Spearman)
            predictions : 测试集预测DataFrame
            model_path  : 模型保存路径
        """
        if not self._qlib_initialized:
            raise RuntimeError(
                "QLib未完成初始化，无法训练模型。"
                "请先在数据管理页面拉取数据。"
            )

        model_params = model_params or {}

        # 1. 创建数据处理器
        handler = self._create_handler(
            dataset_handler, instruments,
            train_start, test_end, train_end,
        )

        # 2. 创建数据集
        dataset = self._create_dataset(
            handler,
            train_start, train_end,
            valid_start, valid_end,
            test_start, test_end,
        )

        # 3. 创建模型
        model = self._create_model(model_type, model_params)

        # 4. 训练 (带进度回调)
        self._fit_model(model, dataset, model_type, progress_callback)

        # 5. 预测测试集
        predictions = self._predict(model, dataset)

        # 6. 评估指标
        metrics = self._evaluate(dataset, predictions)

        # 7. 保存模型
        model_path = self._save_model(model, model_type, dataset_handler, metrics)

        # 缓存运行时对象
        self._last_model = model
        self._last_dataset = dataset
        self._last_handler = handler

        return {
            "model": model,
            "ic": metrics["ic"],
            "icir": metrics["icir"],
            "rank_ic": metrics["rank_ic"],
            "predictions": predictions,
            "model_path": model_path,
        }

    def get_feature_importance(self) -> Optional[pd.Series]:
        """获取最近一次训练模型的特征重要性。

        Returns
        -------
        pd.Series or None
            特征名 -> 重要性值，如果模型不支持则返回None
        """
        if self._last_model is None:
            return None
        try:
            if hasattr(self._last_model, "get_feature_importance"):
                return self._last_model.get_feature_importance()
        except Exception:
            pass
        return None

    def list_saved_models(self) -> list:
        """列出已保存的模型信息。

        Returns
        -------
        list[dict]
        """
        models = []
        if not self.models_dir.exists():
            return models
        for model_dir in sorted(self.models_dir.iterdir(), reverse=True):
            if model_dir.is_dir():
                try:
                    info_path = model_dir / "info.json"
                    if info_path.exists():
                        import json
                        with open(info_path, "r") as f:
                            info = json.load(f)
                        info["path"] = str(model_dir)
                        models.append(info)
                except Exception:
                    pass
        return models

    # ------------------------------------------------------------------
    # 内部: Qlib 初始化
    # ------------------------------------------------------------------

    def _ensure_qlib(self) -> bool:
        """确认Qlib已初始化并可正常使用。"""
        try:
            import qlib
            from qlib.data import D
            from qlib.constant import REG_CN

            provider_uri = str(Path(self.settings.qlib_provider_uri).expanduser())

            # 检查数据目录是否存在且有内容
            features_dir = Path(provider_uri) / "features"
            if not features_dir.exists() or not any(features_dir.glob("**/*")):
                logger.warning("QLib数据目录为空，需要先拉取数据")
                return False

            # 初始化（避免重复初始化）
            try:
                D.calendar()
            except Exception:
                qlib.init(
                    provider_uri=provider_uri,
                    region=REG_CN,
                    expression_cache=None,
                    logging_level="INFO",
                    auto_mount=True,
                )

            # 验证可用性 — 用实际数据范围而非硬编码日期
            try:
                cal_file = Path(provider_uri) / "calendars" / "day.txt"
                if cal_file.exists():
                    with open(cal_file) as f:
                        first_date = f.readline().strip()
                    calendar = D.calendar(start_time=first_date, end_time=first_date)
                else:
                    calendar = []
                if len(calendar) == 0:
                    logger.warning("QLib初始化后无法获取交易日历")
                    return False
                logger.info("QLib初始化成功，交易日历正常")
                return True
            except Exception as e:
                logger.warning(f"QLib验证失败: {e}")
                return False

        except ImportError:
            logger.error("QLib未安装")
            return False
        except Exception:
            logger.error(f"QLib初始化异常: {traceback.format_exc()}")
            return False

    # ------------------------------------------------------------------
    # 内部: 数据处理器
    # ------------------------------------------------------------------

    def _create_handler(
        self,
        handler_name: str,
        instruments: str,
        start_time: str,
        end_time: str,
        fit_end_time: str = None,
    ):
        """创建 Qlib 数据处理器。

        start_time / end_time: 数据加载范围（从训练开始到测试结束）
        fit_end_time: 标准化拟合截止时间（不包含测试期，防止信息泄露）
        """
        from qlib.contrib.data.handler import Alpha158, Alpha360

        if handler_name == "Alpha360":
            handler_cls = Alpha360
        else:
            handler_cls = Alpha158

        logger.info(
            "创建数据处理器: %s, instruments=%s, %s -> %s, fit_end=%s",
            handler_name, instruments, start_time, end_time, fit_end_time,
        )

        handler = handler_cls(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            freq="day",
            fit_start_time=start_time,
            fit_end_time=fit_end_time or end_time,
        )
        return handler

    # ------------------------------------------------------------------
    # 内部: 数据集
    # ------------------------------------------------------------------

    def _create_dataset(
        self,
        handler,
        train_start: str,
        train_end: str,
        valid_start: str,
        valid_end: str,
        test_start: str,
        test_end: str,
    ):
        """创建带时间分段的数据集。"""
        from qlib.data.dataset import DatasetH

        segments = {
            "train": (train_start, train_end),
            "valid": (valid_start, valid_end),
            "test": (test_start, test_end),
        }

        logger.info("创建数据集，分段: %s", segments)

        dataset = DatasetH(handler=handler, segments=segments)
        return dataset

    # ------------------------------------------------------------------
    # 内部: 模型工厂
    # ------------------------------------------------------------------

    def _create_model(self, model_type: str, params: dict):
        """根据类型和参数创建模型实例（不修改传入的 params）。"""
        model_type_lower = model_type.lower()
        p = dict(params)  # 防御性拷贝

        if model_type_lower == "lightgbm":
            from qlib.contrib.model.gbdt import LGBModel
            lgb_params = {
                "loss": p.pop("loss", "mse"),
                "num_boost_round": p.pop("num_boost_round", 300),
                "early_stopping_rounds": p.pop("early_stopping_rounds", 30),
                "learning_rate": p.pop("learning_rate", 0.05),
                "num_leaves": p.pop("num_leaves", 128),
                "max_depth": p.pop("max_depth", 8),
                "feature_fraction": p.pop("feature_fraction", 0.8),
                "bagging_fraction": p.pop("bagging_fraction", 0.8),
                "bagging_freq": p.pop("bagging_freq", 1),
                "lambda_l1": p.pop("lambda_l1", 0.0),
                "lambda_l2": p.pop("lambda_l2", 0.0),
            }
            lgb_params.update(p)
            logger.info("创建 LightGBM 模型: %s", lgb_params)
            return LGBModel(**lgb_params)

        elif model_type_lower == "xgboost":
            from qlib.contrib.model.xgboost import XGBModel
            xgb_params = {
                "max_depth": p.pop("max_depth", 6),
                "learning_rate": p.pop("learning_rate", 0.05),
                "n_estimators": p.pop("n_estimators", 300),
                "subsample": p.pop("subsample", 0.8),
                "colsample_bytree": p.pop("colsample_bytree", 0.8),
                "reg_alpha": p.pop("reg_alpha", 0.0),
                "reg_lambda": p.pop("reg_lambda", 1.0),
                "objective": p.pop("objective", "reg:squarederror"),
            }
            xgb_params.update(p)
            logger.info("创建 XGBoost 模型: %s", xgb_params)
            model = XGBModel(**xgb_params)
            model._fit_kwargs = {
                "num_boost_round": xgb_params.get("n_estimators", 1000),
            }
            return model

        elif model_type_lower == "catboost":
            from qlib.contrib.model.catboost_model import CatBoostModel
            cb_params = {
                "loss": p.pop("loss", "RMSE"),
                "learning_rate": p.pop("learning_rate", 0.05),
                "max_depth": p.pop("max_depth", 6),
                "iterations": p.pop("iterations", 300),
            }
            cb_params.update(p)
            logger.info("创建 CatBoost 模型: %s", cb_params)
            return CatBoostModel(**cb_params)

        else:
            raise ValueError(f"不支持的模型类型: {model_type}，可选: lightgbm / xgboost / catboost")

    # ------------------------------------------------------------------
    # 内部: 训练
    # ------------------------------------------------------------------

    def _fit_model(self, model, dataset, model_type: str, progress_callback=None):
        """训练模型。"""
        logger.info("开始训练 %s 模型 ...", model_type)

        # 通用 fit 参数
        fit_kwargs = {}

        if model_type.lower() == "lightgbm":
            fit_kwargs["num_boost_round"] = getattr(model, "num_boost_round", 300)
            fit_kwargs["early_stopping_rounds"] = getattr(model, "early_stopping_rounds", 30)
            fit_kwargs["verbose_eval"] = 50
        elif model_type.lower() == "xgboost":
            fit_kwargs = getattr(model, "_fit_kwargs", {}).copy()
            fit_kwargs.setdefault("num_boost_round", 1000)
            fit_kwargs.setdefault("early_stopping_rounds", 50)
            fit_kwargs.setdefault("verbose_eval", 50)
        elif model_type.lower() == "catboost":
            fit_kwargs["num_boost_round"] = 300
            fit_kwargs["early_stopping_rounds"] = 30
            fit_kwargs["verbose_eval"] = 50

        evals_result = {}
        fit_kwargs["evals_result"] = evals_result

        if progress_callback:
            progress_callback(0.1)

        model.fit(dataset, **fit_kwargs)

        if progress_callback:
            progress_callback(0.6)

        logger.info("模型训练完成")

    # ------------------------------------------------------------------
    # 内部: 预测
    # ------------------------------------------------------------------

    def _predict(self, model, dataset):
        """对测试集进行预测。"""
        logger.info("对测试集进行预测 ...")
        predictions = model.predict(dataset, segment="test")
        logger.info("预测完成，样本数: %d", len(predictions))
        return predictions

    # ------------------------------------------------------------------
    # 内部: 评估
    # ------------------------------------------------------------------

    def _evaluate(self, dataset, predictions: pd.Series) -> dict:
        """计算IC、ICIR、Rank IC等评估指标。"""
        from qlib.data.dataset.handler import DataHandlerLP

        logger.info("计算评估指标 ...")

        # 获取测试集实际标签
        try:
            label_df = dataset.prepare("test", col_set="label", data_key=DataHandlerLP.DK_L)
            if isinstance(label_df, pd.DataFrame):
                if label_df.shape[1] == 1:
                    actual = label_df.iloc[:, 0]
                else:
                    actual = label_df.iloc[:, 0]
            else:
                actual = label_df

            # 对齐预测与实际值
            common_idx = predictions.index.intersection(actual.index)
            if len(common_idx) == 0:
                logger.warning("预测值与实际标签没有重叠索引")
                return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0}

            pred_aligned = predictions.loc[common_idx]
            actual_aligned = actual.loc[common_idx]

            # 去除 NaN
            mask = pred_aligned.notna() & actual_aligned.notna()
            pred_clean = pred_aligned[mask]
            actual_clean = actual_aligned[mask]

            if len(pred_clean) < 2:
                logger.warning("有效样本不足，无法计算IC")
                return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0}

            # 按日期分组计算IC
            if isinstance(pred_clean.index, pd.MultiIndex):
                # MultiIndex (datetime, instrument)
                ic_series = pred_clean.groupby(level=0).corr(
                    actual_clean.groupby(level=0).transform(lambda x: x),
                    method="pearson",
                )
                rank_ic_series = pred_clean.groupby(level=0).corr(
                    actual_clean.groupby(level=0).transform(lambda x: x),
                    method="spearman",
                )
            else:
                # DatetimeIndex
                ic = pred_clean.corr(actual_clean, method="pearson")
                rank_ic = pred_clean.corr(actual_clean, method="spearman")
                ic_series = pd.Series([ic])
                rank_ic_series = pd.Series([rank_ic])

            mean_ic = float(ic_series.mean()) if len(ic_series) > 0 else 0.0
            std_ic = float(ic_series.std(ddof=0)) if len(ic_series) > 1 else 1e-8
            icir = mean_ic / std_ic if std_ic > 0 else 0.0
            mean_rank_ic = float(rank_ic_series.mean()) if len(rank_ic_series) > 0 else 0.0

            logger.info(
                "IC=%.4f, ICIR=%.4f, Rank_IC=%.4f",
                mean_ic, icir, mean_rank_ic,
            )

            return {
                "ic": round(mean_ic, 6),
                "icir": round(icir, 4),
                "rank_ic": round(mean_rank_ic, 6),
                "ic_series": ic_series,
                "rank_ic_series": rank_ic_series,
            }

        except Exception as e:
            logger.error(f"评估指标计算失败: {traceback.format_exc()}")
            return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0}

    # ------------------------------------------------------------------
    # 内部: 模型持久化
    # ------------------------------------------------------------------

    def _save_model(
        self,
        model,
        model_type: str,
        handler_name: str,
        metrics: dict,
    ) -> str:
        """保存模型到本地目录。"""
        import json

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"{model_type}_{handler_name}_{timestamp}"
        model_dir = self.models_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        import pickle
        with open(model_dir / "model.pkl", "wb") as f:
            pickle.dump(model, f)

        # 保存元信息
        info = {
            "name": model_name,
            "model_type": model_type,
            "handler": handler_name,
            "ic": metrics.get("ic", 0),
            "icir": metrics.get("icir", 0),
            "rank_ic": metrics.get("rank_ic", 0),
            "created_at": timestamp,
        }
        with open(model_dir / "info.json", "w") as f:
            json.dump(info, f, indent=2)

        logger.info("模型已保存: %s", model_dir)
        return str(model_dir)
