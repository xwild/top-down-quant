"""ModelRegistry：从 alpha-space 的已训练 joblib 模型加载推理。

只复用 prediction 能力，不依赖 alpha-space 的 stock.* 模块。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ModelKind = Literal["logistic_clf", "lgbm_clf", "ridge_reg", "lgbm_reg"]


def _default_models_dir() -> Path:
    """优先从 alpha-space 的 mf_models 目录加载已训练模型。"""
    from config import ALPHA_SPACE_DIR
    return ALPHA_SPACE_DIR / "data" / "cache" / "mf_models"


def load_model(
    universe_key: str,
    model_kind: str,
    *,
    model_suffix: str = "",
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """加载 joblib bundle。"""
    d = models_dir or _default_models_dir()
    path = d / f"{universe_key}_{model_kind}{model_suffix}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"模型文件不存在: {path}")
    logger.info("加载模型: %s", path.name)
    return joblib.load(path)


def predict_scores(
    bundle: dict[str, Any],
    X: pd.DataFrame,
) -> np.ndarray:
    """用模型 bundle 对特征矩阵 X 打分，返回 1D 数组（概率 or 回归值）。"""
    pipeline = bundle["pipeline"]
    pre = pipeline["preprocessor"]
    est = pipeline["estimator"]
    task = bundle.get("task", "reg")
    Xs = pre.transform(X)
    if task == "clf" and hasattr(est, "predict_proba"):
        return est.predict_proba(Xs)[:, 1]
    return est.predict(Xs)


class ModelRegistry:
    """已训练模型版本管理器。"""

    def __init__(self, models_dir: Path | None = None) -> None:
        self._dir = models_dir or _default_models_dir()

    def get(
        self,
        universe_key: str,
        model_kind: str,
        *,
        model_suffix: str = "",
    ) -> dict[str, Any]:
        return load_model(
            universe_key,
            model_kind,
            model_suffix=model_suffix,
            models_dir=self._dir,
        )

    def list_available(self) -> list[dict[str, Any]]:
        results = []
        for p in sorted(self._dir.glob("*.json")):
            try:
                meta = json.loads(p.read_text(encoding="utf-8"))
                meta["artifact_path"] = str(p.with_suffix(".joblib"))
                results.append(meta)
            except Exception as exc:
                logger.debug("跳过 %s: %s", p.name, exc)
        return results

    def exists(
        self,
        universe_key: str,
        model_kind: str,
        *,
        model_suffix: str = "",
    ) -> bool:
        path = self._dir / f"{universe_key}_{model_kind}{model_suffix}.joblib"
        return path.exists()
