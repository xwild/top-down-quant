"""多因子 ML 训练：Logistic / LightGBM 分类 + Ridge / LightGBM 回归。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import MF_ML_FEATURE_VERSION, MF_ML_MODELS_DIR
from stock.clf_metrics import _eval_clf
from stock.factor_analysis.mf_ml_dataset import UniverseDataset, xy_from_frame

ModelKind = Literal[
    "logistic_clf",
    "lgbm_clf",
    "ridge_reg",
    "lgbm_reg",
]

MODEL_KINDS: tuple[ModelKind, ...] = (
    "logistic_clf",
    "lgbm_clf",
    "ridge_reg",
    "lgbm_reg",
)


@dataclass
class TrainedModel:
    universe_key: str
    universe_label: str
    model_kind: ModelKind
    task: Literal["clf", "reg"]
    pipeline: Any
    feature_cols: tuple[str, ...]
    train_metrics: dict[str, Any] = field(default_factory=dict)
    test_metrics: dict[str, Any] = field(default_factory=dict)
    artifact_path: str | None = None


def _make_preprocessor() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def _fit_transform_train(
    X_tr: pd.DataFrame,
    pre: Pipeline,
) -> np.ndarray:
    X_clean = X_tr.replace([np.inf, -np.inf], np.nan)
    return pre.fit_transform(X_clean)


def _transform(pre: Pipeline, X: pd.DataFrame) -> np.ndarray:
    X_clean = X.replace([np.inf, -np.inf], np.nan)
    return pre.transform(X_clean)


def _eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 6),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 6),
        "direction_hit": round(float(np.mean(np.sign(y_true) == np.sign(y_pred))), 4),
    }


def _train_logistic(X_tr: np.ndarray, y_tr: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)
    return clf


def _train_lgbm_clf(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    try:
        from lightgbm import LGBMClassifier, early_stopping

        model = LGBMClassifier(
            n_estimators=300,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[early_stopping(stopping_rounds=30, verbose=False)],
        )
        return model
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        return model


def _train_ridge(X_tr: np.ndarray, y_tr: np.ndarray) -> RidgeCV:
    reg = RidgeCV(alphas=np.logspace(-3, 3, 13), cv=TimeSeriesSplit(n_splits=3))
    reg.fit(X_tr, y_tr)
    return reg


def _train_lgbm_reg(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    try:
        from lightgbm import LGBMRegressor, early_stopping

        model = LGBMRegressor(
            n_estimators=300,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[early_stopping(stopping_rounds=30, verbose=False)],
        )
        return model
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        return model


def _split_valid(X: pd.DataFrame, y: pd.Series, valid_ratio: float = 0.2):
    n = len(X)
    cut = max(1, int(n * (1 - valid_ratio)))
    return X.iloc[:cut], y.iloc[:cut], X.iloc[cut:], y.iloc[cut:]


def train_universe_models(
    ds: UniverseDataset,
    *,
    model_kinds: tuple[ModelKind, ...] = MODEL_KINDS,
    save: bool = True,
    model_suffix: str = "",
    feature_version: str = "style",
) -> list[TrainedModel]:
    label_col = getattr(ds, "label_col", None) or "current_return"
    X_tr, y_reg_tr, y_clf_tr = xy_from_frame(ds.train, ds.feature_cols, label_col)
    X_te, y_reg_te, y_clf_te = xy_from_frame(ds.test, ds.feature_cols, label_col)
    if len(X_tr) < 100 or len(X_te) < 20:
        return []

    pre = _make_preprocessor()
    X_tr_s = _fit_transform_train(X_tr, pre)
    X_te_s = _transform(pre, X_te)

    X_fit, y_fit, X_val, y_val = _split_valid(X_tr, y_reg_tr)
    X_fit_s = pre.transform(X_fit)
    X_val_s = pre.transform(X_val)
    _, y_clf_fit, _, y_clf_val = _split_valid(X_tr, y_clf_tr)

    results: list[TrainedModel] = []
    for kind in model_kinds:
        if kind in ("logistic_clf", "lgbm_clf"):
            est = (
                _train_logistic(X_tr_s, y_clf_tr.values)
                if kind == "logistic_clf"
                else _train_lgbm_clf(X_fit_s, y_clf_fit.values, X_val_s, y_clf_val.values)
            )
            tr_pred = est.predict(X_tr_s)
            tr_prob = est.predict_proba(X_tr_s)[:, 1] if hasattr(est, "predict_proba") else None
            te_pred = est.predict(X_te_s)
            te_prob = est.predict_proba(X_te_s)[:, 1] if hasattr(est, "predict_proba") else None
            bundle = {"preprocessor": pre, "estimator": est}
            tm = TrainedModel(
                universe_key=ds.universe_key,
                universe_label=ds.label,
                model_kind=kind,
                task="clf",
                pipeline=bundle,
                feature_cols=ds.feature_cols,
                train_metrics=_eval_clf(y_clf_tr.values, tr_pred, tr_prob),
                test_metrics=_eval_clf(y_clf_te.values, te_pred, te_prob),
            )
        else:
            est = (
                _train_ridge(X_tr_s, y_reg_tr.values)
                if kind == "ridge_reg"
                else _train_lgbm_reg(X_fit_s, y_fit.values, X_val_s, y_val.values)
            )
            tr_pred = est.predict(X_tr_s)
            te_pred = est.predict(X_te_s)
            bundle = {"preprocessor": pre, "estimator": est}
            tm = TrainedModel(
                universe_key=ds.universe_key,
                universe_label=ds.label,
                model_kind=kind,
                task="reg",
                pipeline=bundle,
                feature_cols=ds.feature_cols,
                train_metrics=_eval_reg(y_reg_tr.values, tr_pred),
                test_metrics=_eval_reg(y_reg_te.values, te_pred),
            )

        if save:
            tm.artifact_path = str(_save_model(tm, model_suffix=model_suffix, feature_version=feature_version))
        results.append(tm)
    return results


def _save_model(
    tm: TrainedModel,
    *,
    model_suffix: str = "",
    feature_version: str = MF_ML_FEATURE_VERSION,
) -> Path:
    MF_ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MF_ML_MODELS_DIR / f"{tm.universe_key}_{tm.model_kind}{model_suffix}.joblib"
    joblib.dump(
        {
            "universe_key": tm.universe_key,
            "universe_label": tm.universe_label,
            "model_kind": tm.model_kind,
            "task": tm.task,
            "feature_cols": tm.feature_cols,
            "feature_version": feature_version,
            "pipeline": tm.pipeline,
            "train_metrics": tm.train_metrics,
            "test_metrics": tm.test_metrics,
        },
        path,
    )
    meta_path = path.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                "universe_key": tm.universe_key,
                "model_kind": tm.model_kind,
                "task": tm.task,
                "feature_version": feature_version,
                "feature_cols": list(tm.feature_cols),
                "train_metrics": tm.train_metrics,
                "test_metrics": tm.test_metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def load_model(
    universe_key: str,
    model_kind: ModelKind,
    *,
    model_suffix: str = "",
) -> dict[str, Any]:
    path = MF_ML_MODELS_DIR / f"{universe_key}_{model_kind}{model_suffix}.joblib"
    return joblib.load(path)


def predict_scores(
    bundle: dict[str, Any],
    X: pd.DataFrame,
) -> np.ndarray:
    pre = bundle["pipeline"]["preprocessor"]
    est = bundle["pipeline"]["estimator"]
    task = bundle["task"]
    Xs = pre.transform(X)
    if task == "clf" and hasattr(est, "predict_proba"):
        return est.predict_proba(Xs)[:, 1]
    return est.predict(Xs)


def train_all_universes(
    datasets: dict[str, UniverseDataset],
    *,
    model_kinds: tuple[ModelKind, ...] = MODEL_KINDS,
    model_suffix: str = "",
    feature_version: str = "style",
) -> list[TrainedModel]:
    all_models: list[TrainedModel] = []
    for ds in datasets.values():
        all_models.extend(
            train_universe_models(
                ds,
                model_kinds=model_kinds,
                model_suffix=model_suffix,
                feature_version=feature_version,
            )
        )
    return all_models


def models_to_train_rows(models: list[TrainedModel]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in models:
        rows.append(
            {
                "universe_key": m.universe_key,
                "universe_label": m.universe_label,
                "model_kind": m.model_kind,
                "task": m.task,
                **{f"train_{k}": v for k, v in m.train_metrics.items()},
                **{f"test_{k}": v for k, v in m.test_metrics.items()},
            }
        )
    return rows
