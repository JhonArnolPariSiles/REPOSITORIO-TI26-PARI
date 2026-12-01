"""Pipeline de preprocesamiento reutilizable para modelos basados en distancia."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler, StandardScaler

from .config import FEATURES, SKEWED_VARS

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler, "none": None}


def log1p_columns(X, idx):
    """Aplica log1p solo a las columnas indicadas (conserva el orden de columnas)."""
    X = np.asarray(X, dtype=float).copy()
    X[:, idx] = np.log1p(X[:, idx])
    return X


def build_preprocessor(scaler="standard", log=True, features=FEATURES):
    """Imputación por mediana -> (opcional) log1p en variables asimétricas -> (opcional) escalado."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if log:
        idx = [features.index(c) for c in features if c in SKEWED_VARS]
        steps.append(("log1p", FunctionTransformer(log1p_columns, kw_args={"idx": idx})))
    if SCALERS[scaler] is not None:
        steps.append(("scaler", SCALERS[scaler]()))
    return Pipeline(steps)
