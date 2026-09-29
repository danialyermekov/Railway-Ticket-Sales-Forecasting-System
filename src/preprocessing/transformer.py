# preprocessing/transformers.py

import pandas as pd
import numpy as np
import json
import joblib
import os
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import TargetEncoder

ARTIFACTS_DIR = 'models/artifacts'


def build_preprocessor(X: pd.DataFrame, cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    """Собирает ColumnTransformer под конкретный набор колонок."""
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', TargetEncoder(target_type='continuous', smooth='auto', cv=5), cat_cols),
        ],
        remainder='drop'
    )


def fit_preprocessor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    horizon: str,
    cat_cols: list[str],
    num_cols: list[str],
) -> tuple[ColumnTransformer, pd.DataFrame]:
    """
    Обучает препроцессор на train, сохраняет артефакт.
    Возвращает препроцессор и трансформированный X_train.
    """
    preprocessor = build_preprocessor(X_train, cat_cols, num_cols)
    X_train_transformed = preprocessor.fit_transform(X_train, y_train)
    X_train_transformed = _to_dataframe(X_train_transformed, preprocessor, cat_cols, num_cols)

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(preprocessor, f'{ARTIFACTS_DIR}/preprocessor_{horizon}.joblib')
    print(f"Препроцессор сохранён: preprocessor_{horizon}.joblib")

    return preprocessor, X_train_transformed


def transform(
    X: pd.DataFrame,
    horizon: str,
    preprocessor: ColumnTransformer | None = None,
) -> pd.DataFrame:
    """
    Трансформирует данные обученным препроцессором.
    Если препроцессор не передан — загружает из артефактов.
    """
    if preprocessor is None:
        path = f'{ARTIFACTS_DIR}/preprocessor_{horizon}.joblib'
        if not os.path.exists(path):
            raise FileNotFoundError(f"Препроцессор не найден: {path}")
        preprocessor = joblib.load(path)

    cat_cols = preprocessor.transformers_[1][2]
    num_cols = preprocessor.transformers_[0][2]

    X_transformed = preprocessor.transform(X)
    return _to_dataframe(X_transformed, preprocessor, cat_cols, num_cols)


def _to_dataframe(
    X_transformed: np.ndarray,
    preprocessor: ColumnTransformer,
    cat_cols: list[str],
    num_cols: list[str],
) -> pd.DataFrame:
    """Превращает numpy-массив обратно в DataFrame с именами колонок."""
    feature_names = num_cols + cat_cols
    return pd.DataFrame(X_transformed, columns=feature_names)