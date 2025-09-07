from typing import Tuple, List
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["Age", "SibSp", "Parch", "Fare"]
CAT_COLS = ["Pclass", "Sex", "Embarked"]

def build_preprocess_pipeline() -> ColumnTransformer:
    numeric = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, NUM_COLS),
            ("cat", categorical, CAT_COLS),
        ]
    )
    return pre

def split_X_y(df: pd.DataFrame, target: str = "Survived") -> Tuple[pd.DataFrame, pd.Series]:
    y = df[target]
    X = df.drop(columns=[target])
    return X, y

def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    expected = ["Survived","Pclass","Sex","Age","SibSp","Parch","Fare","Embarked"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df[expected]
