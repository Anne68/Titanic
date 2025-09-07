import pandas as pd
from src.preprocessing import ensure_columns, split_X_y

def test_ensure_columns_ok():
    df = pd.DataFrame({
        "Survived":[1,0],
        "Pclass":[3,1],
        "Sex":["male","female"],
        "Age":[22,38],
        "SibSp":[1,1],
        "Parch":[0,0],
        "Fare":[7.25,71.28],
        "Embarked":["S","C"]
    })
    out = ensure_columns(df)
    assert list(out.columns) == ["Survived","Pclass","Sex","Age","SibSp","Parch","Fare","Embarked"]

def test_split_X_y():
    df = pd.DataFrame({
        "Survived":[1,0,1],
        "Pclass":[3,1,2],
        "Sex":["male","female","female"],
        "Age":[22,38,26],
        "SibSp":[1,1,0],
        "Parch":[0,0,0],
        "Fare":[7.25,71.28,10.5],
        "Embarked":["S","C","S"]
    })
    X, y = split_X_y(df)
    assert "Survived" not in X.columns
    assert len(y) == len(df)
