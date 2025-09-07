from pydantic import BaseModel, Field, field_validator
from typing import Optional

class Passenger(BaseModel):
    Pclass: int = Field(..., ge=1, le=3)
    Sex: str
    Age: float
    SibSp: int
    Parch: int
    Fare: float
    Embarked: str

    @field_validator("Sex")
    @classmethod
    def sex_validate(cls, v):
        v = v.lower()
        if v not in {"male", "female"}:
            raise ValueError("Sex must be 'male' or 'female'")
        return v

    @field_validator("Embarked")
    @classmethod
    def embarked_validate(cls, v):
        v = v.upper()
        if v not in {"S", "C", "Q"}:
            raise ValueError("Embarked must be one of 'S','C','Q'")
        return v
