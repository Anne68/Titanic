from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import JSONResponse
import pandas as pd, joblib, os, io
from src.schemas import Passenger
from src.logger import get_logger
from src.monitoring import setup_instrumentation

APP_VERSION = "1.0.0"
MODEL_PATH = "models/model.joblib"

logger = get_logger("api")
app = FastAPI(title="Titanic API", version=APP_VERSION)

# Prometheus metrics
setup_instrumentation(app)

# Lazy-load model
_model = None
def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(500, detail="Model not found. Train it first (python src/train.py).")
        _model = joblib.load(MODEL_PATH)
        logger.info("Model loaded")
    return _model

@app.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION}

@app.get("/version")
def version():
    return {"version": APP_VERSION}

@app.post("/predict")
def predict(passenger: Passenger, simulate_error: bool = Query(default=False)):
    # C20/C21: simulate incident if requested
    if simulate_error:
        logger.error("Simulated incident triggered on /predict")
        # deliberate NameError
        return not_defined_model.predict([[1,2,3]])  # type: ignore

    model = get_model()
    df = pd.DataFrame([passenger.model_dump()])
    try:
        pred = model.predict(df)[0]
        proba = float(model.predict_proba(df)[0][1])
        logger.info(f"Prediction={pred} Proba={proba:.4f}")
        return {"survived": int(pred), "probability_survive": proba}
    except Exception as e:
        logger.exception("Error during prediction")
        raise HTTPException(500, detail=str(e))

@app.post("/batch_predict")
async def batch_predict(file: UploadFile = File(...)):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        df = pd.read_csv(io.BytesIO(content), sep=';')
    if "Survived" in df.columns:
        df = df.drop(columns=["Survived"])
    model = get_model()
    try:
        preds = model.predict(df)
        probas = model.predict_proba(df)[:,1]
        out = df.copy()
        out["survived_pred"] = preds
        out["proba_survive"] = probas
        return JSONResponse(out.to_dict(orient="records"))
    except Exception as e:
        logger.exception("Error during batch prediction")
        raise HTTPException(500, detail=str(e))
