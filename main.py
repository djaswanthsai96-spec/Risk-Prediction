from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import io
import joblib
import os
from .model import predict_df, train_from_df, MODEL_PATH

app = FastAPI(title="Warranty Risk Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    factory_temp: float
    factory_pressure: float
    process_variation_index: float
    field_failure_count: int
    days_since_last_return: int
    return_count: int

@app.post("/predict")
async def predict(file: UploadFile = File(None), record: PredictRequest = None):
    # Accept either CSV upload or JSON record
    if file:
        contents = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(contents))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid CSV: {e}")
        preds = predict_df(df)
        return JSONResponse(preds.to_dict(orient="records"))
    elif record:
        df = pd.DataFrame([record.dict()])
        preds = predict_df(df)
        return JSONResponse(preds.to_dict(orient="records"))
    else:
        raise HTTPException(status_code=400, detail="Provide either CSV file or JSON body 'record'.")

@app.post("/train")
async def train(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {e}")
    if 'warranty_claim_flag' not in df.columns:
        raise HTTPException(status_code=400, detail="Training CSV must contain 'warranty_claim_flag' column.")
    model_info = train_from_df(df)
    return {"status": "trained", "model_info": model_info}

@app.get("/health")
def health():
    return {"status": "ok", "model_exists": os.path.exists(MODEL_PATH)}