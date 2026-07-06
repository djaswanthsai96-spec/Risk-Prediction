#!/usr/bin/env bash
set -euo pipefail

ROOT="Risk-Prediction"
rm -rf "$ROOT"
mkdir -p "$ROOT"

# README
cat > "$ROOT/README.md" <<'EOF'
# Warranty Risk Predictor

A web application that predicts warranty risk based on factory process deviations, field failures, and customer returns.

Author: Jaswanthsai
License: MIT

Features
- FastAPI backend that trains and serves a scikit-learn RandomForest model.
- React frontend to upload CSV data and view predictions.
- Endpoints for training on new data and making predictions.
- Dockerized services and docker-compose for local development.
- Example synthetic dataset and training script.

Quickstart (local)
1. Backend
   - cd backend
   - python3 -m venv .venv && source .venv/bin/activate
   - pip install -r requirements.txt
   - python train.py            # trains a model to models/model.joblib
   - uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

2. Frontend
   - cd frontend
   - npm install
   - npm start

Or with Docker Compose:
   docker-compose up --build

API
- POST /predict : JSON body or form-data CSV upload. Returns predicted warranty risk score and label.
- POST /train   : Upload CSV to retrain model (expects labeled data).

Data contract (CSV columns expected)
- factory_temp, factory_pressure, process_variation_index, field_failure_count, days_since_last_return, return_count, warranty_claim_flag
- warranty_claim_flag should be 0/1 for training data only.

License
This project is licensed under the MIT License. See LICENSE for details.

Contact
Developed by Jaswanthsai.
EOF

# LICENSE
cat > "$ROOT/LICENSE" <<'EOF'
MIT License

Copyright (c) 2026 Jaswanthsai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF

# .gitignore
cat > "$ROOT/.gitignore" <<'EOF'
# Python
__pycache__/
*.pyc
*.pyo
*.pyd
.venv/
env/
venv/
models/

# Node
node_modules/
build/

# Misc
.DS_Store
*.log
EOF

# CONTRIBUTING
cat > "$ROOT/CONTRIBUTING.md" <<'EOF'
Contributions welcome. Please open issues for bugs and feature requests. For code contributions, open a pull request with tests and a description of the change.
EOF

# Backend tree
mkdir -p "$ROOT/backend/app"
mkdir -p "$ROOT/backend/data"

cat > "$ROOT/backend/app/__init__.py" <<'EOF'
# package to make backend importable
EOF

cat > "$ROOT/backend/app/main.py" <<'EOF'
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
EOF

cat > "$ROOT/backend/app/model.py" <<'EOF'
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib
import os

MODEL_PATH = "models/model.joblib"
FEATURE_COLUMNS = [
    "factory_temp",
    "factory_pressure",
    "process_variation_index",
    "field_failure_count",
    "days_since_last_return",
    "return_count",
]

def _prepare(df: pd.DataFrame):
    df = df.copy()
    # Fill NA and coerce types
    for c in FEATURE_COLUMNS:
        if c not in df.columns:
            df[c] = 0
    X = df[FEATURE_COLUMNS].astype(float)
    return X

def predict_df(df: pd.DataFrame):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Train a model first using /train.")
    model = joblib.load(MODEL_PATH)
    X = _prepare(df)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    out = df.reset_index(drop=True).copy()
    out["warranty_risk_score"] = probs
    out["warranty_risk_flag"] = preds
    return out

def train_from_df(df: pd.DataFrame):
    df = df.dropna(subset=["warranty_claim_flag"])
    X = _prepare(df)
    y = df["warranty_claim_flag"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    joblib.dump(clf, MODEL_PATH)
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
EOF

cat > "$ROOT/backend/train.py" <<'EOF'
"""
Train a model on the example dataset and save to models/model.joblib
"""
import os
import pandas as pd
from app.model import train_from_df

os.makedirs("models", exist_ok=True)
df = pd.read_csv("data/sample_data.csv")
info = train_from_df(df)
print("Training complete:", info)
EOF

cat > "$ROOT/backend/data/sample_data.csv" <<'EOF'
factory_temp,factory_pressure,process_variation_index,field_failure_count,days_since_last_return,return_count,warranty_claim_flag
75.0,1.2,0.05,0,30,0,0
95.0,1.8,0.30,2,7,1,1
82.0,1.5,0.10,1,60,0,0
100.0,2.0,0.45,5,2,3,1
70.0,1.0,0.02,0,120,0,0
EOF

cat > "$ROOT/backend/requirements.txt" <<'EOF'
fastapi
uvicorn[standard]
pandas
scikit-learn
joblib
python-multipart
EOF

cat > "$ROOT/backend/Dockerfile" <<'EOF'
FROM python:3.11-slim
WORKDIR /app
COPY ./requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY . /app
RUN mkdir -p /app/models
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
EOF

# Frontend tree
mkdir -p "$ROOT/frontend/public"
mkdir -p "$ROOT/frontend/src"

cat > "$ROOT/frontend/package.json" <<'EOF'
{
  "name": "warranty-frontend",
  "version": "0.1.0",
  "private": true,
  "dependencies": {
    "react": "^18.0.0",
    "react-dom": "^18.0.0",
    "react-scripts": "5.0.1",
    "axios": "^1.0.0",
    "papaparse": "^5.3.2"
  },
  "scripts": {
    "start": "react-scripts start",
    "build": "react-scripts build"
  }
}
EOF

cat > "$ROOT/frontend/public/index.html" <<'EOF'
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>Warranty Risk Predictor</title>
  </head>
  <body>
    <div id="root"></div>
  </body>
</html>
EOF

cat > "$ROOT/frontend/src/index.js" <<'EOF'
import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
const container = document.getElementById("root");
const root = createRoot(container);
root.render(<App />);
EOF

cat > "$ROOT/frontend/src/api.js" <<'EOF'
import axios from "axios";

const API_BASE = process.env.REACT_APP_API_BASE || "http://localhost:8000";

export async function predictCsv(file) {
  const form = new FormData();
  form.append("file", file);
  const resp = await axios.post(`${API_BASE}/predict`, form, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return resp.data;
}

export async function predictRecord(record) {
  const resp = await axios.post(`${API_BASE}/predict`, record);
  return resp.data;
}
EOF

cat > "$ROOT/frontend/src/App.js" <<'EOF'
import React, { useState } from "react";
import { predictCsv } from "./api";
import Papa from "papaparse";

export default function App() {
  const [file, setFile] = useState(null);
  const [preds, setPreds] = useState([]);
  const [loading, setLoading] = useState(false);

  async function onUpload(e) {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    try {
      const data = await predictCsv(file);
      setPreds(data);
    } catch (err) {
      alert("Prediction failed: " + (err?.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ padding: 24 }}>
      <h1>Warranty Risk Predictor</h1>
      <form onSubmit={onUpload}>
        <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files[0])} />
        <button type="submit" disabled={loading}>Predict CSV</button>
      </form>

      <h2>Predictions</h2>
      {preds.length === 0 && <div>No predictions yet.</div>}
      {preds.length > 0 && (
        <table border="1" cellPadding="6">
          <thead>
            <tr>
              {Object.keys(preds[0]).map((h) => <th key={h}>{h}</th>)}
            </tr>
          </thead>
          <tbody>
            {preds.map((r, i) => (
              <tr key={i}>
                {Object.values(r).map((v, j) => <td key={j}>{String(v)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
EOF

cat > "$ROOT/frontend/Dockerfile" <<'EOF'
FROM node:18-alpine
WORKDIR /app
COPY package.json /app/package.json
RUN npm install --production
COPY . /app
EXPOSE 3000
CMD ["npm", "start"]
EOF

# docker-compose
cat > "$ROOT/docker-compose.yml" <<'EOF'
version: "3.8"
services:
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    volumes:
      - ./backend:/app
    environment:
      - PYTHONUNBUFFERED=1

  frontend:
    build: ./frontend
    ports:
      - "3000:3000"
    environment:
      - CHOKIDAR_USEPOLLING=true
EOF

# GitHub Actions
mkdir -p "$ROOT/.github/workflows"
cat > "$ROOT/.github/workflows/ci.yml" <<'EOF'
name: CI

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  backend-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: "3.11"
      - name: Install dependencies
        run: |
          cd backend
          python -m pip install --upgrade pip
          pip install -r requirements.txt
      - name: Run training (sanity)
        run: |
          cd backend
          python train.py
EOF

# Zip the repository
ZIPNAME="${ROOT}.zip"
rm -f "${ZIPNAME}"
zip -r "${ZIPNAME}" "$ROOT" >/dev/null

echo "Created ${ZIPNAME} in $(pwd)"
echo "Done."