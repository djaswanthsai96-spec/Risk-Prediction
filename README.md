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