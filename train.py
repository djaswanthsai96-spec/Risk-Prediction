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