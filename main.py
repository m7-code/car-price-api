from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# Load saved files
try:
    model = joblib.load("car_price_model_xgboost.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    print("✅ Models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    # Don't raise in production, log it instead
    model = None
    label_encoders = None
    feature_columns = None

app = FastAPI(
    title="Car Price Prediction API",
    description="ML-based car price prediction service",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Production mein specific domains add karein
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class CarInput(BaseModel):
    Brand: str
    Model: str
    Year: int
    Mileage: int
    Engine_Capacity: int
    Fuel_Type: str
    Transmission: str

    class Config:
        json_schema_extra = {
            "example": {
                "Brand": "Toyota",
                "Model": "Corolla",
                "Year": 2020,
                "Mileage": 15000,
                "Engine_Capacity": 1800,
                "Fuel_Type": "Petrol",
                "Transmission": "Automatic"
            }
        }

def preprocess_input(input_df, label_encoders, feature_columns):
    df = input_df.copy()
    
    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = [
                le.transform([v])[0] if v in le.classes_ else -1
                for v in df[col]
            ]
    
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    
    df = df[feature_columns]
    return df

@app.get("/")
def root():
    return {
        "message": "Car Price Prediction API",
        "status": "running",
        "version": "1.0.0",
        "model_loaded": model is not None,
        "endpoints": {
            "predict": "/predict (POST)",
            "health": "/health (GET)",
            "docs": "/docs"
        }
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "version": "1.0.0"
    }

@app.post("/predict")
def predict(car: CarInput):
    if model is None or label_encoders is None or feature_columns is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Service unavailable."
        )
    
    try:
        data = pd.DataFrame([car.dict()])
        processed = preprocess_input(data, label_encoders, feature_columns)
        prediction = model.predict(processed)
        
        return {
            "Predicted_Price": float(prediction[0]),
            "currency": "PKR",
            "input": car.dict()
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)