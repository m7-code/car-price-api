# Car Price Prediction API

ML-based API for predicting car prices using XGBoost model.

## Features
- FastAPI backend
- XGBoost ML model
- RESTful API
- Automatic documentation

## Installation
```bash
pip install -r requirements.txt
```

## Run Locally
```bash
uvicorn main:app --reload --port 8001
```




## API Endpoints

### POST /predict
Predict car price

**Request Body:**
```json
{
  "Brand": "Toyota",
  "Model": "Corolla",
  "Year": 2020,
  "Mileage": 15000,
  "Engine_Capacity": 1800,
  "Fuel_Type": "Petrol",
  "Transmission": "Automatic"
}
```

**Response:**
```json
{
  "Predicted_Price": 2500000.0,
  "currency": "PKR"
}
```
