from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# Load trained model
model = joblib.load("price_model.pkl")

# Input schema
class InputData(BaseModel):
    category: str
    rating: float
    stock: str
    discount: float

@app.get("/")
def home():
    return {"message": "Price Prediction API is running"}

@app.post("/predict")
def predict(data: InputData):

    # Convert input to DataFrame (VERY IMPORTANT)
    input_data = pd.DataFrame([{
        "category": data.category,
        "rating": data.rating,
        "stock": data.stock,
        "discount": data.discount
    }])

    # Prediction
    prediction = model.predict(input_data)

    return {
        "input": {
            "category": data.category,
            "rating": data.rating,
            "stock": data.stock,
            "discount": data.discount
        },
        "predicted_price": float(prediction[0])
    }