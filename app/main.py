import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI(title="Book Price Prediction API")

model = joblib.load("models/final_model_catboost.joblib")


FEATURES = [
    "rating",
    "numRatings",
    "pages",
    "likedPercent",
    "language",
    "publisher",
    "bookFormat",
    "title_length",
    "description_length",
    "author_count",
    "genres_count",
    "log_numRatings",
]


class BookFeatures(BaseModel):
    rating: float
    pages: int
    numRatings: int
    likedPercent: float
    title_length: int
    description_length: int
    author_count: int
    genres_count: int
    language: str
    bookFormat: str
    publisher: str


@app.get("/")
def root():
    return {"message": "Book price prediction API is running"}


@app.post("/predict")
def predict(book: BookFeatures):
    data = book.model_dump()
    data["log_numRatings"] = np.log1p(data["numRatings"])

    df = pd.DataFrame([data])
    df = df[FEATURES]

    prediction = model.predict(df)[0]

    return {"predicted_price": round(float(prediction), 2)}
