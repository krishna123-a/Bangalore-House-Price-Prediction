from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pathlib import Path
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Bangalore House Price Predictor",
    version="1.0.0"
)

# Serve CSS and JavaScript files
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

# Load trained ML model
MODEL_PATH = BASE_DIR / "models" / "best_house_price_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
if not isinstance(model.named_steps.get("regressor"), RandomForestRegressor):
    raise TypeError("The saved prediction model must use RandomForestRegressor.")


# Validate user input
class HouseInput(BaseModel):
    location: str = Field(min_length=1)
    bath: float = Field(gt=0)
    bhk: float = Field(gt=0)
    total_sqft_num: float = Field(gt=0)


# Extract locations from trained OneHotEncoder
def get_trained_locations():
    preprocessor = model.named_steps["preprocessor"]
    transformers = preprocessor.named_transformers_
    encoder = transformers.get("location")

    if encoder is None:
        encoder = transformers["cat"].named_steps["encoder"]

    return sorted(encoder.categories_[0].tolist())


# Homepage
@app.get("/")
def home():
    return FileResponse(BASE_DIR / "templates" / "index.html")


# Locations API
@app.get("/api/locations")
def get_locations():
    return {"locations": get_trained_locations()}


# House price prediction API
@app.post("/api/predict")
def predict_price(house: HouseInput):

    location = house.location.strip()

    if not location:
        raise HTTPException(
            status_code=400,
            detail="Please select a location."
        )

    if location not in get_trained_locations():
        raise HTTPException(
            status_code=400,
            detail="Please select a valid location."
        )

    input_data = pd.DataFrame([{
        "location": location,
        "bath": house.bath,
        "bhk": house.bhk,
        "total_sqft_num": house.total_sqft_num
    }])

    try:
        prediction = float(model.predict(input_data)[0])

        return {
            "predicted_price": round(prediction, 2),
            "model": "Random Forest Regressor",
            "location": location,
            "bhk": house.bhk,
            "bathrooms": house.bath,
            "total_sqft": house.total_sqft_num
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to predict price. Please try again."
        )