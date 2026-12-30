# Bangalore House Price Predictor

This app estimates Bangalore house prices with a tuned Random Forest regression
pipeline. The model uses location, bathrooms, BHK, and total square feet; model
prices are trained in lakhs and displayed by the website in Indian Rupees.

## Train the model

Install the packages in `requirements.txt`, then run:

```powershell
python src\train_model.py
```

The trainer uses randomized hyperparameter search with 3-fold cross-validation
and reports MAE, RMSE, and R2 on an untouched holdout split. It then retrains the
selected estimator on all available cleaned data and writes
`models/best_house_price_model.joblib`.

## Run the application

```powershell
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` in a browser. The prediction API is available at
`POST /api/predict`, and valid locations are listed at `GET /api/locations`.