# 🚕 TaxiFare — Taxi Trip Price Prediction

An end-to-end Machine Learning project that estimates taxi trip prices using **Polynomial Regression (Degree 2)**. The project includes data exploration, preprocessing, model training, evaluation, and an interactive Streamlit web application.

## ✨ Live App

> Add your deployed Streamlit app URL here after deployment.

## 📌 Project Overview

TaxiFare predicts an estimated trip price from trip details such as:

- Trip distance
- Trip duration
- Passenger count
- Time of day
- Day of week
- Traffic conditions
- Weather
- Base fare
- Per-kilometre rate
- Per-minute rate

The trained preprocessing and prediction steps are bundled into a single scikit-learn Pipeline so the same transformations are applied during training and inference.

## 🧠 Model & Workflow

**Model:** Polynomial Regression (PolynomialFeatures + LinearRegression)  
**Polynomial degree:** 2

### Workflow

1. Load and inspect the taxi trip dataset.
2. Explore distributions, relationships, and missing values.
3. Handle missing target values by removing rows without `Trip_Price`.
4. Impute missing numerical values using the median.
5. Impute missing categorical values using the most frequent category.
6. Encode categorical features:
   - One-hot encoding for `Time_of_Day`, `Day_of_Week`, and `Weather`.
   - Ordinal encoding for `Traffic_Conditions` (`Low < Medium < High`).
7. Generate degree-2 polynomial features.
8. Scale transformed features.
9. Train and evaluate the regression model.
10. Save the fitted pipeline and use it in the Streamlit app.

Preprocessing is fitted as part of the pipeline on the training data, helping avoid fitting preprocessing steps on the held-out test set.

## 📊 Model Performance

Results from the held-out test set:

| Metric | Score |
|---|---:|
| R² | **0.9140** |
| Adjusted R² | **0.8100** |
| MAE | **6.4848** |
| MSE | **201.0435** |

**Metric notes**
- **R²:** Proportion of target variance explained by the model.
- **Adjusted R²:** R² adjusted for the number of transformed predictors.
- **MAE:** Average absolute prediction error, in the target's units.
- **MSE:** Average squared prediction error, in squared target units.

These scores are from the current training script and split configuration. Your results may differ if the dataset or training configuration changes.

## 🗂️ Project Structure

```text
taxi-trip-pricing-deployment/
├── artifacts/
│   ├── taxi_price_pipeline.joblib
│   └── model_metadata.json
├── notebook/
│   ├── taxi_trip_pricing.ipynb
│   └── taxi_trip_pricing.csv
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib / Seaborn (for notebook visualisation)

## ⚠️ Disclaimer

This project is built for learning and demonstration purposes. Predictions are estimates based on patterns in the supplied dataset; they are not guaranteed real-world taxi fares.

## 👨‍💻 Author

**Meet Vansh**

- GitHub: [meet-vansh](https://github.com/meet-vansh)

---

If you find this project useful, feel free to ⭐ the repository.
