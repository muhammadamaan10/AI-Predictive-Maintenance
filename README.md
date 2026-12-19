"# AI-Predictive-Maintenance" 
# AI Predictive Maintenance

A Streamlit application that uses an XGBoost model to estimate machine failure risk from operating conditions. The app presents predictions, maintenance recommendations, and historical results through an interactive dashboard.

## Features

- Machine failure prediction and probability
- Risk level and health score indicators
- Maintenance recommendations
- Dashboard and analytics charts
- SQLite-backed prediction history
- Downloadable prediction reports

## Input parameters

- Machine type (L, M, or H)
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

## Technology stack

- Python
- Streamlit
- XGBoost
- Pandas and NumPy
- Joblib
- SQLite

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/muhammadamaan10/AI-Predictive-Maintenance.git
cd AI-Predictive-Maintenance
```

### 2. Install dependencies

```bash
python -m pip install streamlit pandas numpy joblib scikit-learn xgboost
```

### 3. Check model files

The app requires the trained XGBoost model, prediction threshold, and feature names files in the locations configured in `app.py`. Ensure these files are available before running the app.

### 4. Run the application

From the directory containing `app.py`, run:

```bash
python -m streamlit run app/app.py
```

If `app.py` is inside the `app` folder, first run `cd app` (provided the model paths in the app are configured accordingly).

Open http://localhost:8501 in your browser if it does not open automatically.

## Usage

1. Enter the machine operating parameters in the sidebar.
2. Run a prediction.
3. Review the failure probability, risk level, health score, and recommendations.
4. Explore analytics and prediction history.
5. Download a prediction report when needed.

## Notes

Predictions are model estimates and should support, not replace, professional maintenance decisions. Keep private data, credentials, and local database files out of the repository.
