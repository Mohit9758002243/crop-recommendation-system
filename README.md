# Crop Recommendation System

An end-to-end Machine Learning solution that recommends optimal crops based on soil nutrient composition and environmental conditions, exposed via a **Flask REST API** with prediction confidence percentages.

**Author:** Saurabh Shukla ([GitHub](https://github.com/Mohit9758002243))

---

## Problem Statement

Selecting an unsuitable crop for local soil and climatic conditions leads to lower yield and wasted agricultural inputs. This pipeline models **22 crop classes** across **7 agronomic parameters** to deliver data-driven crop recommendations.

## Input Features

| Feature | Description |
| :--- | :--- |
| `N` | Nitrogen ratio in soil |
| `P` | Phosphorus ratio in soil |
| `K` | Potassium ratio in soil |
| `temperature` | Ambient temperature (°C) |
| `humidity` | Relative humidity (%) |
| `ph` | Soil pH value |
| `rainfall` | Rainfall (mm) |

## Methodology & Verified Results

- **Models Benchmarked**: Logistic Regression, Decision Tree, Gradient Boosting, Random Forest
- **Validation**: Stratified 5-Fold Cross-Validation (`StratifiedKFold`)
- **Best Model**: Random Forest — **96.1% test accuracy** across 22 crop classes
- **Top Feature Importance Drivers**:
  - **Rainfall**: `24.5%`
  - **Phosphorus (`P`)**: `15.4%`
- **Deployment**: Automated Scikit-learn preprocessing + Random Forest serialized via `Joblib` and served through a Flask REST API (`/predict`) returning both the predicted crop and confidence percentage.

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train & benchmark models (pass --data path/to/Crop_recommendation.csv, or omit to run with synthetic demo data)
python src/train_pipeline.py

# Start Flask inference API
python app.py
```

### Example API Request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"N": 90, "P": 42, "K": 43, "temperature": 20.8, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}'
```
