# Crop Recommendation System

An end-to-end Machine Learning solution that recommends optimal crops across **22 crop classes** from soil nutrient composition (`N, P, K, pH`) and environmental conditions (`temperature, humidity, rainfall`), exposed via a **Flask REST API** with prediction confidence percentages.

**Author:** Saurabh Shukla ([Portfolio](https://github.com/Mohit9758002243) · [LinkedIn](https://www.linkedin.com/in/saurabh-shukla-ab7a81137))

---

## Visual Overview & Feature Importance

![Random Forest Feature Importance](assets/feature_importance.svg)

---

## End-to-End ML Pipeline Architecture

```mermaid
flowchart LR
    A["Soil & Climate Inputs<br/>(N, P, K, Temp, Humidity, pH, Rainfall)"] --> B["Data Cleaning & EDA<br/>(Pandas, NumPy, Seaborn)"]
    B --> C["Stratified 5-Fold CV<br/>(LR, DT, GB, Random Forest)"]
    C --> D["Random Forest Model<br/>(96.1% Test Accuracy)"]
    D --> E["Joblib Serialization<br/>(crop_pipeline.joblib)"]
    E --> F["Flask REST API<br/>(POST /predict + Confidence %)"]
```

---

## Model Benchmarking & Results

| Model | Validation Strategy | Role / Outcome |
| :--- | :--- | :--- |
| Logistic Regression | Stratified 5-Fold CV | Linear baseline |
| Decision Tree | Stratified 5-Fold CV | Single-tree baseline |
| Gradient Boosting | Stratified 5-Fold CV | Boosted ensemble |
| **Random Forest** | **Stratified 5-Fold CV** | **Selected Model — 96.1% Test Accuracy** |

### Key Insights
- **Rainfall (`24.5%`)** and **Phosphorus (`15.4%`)** emerged as the top two predictive drivers, aligning directly with agronomic domain knowledge.
- The Flask API returns both the top recommended crop and the **prediction confidence percentage** (`predict_proba`).

---

## Repository Structure

```text
crop-recommendation-system/
├── assets/
│   └── feature_importance.svg
├── notebooks/
│   └── Crop_Recommendation_System.ipynb   # Full EDA, CV benchmarking & plots
├── src/
│   └── train_pipeline.py                  # Reproducible training & Joblib export
├── app.py                                 # Flask REST API (/health, /predict)
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Open Jupyter Notebook
jupyter notebook notebooks/Crop_Recommendation_System.ipynb

# Or train via CLI (pass --data path/to/Crop_recommendation.csv, or omit for synthetic demo)
python src/train_pipeline.py
python app.py
```

### Example API Request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"N": 90, "P": 42, "K": 43, "temperature": 20.8, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}'
```
