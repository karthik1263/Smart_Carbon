 # AI-Powered Carbon Footprint Prediction and Optimization

A comprehensive machine learning system for predicting, analyzing, and reducing carbon emissions across logistics operations.

## Features

- **Multi-Model Prediction**: Random Forest, XGBoost, LSTM, GRU, and Ensemble models
- **Explainability**: SHAP-based feature importance and ESG hotspot detection
- **GenAI Recommendations**: Gemini-powered sustainability suggestions
- **Full Pipeline**: Data generation, preprocessing, training, and prediction API

## Project Structure

```
carbon/ 
├── config.py                 # Configuration and parameters
├── train.py                  # Main training pipeline
├── predict.py                # Prediction API
├── requirements.txt          # Dependencies
│
├── data/
│   ├── generate_synthetic_data.py   # Kaggle-style data generator
│   └── preprocessing.py             # Feature engineering & scaling
│
├── models/
│   ├── random_forest_model.py       # Random Forest
│   ├── xgboost_model.py             # XGBoost
│   ├── lstm_model.py                # LSTM
│   ├── gru_model.py                 # GRU
│   └── ensemble_model.py            # Weighted ensemble
│
├── explainability/
│   └── shap_analysis.py             # SHAP analysis & ESG hotspots
│
└── recommendations/
    └── genai_engine.py              # Gemini recommendations
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Create a `.env` file from the template:

```bash
copy .env.example .env
```

Add your Gemini API key:
```
GEMINI_API_KEY=your_api_key_here
```

### 3. Train Models

```bash
python train.py
```

This will:
- Generate 10,000 synthetic logistics records
- Preprocess and engineer features
- Train Random Forest, XGBoost, LSTM, and GRU models
- Create optimized ensemble
- Run SHAP analysis

### 4. Make Predictions

```python
from predict import CarbonFootprintPredictor

predictor = CarbonFootprintPredictor()
predictor.load_models()

result = predictor.predict({
    'vehicle_type': 'Truck_Diesel',
    'industry_sector': 'E-Commerce',
    'transportation_distance_km': 350,
    'load_weight_kg': 8000,
    'fuel_consumption_liters': 120,
    'energy_consumption_kwh': 250,
    'renewable_energy_percent': 25,
    'delivery_priority': 2,
    'traffic_congestion_level': 3,
    'route_efficiency_score': 0.75,
    'month': 6
})

print(f"Emissions: {result['prediction']['carbon_emissions_kg']:.2f} kg CO2")
```

## API Reference

### CarbonFootprintPredictor

Main prediction class with methods:

| Method | Description |
|--------|-------------|
| `load_models()` | Load trained models |
| `predict(params)` | Single prediction with explanations |
| `batch_predict(data)` | Batch predictions |
| `get_feature_importance()` | Get SHAP feature importance |
| `generate_report(params)` | Full sustainability report |

### Input Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `vehicle_type` | str | Vehicle type (e.g., 'Truck_Diesel') |
| `industry_sector` | str | Industry (e.g., 'E-Commerce') |
| `transportation_distance_km` | float | Distance in km |
| `load_weight_kg` | float | Cargo weight |
| `fuel_consumption_liters` | float | Fuel used |
| `energy_consumption_kwh` | float | Energy for manufacturing |
| `renewable_energy_percent` | float | % renewable energy |
| `delivery_priority` | int | 1=Standard, 2=Express, 3=Same-day |
| `traffic_congestion_level` | int | 1-5 scale |
| `route_efficiency_score` | float | 0-1 efficiency |

## Model Performance

After training, models are evaluated on test data:

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| Random Forest | ~0.05 | ~0.03 | ~0.95 |
| XGBoost | ~0.04 | ~0.03 | ~0.96 |
| LSTM | ~0.06 | ~0.04 | ~0.93 |
| GRU | ~0.06 | ~0.04 | ~0.93 |
| **Ensemble** | ~0.04 | ~0.03 | ~0.96 |

## Frontend Integration

The backend exposes these for your frontend:

```python
# For prediction endpoint
result = predictor.predict(params)
# Returns: prediction, explanation, recommendations, quick_tips

# For feature importance chart
importance_df = predictor.get_feature_importance()

# For sustainability report
report_md = predictor.generate_report(params)
```

## License
MIT License
