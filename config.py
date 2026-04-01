"""
Configuration settings for Carbon Footprint Prediction System
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models" / "saved"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Create directories if they don't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Model Parameters
RANDOM_SEED = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Random Forest Parameters
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1
}

# XGBoost Parameters
XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 8,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "n_jobs": -1
}

# LSTM Parameters
LSTM_PARAMS = {
    "units": 64,
    "dropout": 0.2,
    "epochs": 50,
    "batch_size": 32,
    "sequence_length": 10
}

# GRU Parameters
GRU_PARAMS = {
    "units": 64,
    "dropout": 0.2,
    "epochs": 50,
    "batch_size": 32,
    "sequence_length": 10
}

# Ensemble Weights (will be optimized during training)
ENSEMBLE_WEIGHTS = {
    "random_forest": 0.25,
    "xgboost": 0.35,
    "lstm": 0.20,
    "gru": 0.20
}

# Feature columns for prediction
FEATURE_COLUMNS = [
    "transportation_distance_km",
    "fuel_consumption_liters",
    "vehicle_type_encoded",
    "load_weight_kg",
    "energy_consumption_kwh",
    "production_output_units",
    "warehouse_energy_kwh",
    "renewable_energy_percent",
    "supply_chain_tier",
    "month",
    "quarter"
]

TARGET_COLUMN = "carbon_emissions_kg"

# Emission factors (kg CO2 per unit)
EMISSION_FACTORS = {
    "diesel_per_liter": 2.68,
    "petrol_per_liter": 2.31,
    "electricity_per_kwh": 0.42,
    "natural_gas_per_m3": 2.0
}
