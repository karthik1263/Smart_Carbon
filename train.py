"""
Main Training Script for Carbon Footprint Prediction System

Orchestrates data generation, preprocessing, model training, and evaluation.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import warnings
import os

warnings.filterwarnings('ignore')

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, LSTM_PARAMS
from data.generate_synthetic_data import generate_logistics_data, generate_esg_scores
from data.preprocessing import DataPreprocessor
from models.random_forest_model import RandomForestModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel
from models.gru_model import GRUModel
from models.ensemble_model import EnsembleModel
from explainability.shap_analysis import SHAPAnalyzer, analyze_model


def main():
    """Run the complete training pipeline."""
    
    print("=" * 70)
    print("  Carbon Footprint Prediction System - Training Pipeline  ")
    print("=" * 70)
    
    # ========================================
    # Step 1: Generate Data
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 1: Data Generation")
    print("=" * 70)
    
    data_path = DATA_DIR / "logistics_emissions.csv"
    
    if data_path.exists():
        print(f"Loading existing data from {data_path}")
        df = pd.read_csv(data_path, parse_dates=['date'])
    else:
        print("Generating synthetic logistics data...")
        df = generate_logistics_data(n_records=10000)
        df.to_csv(data_path, index=False)
        print(f"Saved {len(df)} records to {data_path}")
        
        # Generate ESG scores
        esg_df = generate_esg_scores(df)
        esg_df.to_csv(DATA_DIR / "esg_scores.csv", index=False)
        print(f"Saved ESG scores to {DATA_DIR / 'esg_scores.csv'}")
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Target statistics:")
    print(f"  Mean emissions: {df['carbon_emissions_kg'].mean():.2f} kg CO2")
    print(f"  Std emissions:  {df['carbon_emissions_kg'].std():.2f} kg CO2")
    
    # ========================================
    # Step 2: Preprocessing
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 2: Data Preprocessing")
    print("=" * 70)
    
    preprocessor = DataPreprocessor()
    splits, processed_df = preprocessor.process_pipeline(df, fit=True)
    
    X_train = splits['X_train']
    y_train = splits['y_train']
    X_val = splits['X_val']
    y_val = splits['y_val']
    X_test = splits['X_test']
    y_test = splits['y_test']
    
    print(f"\nFeature names: {len(preprocessor.feature_columns)} features")
    
    # Create sequences for LSTM/GRU
    seq_length = LSTM_PARAMS['sequence_length']
    print(f"\nCreating sequences with length {seq_length} for time-series models...")
    
    X_train_seq, y_train_seq = preprocessor.create_sequences(X_train, y_train, seq_length)
    X_val_seq, y_val_seq = preprocessor.create_sequences(X_val, y_val, seq_length)
    X_test_seq, y_test_seq = preprocessor.create_sequences(X_test, y_test, seq_length)
    
    print(f"Sequence shapes: Train={X_train_seq.shape}, Val={X_val_seq.shape}, Test={X_test_seq.shape}")
    
    # Save preprocessor
    preprocessor.save()
    
    # ========================================
    # Step 3: Individual Model Training
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 3: Model Training")
    print("=" * 70)
    
    all_metrics = {}
    
    # Random Forest
    print("\n[1/4] Training Random Forest...")
    print("-" * 40)
    rf_model = RandomForestModel()
    rf_metrics = rf_model.train(X_train, y_train, X_val, y_val)
    rf_model.save()
    all_metrics['random_forest'] = rf_metrics
    
    # XGBoost
    print("\n[2/4] Training XGBoost...")
    print("-" * 40)
    xgb_model = XGBoostModel()
    xgb_metrics = xgb_model.train(X_train, y_train, X_val, y_val)
    xgb_model.save()
    all_metrics['xgboost'] = xgb_metrics
    
    # LSTM
    print("\n[3/4] Training LSTM...")
    print("-" * 40)
    lstm_model = LSTMModel()
    lstm_metrics = lstm_model.train(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
    lstm_model.save()
    all_metrics['lstm'] = lstm_metrics
    
    # GRU
    print("\n[4/4] Training GRU...")
    print("-" * 40)
    gru_model = GRUModel()
    gru_metrics = gru_model.train(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
    gru_model.save()
    all_metrics['gru'] = gru_metrics
    
    # ========================================
    # Step 4: Ensemble Training
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 4: Ensemble Model")
    print("=" * 70)
    
    ensemble = EnsembleModel()
    ensemble.rf_model = rf_model
    ensemble.xgb_model = xgb_model
    ensemble.lstm_model = lstm_model
    ensemble.gru_model = gru_model
    ensemble.is_fitted = True
    
    # Optimize weights
    ensemble._optimize_weights(X_val, y_val, X_val_seq, y_val_seq)
    
    # ========================================
    # Step 5: Evaluation
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 5: Model Evaluation")
    print("=" * 70)
    
    results = ensemble.evaluate(X_test, y_test, X_test_seq, y_test_seq)
    
    # Save ensemble
    ensemble.save()
    
    # ========================================
    # Step 6: SHAP Analysis
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 6: SHAP Explainability Analysis")
    print("=" * 70)
    
    # Use XGBoost for SHAP (best tree-based explainer support)
    print("\nComputing SHAP values using XGBoost model...")
    
    shap_analyzer = SHAPAnalyzer(xgb_model.model, preprocessor.feature_columns)
    shap_analyzer.create_explainer(X_train[:1000], 'tree')
    
    # Compute SHAP values on test set (sample for speed)
    sample_size = min(500, len(X_test))
    X_test_sample = X_test[:sample_size]
    shap_analyzer.compute_shap_values(X_test_sample)
    
    # Feature importance
    importance_df = shap_analyzer.get_feature_importance()
    print("\nTop 10 Features by SHAP Importance:")
    print(importance_df.head(10).to_string())
    
    # Identify hotspots
    y_test_pred = xgb_model.predict(X_test_sample)
    hotspot_df = shap_analyzer.identify_emission_hotspots(X_test_sample, y_test_pred)
    
    # ESG summary
    esg_summary = shap_analyzer.get_esg_summary(hotspot_df)
    print("\nESG Category Summary:")
    for category, data in esg_summary.items():
        print(f"  {category}: {data['feature_count']} features, avg ratio: {data['avg_hotspot_ratio']:.2f}")
    
    # Save plots
    try:
        shap_analyzer.plot_summary(X_test_sample, OUTPUTS_DIR / "shap_summary.png")
        shap_analyzer.plot_feature_importance(OUTPUTS_DIR / "feature_importance.png")
        print(f"\nSaved SHAP plots to {OUTPUTS_DIR}")
    except Exception as e:
        print(f"Warning: Could not save plots: {e}")
    
    # Save SHAP analysis
    shap_analyzer.save()
    
    # Save feature importance
    importance_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)
    hotspot_df.to_csv(OUTPUTS_DIR / "emission_hotspots.csv", index=False)
    
    # ========================================
    # Summary
    # ========================================
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - SUMMARY")
    print("=" * 70)
    
    print("\nModel Performance (Test Set):")
    print("-" * 50)
    print(f"{'Model':<20} {'RMSE':<12} {'MAE':<12} {'R²':<12}")
    print("-" * 50)
    for model_name, metrics in results.items():
        print(f"{model_name:<20} {metrics['test_rmse']:<12.4f} {metrics['test_mae']:<12.4f} {metrics['test_r2']:<12.4f}")
    
    print("\nEnsemble Weights:")
    for model_name, weight in ensemble.get_model_weights().items():
        print(f"  {model_name}: {weight:.3f}")
    
    print("\nSaved Artifacts:")
    print(f"  - Models: {MODELS_DIR}")
    print(f"  - Preprocessor: {MODELS_DIR / 'preprocessor.joblib'}")
    print(f"  - SHAP Analysis: {OUTPUTS_DIR}")
    print(f"  - Feature Importance: {OUTPUTS_DIR / 'feature_importance.csv'}")
    
    print("\n" + "=" * 70)
    print("  Training pipeline completed successfully!  ")
    print("=" * 70)
    
    return results, ensemble, shap_analyzer


if __name__ == "__main__":
    results, ensemble, shap_analyzer = main()
