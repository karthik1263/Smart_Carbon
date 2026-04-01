"""
Prediction API for Carbon Footprint System

Provides a simple API for making predictions and getting recommendations.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
from typing import Dict, List, Optional, Union
import json

from config import MODELS_DIR, OUTPUTS_DIR
from data.preprocessing import DataPreprocessor
from models.ensemble_model import EnsembleModel
from explainability.shap_analysis import SHAPAnalyzer
from recommendations.genai_engine import GenAIRecommendationEngine


class CarbonFootprintPredictor:
    """
    High-level API for carbon footprint prediction and optimization.
    
    Usage:
        predictor = CarbonFootprintPredictor()
        predictor.load_models()
        
        result = predictor.predict({
            'vehicle_type': 'Truck_Diesel',
            'transportation_distance_km': 500,
            'fuel_consumption_liters': 150,
            ...
        })
    """
    
    def __init__(self):
        """Initialize the predictor."""
        self.preprocessor: Optional[DataPreprocessor] = None
        self.ensemble: Optional[EnsembleModel] = None
        self.shap_analyzer: Optional[SHAPAnalyzer] = None
        self.recommendation_engine: Optional[GenAIRecommendationEngine] = None
        self.is_loaded = False
        
    def load_models(self):
        """Load all trained models and components."""
        print("Loading Carbon Footprint Prediction System...")
        
        # Load preprocessor
        self.preprocessor = DataPreprocessor()
        self.preprocessor.load()
        
        # Load ensemble
        self.ensemble = EnsembleModel()
        self.ensemble.load()
        
        # Load SHAP analyzer
        shap_path = OUTPUTS_DIR / "shap_analysis.joblib"
        if shap_path.exists():
            try:
                self.shap_analyzer = SHAPAnalyzer(
                    self.ensemble.xgb_model.model,
                    self.preprocessor.feature_columns
                )
                self.shap_analyzer.load()
                # Recreate explainer for prediction explanations
                try:
                    self.shap_analyzer.create_explainer(
                        np.zeros((1, len(self.preprocessor.feature_columns))), 'tree'
                    )
                except Exception as e:
                    print(f"Warning: Could not recreate SHAP explainer: {e}")
                    print("SHAP values from saved analysis are still available.")
            except Exception as e:
                print(f"Warning: Could not load SHAP analyzer: {e}")
                self.shap_analyzer = None
        
        # Initialize recommendation engine
        self.recommendation_engine = GenAIRecommendationEngine()
        
        self.is_loaded = True
        print("System loaded successfully!")
        
    def predict(self, parameters: Dict) -> Dict:
        """
        Make a carbon emission prediction with full analysis.
        
        Args:
            parameters: Dictionary with logistics parameters:
                - vehicle_type: str (e.g., 'Truck_Diesel', 'Van_Electric')
                - industry_sector: str (e.g., 'Manufacturing', 'E-Commerce')
                - transportation_distance_km: float
                - load_weight_kg: float
                - fuel_consumption_liters: float
                - energy_consumption_kwh: float
                - production_output_units: int
                - warehouse_energy_kwh: float
                - renewable_energy_percent: float
                - delivery_priority: int (1-3)
                - traffic_congestion_level: int (1-5)
                - route_efficiency_score: float (0-1)
                - temperature_sensitive: int (0 or 1)
                - month: int (1-12)
                - supply_chain_tier: int (1-4)
                
        Returns:
            Dictionary with prediction, explanation, and recommendations
        """
        if not self.is_loaded:
            raise ValueError("Models not loaded. Call load_models() first.")
        
        # Create DataFrame from parameters
        df = pd.DataFrame([parameters])
        
        # Add date column if not present
        if 'date' not in df.columns:
            df['date'] = pd.Timestamp.now()
        
        # Add time features if not present
        if 'year' not in df.columns:
            df['year'] = df['date'].dt.year if hasattr(df['date'].iloc[0], 'year') else 2024
        if 'month' not in df.columns:
            df['month'] = 1
        if 'quarter' not in df.columns:
            df['quarter'] = (df['month'] - 1) // 3 + 1
        if 'day_of_week' not in df.columns:
            df['day_of_week'] = 0
        if 'week_of_year' not in df.columns:
            df['week_of_year'] = 1
        
        # Set defaults for missing parameters
        defaults = {
            'supply_chain_tier': 2,
            'delivery_priority': 1,
            'traffic_congestion_level': 3,
            'route_efficiency_score': 0.8,
            'temperature_sensitive': 0,
            'production_output_units': 1000,
            'warehouse_energy_kwh': 100,
            'renewable_energy_percent': 20
        }
        
        for key, default_value in defaults.items():
            if key not in df.columns:
                df[key] = default_value
        
        # Engineer features
        df = self.preprocessor.engineer_features(df)
        
        # Encode categorical
        df = self.preprocessor.encode_categorical(df, fit=False)
        
        # Prepare features
        X, _ = self.preprocessor.prepare_features(df, fit=False)
        
        # Make prediction
        prediction_scaled = self.ensemble.predict(X, None)
        prediction = self.preprocessor.inverse_transform_target(prediction_scaled)[0]
        
        # Get SHAP explanation
        explanation = {}
        if self.shap_analyzer is not None and self.shap_analyzer.explainer is not None:
            try:
                explanation = self.shap_analyzer.explain_prediction(X[0])
                explanation['prediction'] = prediction
            except Exception as e:
                print(f"Warning: Could not generate SHAP explanation: {e}")
        
        # Get recommendations
        recommendations = []
        if self.recommendation_engine is not None:
            try:
                esg_summary = {}
                if self.shap_analyzer is not None and self.shap_analyzer.explainer is not None:
                    try:
                        esg_summary = self.shap_analyzer.get_esg_summary(
                            self.shap_analyzer.identify_emission_hotspots(
                                X, np.array([prediction_scaled[0]])
                            )
                        )
                    except Exception:
                        pass
                
                prediction_data = {
                    'emission_kg': prediction,
                    'parameters': parameters
                }
                
                recommendations = self.recommendation_engine.get_recommendations(
                    prediction_data, explanation, esg_summary
                )
            except Exception as e:
                print(f"Warning: Could not generate recommendations: {e}")
        
        # Get quick tips
        quick_tips = []
        if self.recommendation_engine is not None:
            quick_tips = self.recommendation_engine.get_quick_tips(parameters)
        
        return {
            'prediction': {
                'carbon_emissions_kg': round(prediction, 2),
                'carbon_emissions_tons': round(prediction / 1000, 4)
            },
            'explanation': explanation,
            'recommendations': recommendations,
            'quick_tips': quick_tips,
            'input_parameters': parameters
        }
    
    def batch_predict(self, data: Union[pd.DataFrame, List[Dict]]) -> pd.DataFrame:
        """
        Make predictions for multiple records.
        
        Args:
            data: DataFrame or list of dictionaries with parameters
            
        Returns:
            DataFrame with predictions
        """
        if isinstance(data, list):
            data = pd.DataFrame(data)
        
        results = []
        for idx, row in data.iterrows():
            result = self.predict(row.to_dict())
            results.append({
                'index': idx,
                'carbon_emissions_kg': result['prediction']['carbon_emissions_kg']
            })
        
        return pd.DataFrame(results)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from the model."""
        importance_path = OUTPUTS_DIR / "feature_importance.csv"
        if importance_path.exists():
            return pd.read_csv(importance_path)
        elif self.shap_analyzer is not None:
            return self.shap_analyzer.get_feature_importance()
        else:
            return self.ensemble.xgb_model.get_feature_importance(
                self.preprocessor.feature_columns
            )
    
    def generate_report(self, parameters: Dict) -> str:
        """
        Generate a full sustainability report for given parameters.
        
        Args:
            parameters: Logistics parameters
            
        Returns:
            Markdown formatted report
        """
        result = self.predict(parameters)
        
        prediction_data = {
            'emission_kg': result['prediction']['carbon_emissions_kg'],
            'parameters': parameters
        }
        
        esg_summary = {}
        if self.shap_analyzer is not None:
            try:
                # Get a small sample for ESG analysis
                df = pd.DataFrame([parameters])
                if 'date' not in df.columns:
                    df['date'] = pd.Timestamp.now()
                df = self.preprocessor.engineer_features(df)
                df = self.preprocessor.encode_categorical(df, fit=False)
                X, _ = self.preprocessor.prepare_features(df, fit=False)
                
                hotspots = self.shap_analyzer.identify_emission_hotspots(
                    X, np.array([result['prediction']['carbon_emissions_kg']])
                )
                esg_summary = self.shap_analyzer.get_esg_summary(hotspots)
            except:
                pass
        
        if self.recommendation_engine is not None:
            return self.recommendation_engine.generate_sustainability_report(
                prediction_data,
                result['recommendations'],
                esg_summary
            )
        else:
            return f"# Carbon Emission Report\n\nPredicted Emissions: {result['prediction']['carbon_emissions_kg']:.2f} kg CO2"


# Convenience function for quick predictions
def predict_emissions(parameters: Dict) -> Dict:
    """
    Quick function to predict emissions without explicit class instantiation.
    
    Args:
        parameters: Logistics parameters dictionary
        
    Returns:
        Prediction result dictionary
    """
    predictor = CarbonFootprintPredictor()
    predictor.load_models()
    return predictor.predict(parameters)


if __name__ == "__main__":
    # Example usage
    predictor = CarbonFootprintPredictor()
    predictor.load_models()
    
    # Sample prediction
    sample_params = {
        'vehicle_type': 'Truck_Diesel',
        'industry_sector': 'E-Commerce',
        'transportation_distance_km': 350,
        'load_weight_kg': 8000,
        'fuel_consumption_liters': 120,
        'energy_consumption_kwh': 250,
        'production_output_units': 5000,
        'warehouse_energy_kwh': 80,
        'renewable_energy_percent': 25,
        'delivery_priority': 2,
        'traffic_congestion_level': 3,
        'route_efficiency_score': 0.75,
        'temperature_sensitive': 0,
        'supply_chain_tier': 2,
        'month': 6
    }
    
    result = predictor.predict(sample_params)
    
    print("\n" + "=" * 50)
    print("PREDICTION RESULT")
    print("=" * 50)
    print(f"\nCarbon Emissions: {result['prediction']['carbon_emissions_kg']:.2f} kg CO2")
    print(f"                  ({result['prediction']['carbon_emissions_tons']:.4f} tons CO2)")
    
    print("\nQuick Tips:")
    for tip in result['quick_tips']:
        print(f"  {tip}")
    
    print("\nTop Recommendations:")
    for i, rec in enumerate(result['recommendations'][:3], 1):
        print(f"  {i}. {rec['title']} ({rec['impact']} impact)")
