"""
Debug script to identify the issue
"""
import traceback
from predict import CarbonFootprintPredictor

try:
    predictor = CarbonFootprintPredictor()
    predictor.load_models()
    
    sample_params = {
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
    }
    
    result = predictor.predict(sample_params)
    print("SUCCESS!")
    print(f"Emissions: {result['prediction']['carbon_emissions_kg']:.2f} kg CO2")
    
except Exception as e:
    print("ERROR OCCURRED:")
    print(traceback.format_exc())
