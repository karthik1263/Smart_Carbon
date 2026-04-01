import sys
import io

# Fix encoding for Windows (emoji support)
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from predict import CarbonFootprintPredictor

# Initialize predictor
predictor = CarbonFootprintPredictor()
predictor.load_models()

# Test prediction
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

print(f"\n{'='*60}")
print(f"CARBON EMISSIONS PREDICTION")
print(f"{'='*60}")
print(f"Predicted Emissions: {result['prediction']['carbon_emissions_kg']:.2f} kg CO2")

# Show top contributing factors from SHAP explanation
explanation = result.get('explanation', {})
positive_factors = explanation.get('top_positive_factors', [])
negative_factors = explanation.get('top_negative_factors', [])

if positive_factors:
    print(f"\nTop Emission Drivers:")
    for name, shap_val, feat_val in positive_factors[:5]:
        print(f"  ↑ {name}: SHAP={shap_val:.4f} (value={feat_val:.2f})")

if negative_factors:
    print(f"\nTop Emission Reducers:")
    for name, shap_val, feat_val in negative_factors[:5]:
        print(f"  ↓ {name}: SHAP={shap_val:.4f} (value={feat_val:.2f})")

print(f"\nQuick Tips:")
for tip in result.get('quick_tips', [])[:3]:
    print(f"  • {tip}")

print(f"\nRecommendations:")
for i, rec in enumerate(result.get('recommendations', [])[:3], 1):
    print(f"  {i}. {rec.get('title', 'N/A')} ({rec.get('impact', 'N/A')} impact)")

print(f"{'='*60}\n")
