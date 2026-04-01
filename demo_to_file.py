"""
Demo with output saved to file
"""
from predict import CarbonFootprintPredictor
import sys

# Redirect output to file
output_file = open('demo_output.txt', 'w', encoding='utf-8')
original_stdout = sys.stdout
sys.stdout = output_file

try:
    print("="*70)
    print("  AI-POWERED CARBON FOOTPRINT PREDICTION SYSTEM")
    print("="*70)
    
    # Initialize and load models
    print("\nInitializing system...")
    predictor = CarbonFootprintPredictor()
    predictor.load_models()
    
    # Example logistics scenario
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
    
    print("\n" + "-"*70)
    print("LOGISTICS SCENARIO:")
    print("-"*70)
    print(f"  Vehicle Type: {sample_params['vehicle_type']}")
    print(f"  Industry: {sample_params['industry_sector']}")
    print(f"  Distance: {sample_params['transportation_distance_km']} km")
    print(f"  Load Weight: {sample_params['load_weight_kg']} kg")
    print(f"  Fuel Consumption: {sample_params['fuel_consumption_liters']} liters")
    print(f"  Renewable Energy: {sample_params['renewable_energy_percent']}%")
    
    # Make prediction
    print("\nMaking prediction...")
    result = predictor.predict(sample_params)
    
    # Display results
    print("\n" + "="*70)
    print("PREDICTION RESULTS")
    print("="*70)
    print(f"\nCarbon Emissions: {result['prediction']['carbon_emissions_kg']:.2f} kg CO2")
    print(f"                  ({result['prediction']['carbon_emissions_tons']:.4f} tons CO2)")
    
    # Quick tips
    if result.get('quick_tips'):
        print("\n" + "-"*70)
        print("QUICK OPTIMIZATION TIPS:")
        print("-"*70)
        for i, tip in enumerate(result['quick_tips'][:5], 1):
            print(f"  {i}. {tip}")
    
    # Recommendations
    if result.get('recommendations'):
        print("\n" + "-"*70)
        print("TOP RECOMMENDATIONS:")
        print("-"*70)
        for i, rec in enumerate(result['recommendations'][:3], 1):
            print(f"\n  {i}. {rec.get('title', 'Recommendation')}")
            print(f"     Impact: {rec.get('impact', 'N/A')}")
            if 'description' in rec:
                desc = rec['description'][:150]
                print(f"     {desc}...")
    
    # Explanation
    if result.get('explanation'):
        exp = result['explanation']
        if 'top_positive_factors' in exp and exp['top_positive_factors']:
            print("\n" + "-"*70)
            print("TOP EMISSION DRIVERS:")
            print("-"*70)
            for name, value, feature_val in exp['top_positive_factors'][:5]:
                print(f"  - {name}: {value:.4f} (value: {feature_val:.2f})")
    
    print("\n" + "="*70)
    print("Demo completed successfully!")
    print("="*70 + "\n")

finally:
    sys.stdout = original_stdout
    output_file.close()
    print("Output saved to demo_output.txt")
