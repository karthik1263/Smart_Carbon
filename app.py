"""
Carbon Footprint Prediction - Web Application
A beautiful, interactive frontend for the AI-powered carbon footprint prediction system
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from predict import CarbonFootprintPredictor
import time

# Page configuration
st.set_page_config(
    page_title="Carbon Footprint Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(120deg, #2ecc71, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
   .tip-box {
    background-color: #e8f5e9;
    padding: 1rem;
    border-radius: 8px;
    border-left: 4px solid #4caf50;
    margin: 0.5rem 0;
    color: black;   /* Added this line */
    font-weight: 500;
}
    .stButton>button {
        width: 100%;
        background: linear-gradient(120deg, #2ecc71, #3498db);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.75rem;
        border-radius: 8px;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        background: linear-gradient(120deg, #27ae60, #2980b9);
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    with st.spinner('🔄 Loading AI models...'):
        st.session_state.predictor = CarbonFootprintPredictor()
        st.session_state.predictor.load_models()
    st.success('✅ Models loaded successfully!')

# Header
st.markdown('<h1 class="main-header">🌍 Smart Carbon Footprint Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Predict, Analyze, and Optimize Your Logistics Carbon Emissions</p>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar - Input Parameters
st.sidebar.header("📋 Logistics Parameters")
st.sidebar.markdown("Configure your logistics scenario below:")

# Vehicle and Industry
vehicle_type = st.sidebar.selectbox(
    "🚛 Vehicle Type",
    ["Truck_Diesel", "Truck_Electric", "Van_Diesel", "Van_Electric", "Ship_Diesel", "Train_Electric"],
    help="Select the type of vehicle used for transportation"
)

industry_sector = st.sidebar.selectbox(
    "🏭 Industry Sector",
    ["E-Commerce", "Manufacturing", "Retail", "Automotive", "Food & Beverage", "Pharmaceuticals"],
    help="Select your industry sector"
)

st.sidebar.markdown("---")
st.sidebar.subheader("📏 Distance & Load")

# Distance and Load
transportation_distance_km = st.sidebar.slider(
    "Distance (km)",
    min_value=10,
    max_value=5000,
    value=350,
    step=10,
    help="Transportation distance in kilometers"
)

load_weight_kg = st.sidebar.slider(
    "Load Weight (kg)",
    min_value=100,
    max_value=20000,
    value=8000,
    step=100,
    help="Cargo weight in kilograms"
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚡ Energy & Fuel")

# Fuel and Energy
fuel_consumption_liters = st.sidebar.slider(
    "Fuel Consumption (liters)",
    min_value=10,
    max_value=500,
    value=120,
    step=5,
    help="Fuel consumption in liters"
)

energy_consumption_kwh = st.sidebar.slider(
    "Energy Consumption (kWh)",
    min_value=50,
    max_value=1000,
    value=250,
    step=10,
    help="Energy consumption for manufacturing/warehousing"
)

renewable_energy_percent = st.sidebar.slider(
    "Renewable Energy (%)",
    min_value=0,
    max_value=100,
    value=25,
    step=5,
    help="Percentage of renewable energy used"
)

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Operations")

# Production and Warehouse
production_output_units = st.sidebar.number_input(
    "Production Output (units)",
    min_value=100,
    max_value=50000,
    value=5000,
    step=100,
    help="Number of units produced"
)

warehouse_energy_kwh = st.sidebar.slider(
    "Warehouse Energy (kWh)",
    min_value=10,
    max_value=500,
    value=80,
    step=5,
    help="Warehouse energy consumption"
)

# Delivery and Route
delivery_priority = st.sidebar.select_slider(
    "Delivery Priority",
    options=[1, 2, 3],
    value=2,
    format_func=lambda x: {1: "Standard", 2: "Express", 3: "Same-day"}[x],
    help="Delivery urgency level"
)

traffic_congestion_level = st.sidebar.select_slider(
    "Traffic Congestion",
    options=[1, 2, 3, 4, 5],
    value=3,
    format_func=lambda x: {1: "Very Low", 2: "Low", 3: "Medium", 4: "High", 5: "Very High"}[x],
    help="Expected traffic congestion level"
)

route_efficiency_score = st.sidebar.slider(
    "Route Efficiency",
    min_value=0.0,
    max_value=1.0,
    value=0.75,
    step=0.05,
    help="Route optimization score (0-1)"
)

# Additional parameters
col1, col2 = st.sidebar.columns(2)
with col1:
    temperature_sensitive = st.checkbox("Temperature Sensitive", value=False)
with col2:
    supply_chain_tier = st.selectbox("Supply Chain Tier", [1, 2, 3, 4], index=1)

month = st.sidebar.slider("Month", min_value=1, max_value=12, value=6)

# Predict button
st.sidebar.markdown("---")
predict_button = st.sidebar.button("🚀 Predict Carbon Footprint", type="primary")

# Main content
if predict_button:
    # Prepare parameters
    params = {
        'vehicle_type': vehicle_type,
        'industry_sector': industry_sector,
        'transportation_distance_km': transportation_distance_km,
        'load_weight_kg': load_weight_kg,
        'fuel_consumption_liters': fuel_consumption_liters,
        'energy_consumption_kwh': energy_consumption_kwh,
        'production_output_units': production_output_units,
        'warehouse_energy_kwh': warehouse_energy_kwh,
        'renewable_energy_percent': renewable_energy_percent,
        'delivery_priority': delivery_priority,
        'traffic_congestion_level': traffic_congestion_level,
        'route_efficiency_score': route_efficiency_score,
        'temperature_sensitive': 1 if temperature_sensitive else 0,
        'supply_chain_tier': supply_chain_tier,
        'month': month
    }
    
    # Make prediction with progress
    with st.spinner('🔮 Analyzing your logistics scenario...'):
        progress_bar = st.progress(0)
        for i in range(100):
            time.sleep(0.01)
            progress_bar.progress(i + 1)
        
        result = st.session_state.predictor.predict(params)
        progress_bar.empty()
    
    # Display results
    st.success('✅ Prediction Complete!')
    
    # Main metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>🌍 Carbon Emissions</h3>
            <h1>{result['prediction']['carbon_emissions_kg']:.2f}</h1>
            <p>kg CO₂</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
            <h3>📊 In Tons</h3>
            <h1>{result['prediction']['carbon_emissions_tons']:.4f}</h1>
            <p>tons CO₂</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        # Calculate emissions per km
        emissions_per_km = result['prediction']['carbon_emissions_kg'] / transportation_distance_km
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <h3>📏 Per Kilometer</h3>
            <h1>{emissions_per_km:.2f}</h1>
            <p>kg CO₂/km</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Two column layout for details
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        # Top Emission Drivers
        st.subheader("📈 Top Emission Drivers")
        if result.get('explanation') and 'top_positive_factors' in result['explanation']:
            factors = result['explanation']['top_positive_factors'][:5]
            if factors:
                factor_names = [f[0] for f in factors]
                factor_values = [abs(f[1]) for f in factors]
                
                fig = go.Figure(go.Bar(
                    x=factor_values,
                    y=factor_names,
                    orientation='h',
                    marker=dict(
                        color=factor_values,
                        colorscale='Reds',
                        showscale=False
                    )
                ))
                fig.update_layout(
                    title="SHAP Feature Importance",
                    xaxis_title="Impact Score",
                    yaxis_title="Feature",
                    height=300,
                    margin=dict(l=0, r=0, t=40, b=0)
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Quick Tips
        st.subheader("💡 Quick Optimization Tips")
        if result.get('quick_tips'):
            for tip in result['quick_tips'][:5]:
                st.markdown(f'<div class="tip-box">✓ {tip}</div>', unsafe_allow_html=True)
    
    with col_right:
        # Recommendations
        st.subheader("🎯 Top Recommendations")
        if result.get('recommendations'):
            for i, rec in enumerate(result['recommendations'][:3], 1):
                with st.expander(f"**{i}. {rec.get('title', 'Recommendation')}**", expanded=(i==1)):
                    st.markdown(f"**Impact:** {rec.get('impact', 'N/A')}")
                    if 'description' in rec:
                        st.write(rec['description'])
        else:
            st.info("No specific recommendations available at this time.")
        
        # Comparison Chart
        st.subheader("📊 Emission Comparison")
        
        # Create comparison data
        current_emission = result['prediction']['carbon_emissions_kg']
        optimized_emission = current_emission * 0.7  # Assume 30% reduction possible
        industry_avg = current_emission * 1.2  # Assume 20% above average
        
        comparison_data = pd.DataFrame({
            'Scenario': ['Your Logistics', 'Optimized', 'Industry Avg'],
            'Emissions (kg CO₂)': [current_emission, optimized_emission, industry_avg],
            'Color': ['#e74c3c', '#2ecc71', '#95a5a6']
        })
        
        fig = go.Figure(go.Bar(
            x=comparison_data['Scenario'],
            y=comparison_data['Emissions (kg CO₂)'],
            marker=dict(color=comparison_data['Color']),
            text=comparison_data['Emissions (kg CO₂)'].round(2),
            textposition='auto'
        ))
        fig.update_layout(
            title="Emission Scenarios",
            yaxis_title="kg CO₂",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Input Summary
    with st.expander("📋 View Input Parameters"):
        param_df = pd.DataFrame([params]).T
        param_df.columns = ['Value']
        st.dataframe(param_df, use_container_width=True)

else:
    # Welcome screen
    st.info("👈 Configure your logistics parameters in the sidebar and click **Predict** to get started!")
    
    # Feature highlights
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🤖 AI-Powered
        - 5 ML models ensemble
        - Random Forest, XGBoost, LSTM, GRU
        - High accuracy predictions
        """)
    
    with col2:
        st.markdown("""
        ### 🔍 Explainable
        - SHAP analysis
        - Feature importance
        - ESG hotspot detection
        """)
    
    with col3:
        st.markdown("""
        ### 💡 Actionable
        - Gemini AI recommendations
        - Optimization tips
        - Sustainability insights
        """)
    
    st.markdown("---")
    
    # Sample visualization
    st.subheader("📊 Sample Analysis")
    
    # Load feature importance if available
    try:
        importance_df = st.session_state.predictor.get_feature_importance()
        if importance_df is not None and not importance_df.empty:
            top_features = importance_df.head(10)
            
            fig = px.bar(
                top_features,
                x='importance',
                y='feature',
                orientation='h',
                title='Top 10 Most Important Features',
                color='importance',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    except:
        st.info("Run a prediction to see feature importance analysis")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>🌱 Built with AI for a Sustainable Future | Powered by Random Forest, XGBoost, LSTM, GRU & Gemini AI</p>
</div>
""", unsafe_allow_html=True)
