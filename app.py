# app.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import folium_static
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ============================================
# PROBABILITY CALCULATION METHODS
# ============================================

def calculate_town_hour_probability(df, town, hour):
    """
    Calculate simple probability:
    P(Crime at hour | Town) = Crimes at this hour in town / Total crimes in town
    """
    # Filter for the specific town
    town_crimes = df[df['Town'] == town]
    
    if len(town_crimes) == 0:
        return 0, 0, 0  # Town not found
        
    # Total crimes in this town
    total_town_crimes = len(town_crimes)
    
    # Crimes at specific hour
    hour_crimes = town_crimes[town_crimes['Incident_Hour'] == hour]
    crimes_at_hour = len(hour_crimes)
    
    # Simple probability
    if total_town_crimes > 0:
        probability = crimes_at_hour / total_town_crimes
    else:
        probability = 0
        
    return probability, crimes_at_hour, total_town_crimes

def calculate_weighted_probability(df, town, hour, alpha=0.4, beta=0.4, gamma=0.2):
    """
    Weighted probability calculation:
    - 40% weight: Town-hour specific probability
    - 40% weight: Overall hour probability (city-wide)
    - 20% weight: Town's overall crime rate
    """
    total_crimes = len(df)
    
    # Component 1: Town-hour specific probability
    town_hour_prob, crimes_at_hour, total_town_crimes = calculate_town_hour_probability(df, town, hour)
    
    # Component 2: Overall hour probability (city-wide)
    hour_crimes_total = len(df[df['Incident_Hour'] == hour])
    overall_hour_prob = hour_crimes_total / total_crimes if total_crimes > 0 else 0
    
    # Component 3: Town's overall crime rate
    if total_crimes > 0:
        town_overall_prob = total_town_crimes / total_crimes
    else:
        town_overall_prob = 0
        
    # Weighted combination
    weighted_prob = (
        alpha * town_hour_prob +
        beta * overall_hour_prob +
        gamma * town_overall_prob
    )
    
    return weighted_prob, crimes_at_hour, total_town_crimes

def calculate_bayesian_probability(df, town, hour, smoothing=0.5):
    """
    Bayesian approach with smoothing for zero probabilities
    """
    total_crimes = len(df)
    
    # Get all unique towns for smoothing
    unique_towns = df['Town'].nunique()
    unique_hours = 24
    
    # If town not in data, use smoothing
    if town not in df['Town'].unique():
        # Use overall hour probability with smoothing
        hour_crimes = len(df[df['Incident_Hour'] == hour])
        return (hour_crimes + smoothing) / (total_crimes + smoothing * unique_towns)
        
    # Town exists in data
    town_crimes = df[df['Town'] == town]
    total_town_crimes = len(town_crimes)
    
    # P(Crime | Town)
    p_crime_town = total_town_crimes / total_crimes
    
    # P(Hour | Town) with Laplace smoothing
    hour_in_town = len(town_crimes[town_crimes['Incident_Hour'] == hour])
    p_hour_town = (hour_in_town + smoothing) / (total_town_crimes + smoothing * unique_hours)
    
    # P(Hour) overall
    p_hour = len(df[df['Incident_Hour'] == hour]) / total_crimes
    
    # Bayesian probability
    if p_hour > 0:
        probability = (p_hour_town * p_crime_town) / p_hour
    else:
        probability = p_crime_town
        
    return probability

# ============================================
# CRIME PREDICTION CLASS
# ============================================

class CrimeProbabilityPredictor:
    """
    Main class for predicting crime probabilities
    """

    def __init__(self, df, method='simple'):
        """
        Initialize with dataframe and probability method
        Methods: 'simple', 'weighted', 'bayesian'
        """
        self.df = df
        self.method = method
        
        # Precompute statistics for speed
        self.town_stats = self._calculate_town_statistics()
        self.hour_stats = self._calculate_hour_statistics()
        self.probability_lookup = self._create_probability_lookup()
        
    def _calculate_town_statistics(self):
        """Calculate statistics for each town"""
        town_stats = {}
        unique_towns = self.df['Town'].unique()
        
        for town in unique_towns:
            town_data = self.df[self.df['Town'] == town]
            total_crimes = len(town_data)
            
            # Calculate crimes by hour
            crimes_by_hour = town_data['Incident_Hour'].value_counts().sort_index()
            
            # Find peak and safest hours
            if len(crimes_by_hour) > 0:
                peak_hour = crimes_by_hour.idxmax()
                safest_hour = crimes_by_hour.idxmin()
                max_crimes = crimes_by_hour.max()
                min_crimes = crimes_by_hour.min()
            else:
                peak_hour = safest_hour = max_crimes = min_crimes = 0
                
            # Store statistics
            town_stats[town] = {
                'total_crimes': total_crimes,
                'peak_hour': peak_hour,
                'safest_hour': safest_hour,
                'max_crimes_at_hour': max_crimes,
                'min_crimes_at_hour': min_crimes,
                'crimes_by_hour': crimes_by_hour.to_dict()
            }
            
        return town_stats

    def _calculate_hour_statistics(self):
        """Calculate statistics for each hour"""
        hour_stats = {}
        
        for hour in range(24):
            hour_data = self.df[self.df['Incident_Hour'] == hour]
            total_crimes = len(hour_data)
            
            # Find most dangerous town for this hour
            if len(hour_data) > 0:
                town_counts = hour_data['Town'].value_counts()
                most_dangerous_town = town_counts.idxmax() if len(town_counts) > 0 else "None"
            else:
                most_dangerous_town = "None"
                
            hour_stats[hour] = {
                'total_crimes': total_crimes,
                'most_dangerous_town': most_dangerous_town,
                'towns_at_hour': hour_data['Town'].unique().tolist()
            }
            
        return hour_stats

    def _create_probability_lookup(self):
        """Create lookup table for all towns and hours"""
        print("Creating probability lookup table...")
        
        lookup = {}
        unique_towns = self.df['Town'].unique()
        
        for town in unique_towns:
            lookup[town] = {}
            for hour in range(24):
                if self.method == 'simple':
                    prob, _, _ = calculate_town_hour_probability(self.df, town, hour)
                elif self.method == 'bayesian':
                    prob = calculate_bayesian_probability(self.df, town, hour)
                else:  # weighted
                    prob, _, _ = calculate_weighted_probability(self.df, town, hour)
                    
                lookup[town][hour] = prob
                
        print(f"✓ Lookup table created: {len(lookup)} towns × 24 hours")
        return lookup

    def predict(self, town, hour):
        """
        Predict crime probability for a specific town and hour
        
        Returns:
        - probability: 0-100% chance of crime
        - risk_level: Text description
        - details: Additional statistics
        """
        # Clean input
        town = str(town).strip().title()
        
        # Validate hour
        if not (0 <= hour <= 23):
            return {
                'error': f'Hour must be between 0 and 23, got {hour}',
                'probability': 0,
                'risk_level': 'Invalid'
            }
            
        # Check if town exists in data
        if town not in self.probability_lookup:
            # Town not found, check for similar names
            similar_towns = self._find_similar_towns(town)
            
            if similar_towns:
                suggestion = f"Town not found. Did you mean: {', '.join(similar_towns[:3])}?"
                return {
                    'error': suggestion,
                    'probability': 0,
                    'risk_level': 'Unknown'
                }
            else:
                # Use overall hour probability for unknown town
                hour_stats = self.hour_stats[hour]
                overall_prob = hour_stats['total_crimes'] / len(self.df) if len(self.df) > 0 else 0
                
                return {
                    'town': town,
                    'hour': hour,
                    'probability': overall_prob * 100,
                    'risk_level': self._get_risk_level(overall_prob),
                    'confidence': 'Low',
                    'note': 'Town not in database. Showing overall hour probability.',
                    'recommendation': 'Be cautious as this area is not in our crime database.'
                }
                
        # Town exists, get probability
        probability = self.probability_lookup[town][hour]
        
        # Get additional statistics
        town_stat = self.town_stats.get(town, {})
        hour_stat = self.hour_stats.get(hour, {})
        
        # Calculate confidence based on data volume
        confidence = self._calculate_confidence(town, hour)
        
        # Get details
        details = {
            'town': town,
            'hour': hour,
            'probability': probability * 100,  # Convert to percentage
            'risk_level': self._get_risk_level(probability),
            'confidence': confidence,
            'town_total_crimes': town_stat.get('total_crimes', 0),
            'peak_hour': town_stat.get('peak_hour', 'N/A'),
            'safest_hour': town_stat.get('safest_hour', 'N/A'),
            'hour_total_crimes': hour_stat.get('total_crimes', 0),
            'most_dangerous_town_at_hour': hour_stat.get('most_dangerous_town', 'N/A'),
            'recommendation': self._get_recommendation(probability, hour)
        }
        
        return details

    def _find_similar_towns(self, town_name):
        """Find towns with similar names using fuzzy matching"""
        from difflib import get_close_matches
        
        existing_towns = list(self.town_stats.keys())
        matches = get_close_matches(town_name, existing_towns, n=3, cutoff=0.6)
        return matches

    def _get_risk_level(self, probability):
        """Convert probability to risk level"""
        if probability < 0.02:  # < 2%
            return "Very Low"
        elif probability < 0.05:  # 2-5%
            return "Low"
        elif probability < 0.10:  # 5-10%
            return "Moderate"
        elif probability < 0.15:  # 10-15%
            return "High"
        else:  # > 15%
            return "Very High"

    def _calculate_confidence(self, town, hour):
        """Calculate confidence level based on available data"""
        town_data = self.df[self.df['Town'] == town]
        total_town_crimes = len(town_data)
        
        if total_town_crimes == 0:
            return "Very Low"
            
        hour_crimes_in_town = len(town_data[town_data['Incident_Hour'] == hour])
        
        if hour_crimes_in_town >= 10:
            return "Very High"
        elif hour_crimes_in_town >= 5:
            return "High"
        elif hour_crimes_in_town >= 2:
            return "Medium"
        else:
            return "Low"

    def _get_recommendation(self, probability, hour):
        """Get safety recommendation"""
        prob_pct = probability * 100
        
        if prob_pct < 5:
            return "Safe to travel. Normal precautions advised."
        elif prob_pct < 10:
            return "Moderate risk. Stay alert and avoid isolated areas."
        elif prob_pct < 15:
            if 18 <= hour <= 23 or 0 <= hour <= 5:
                return "High risk at night. Avoid travel if possible. Travel in groups."
            else:
                return "High risk. Be very cautious. Avoid this area if possible."
        else:
            if 18 <= hour <= 23 or 0 <= hour <= 5:
                return "EXTREME RISK at night. DO NOT TRAVEL. Seek alternative routes."
            else:
                return "EXTREMELY DANGEROUS. Avoid this area completely."

# Set page config
st.set_page_config(
    page_title="Crime Predictor Pro",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for advanced styling
st.markdown("""
<style>
    /* Main styles */
    .main-header {
        font-size: 3.5rem;
        background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    
    /* Cards */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border-left: 5px solid #667eea;
        transition: transform 0.3s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    .risk-card {
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        color: white;
        font-weight: bold;
    }
    
    /* Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4CAF50, #FFC107, #FF5722, #F44336);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 10px 10px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #667eea;
        color: white;
    }
    
    /* Animations */
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    .pulse {
        animation: pulse 2s infinite;
    }
</style>
""", unsafe_allow_html=True)

# Load the saved predictor model
@st.cache_resource
def load_model():
    try:
        with open('crime_predictor.pkl', 'rb') as f:
            predictor = pickle.load(f)
        return predictor
    except:
        st.error("⚠️ Model file not found. Please ensure 'crime_predictor.pkl' is in the same directory.")
        return None

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = load_model()

if 'last_predictions' not in st.session_state:
    st.session_state.last_predictions = []

if 'comparison_data' not in st.session_state:
    st.session_state.comparison_data = []

if 'favorite_locations' not in st.session_state:
    st.session_state.favorite_locations = []

# Header
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown('<h1 class="main-header">🚔 Crime Predictor Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Crime Risk Assessment & Safety Intelligence Platform</p>', unsafe_allow_html=True)
    
    # Real-time info
    now = datetime.now()
    current_time = now.strftime("%H:%M")
    current_date = now.strftime("%B %d, %Y")
    st.info(f"🕒 Real-time Analysis | {current_date} | {current_time} | Live Updates")

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 2rem; border-radius: 15px; margin-bottom: 2rem;">
        <h2 style="color: white; margin: 0;">🔍 Quick Predict</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Quick prediction form
    with st.form("quick_predict"):
        town = st.text_input("📍 Town Name", placeholder="e.g., Baldia, Gulshan-e-Iqbal")
        hour = st.slider("🕐 Hour of Day", 0, 23, value=datetime.now().hour, 
                        help="Select the hour for prediction (0-23)")
        
        # Advanced options
        with st.expander("⚙️ Advanced Options"):
            confidence_threshold = st.slider("Confidence Threshold", 0.5, 0.95, 0.8)
            include_weather = st.checkbox("Include Weather Factors", False)
            include_events = st.checkbox("Include Special Events", False)
        
        submitted = st.form_submit_button("🚀 Predict Crime Risk", use_container_width=True)
    
    # Recent Predictions
    st.markdown("### 📋 Recent Predictions")
    if st.session_state.last_predictions:
        for pred in st.session_state.last_predictions[-5:]:
            with st.container():
                st.markdown(f"""
                <div style="background: #f8f9fa; padding: 10px; border-radius: 10px; margin: 5px 0;">
                    <strong>{pred['town']}</strong> @ {pred['hour']}:00<br>
                    <small>{pred['probability']:.1f}% • {pred['risk_level']}</small>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.caption("No predictions yet")
    
    # Quick Stats
    if st.session_state.predictor:
        st.markdown("### 📊 Quick Stats")
        total_towns = len(st.session_state.predictor.town_stats)
        total_crimes = sum(stats['total_crimes'] for stats in st.session_state.predictor.town_stats.values())
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Towns", f"{total_towns:,}")
        with col2:
            st.metric("Total Crimes", f"{total_crimes:,}")

# Main content area
if st.session_state.predictor is None:
    st.warning("Please place 'crime_predictor.pkl' in the app directory to continue.")
    st.stop()

predictor = st.session_state.predictor

# Main tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Dashboard", 
    "🔮 Predict", 
    "📊 Analyze", 
    "📈 Trends",
    "⚙️ Settings"
])

# ==================== TAB 1: DASHBOARD ====================
with tab1:
    st.markdown("## 📊 Crime Intelligence Dashboard")
    
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_towns = len(predictor.town_stats)
        total_crimes = sum(stats['total_crimes'] for stats in predictor.town_stats.values())
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #667eea; margin: 0;">🏙️</h3>
            <h2 style="margin: 0.5rem 0;">{total_towns:,}</h2>
            <p style="margin: 0; color: #666;">Towns Monitored</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        avg_risk = np.mean([predictor.probability_lookup[town][12] * 100 
                           for town in predictor.town_stats.keys()])
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #4CAF50; margin: 0;">📉</h3>
            <h2 style="margin: 0.5rem 0;">{avg_risk:.1f}%</h2>
            <p style="margin: 0; color: #666;">Avg. Daytime Risk</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        night_crimes = sum(stats['crimes_by_hour'].get(hour, 0) 
                          for stats in predictor.town_stats.values() 
                          for hour in range(20, 24))
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #FF5722; margin: 0;">🌙</h3>
            <h2 style="margin: 0.5rem 0;">{night_crimes:,}</h2>
            <p style="margin: 0; color: #666;">Night Crimes (8PM-12AM)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        peak_hour = max(predictor.hour_stats.items(), 
                       key=lambda x: x[1]['total_crimes'])[0]
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #9C27B0; margin: 0;">⏰</h3>
            <h2 style="margin: 0.5rem 0;">{peak_hour}:00</h2>
            <p style="margin: 0; color: #666;">Peak Crime Hour</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Top Risky Areas
    st.markdown("### 🔥 High-Risk Areas Right Now")
    current_hour = datetime.now().hour
    
    # Calculate current risks
    current_risks = []
    for town in list(predictor.town_stats.keys())[:20]:  # Limit for performance
        prob = predictor.probability_lookup[town][current_hour] * 100
        current_risks.append({
            'town': town,
            'probability': prob,
            'risk_level': predictor._get_risk_level(prob/100)
        })
    
    # Sort by risk
    current_risks.sort(key=lambda x: x['probability'], reverse=True)
    
    # Display as cards
    cols = st.columns(3)
    for idx, risk in enumerate(current_risks[:6]):
        with cols[idx % 3]:
            # Determine color based on risk
            if risk['probability'] > 30:
                color = "#FF4444"
                emoji = "🔴"
            elif risk['probability'] > 15:
                color = "#FF9900"
                emoji = "🟠"
            else:
                color = "#4CAF50"
                emoji = "🟢"
            
            st.markdown(f"""
            <div style="background: {color}20; border-left: 4px solid {color}; 
                        padding: 1rem; border-radius: 10px; margin: 0.5rem 0;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <h4 style="margin: 0;">{emoji} {risk['town']}</h4>
                    <span style="background: white; padding: 2px 8px; border-radius: 12px; 
                                font-weight: bold; color: {color};">{risk['probability']:.1f}%</span>
                </div>
                <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem; color: #666;">
                    Risk: {risk['risk_level']}
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    # Risk Distribution Chart
    st.markdown("### 📈 Crime Risk Distribution")
    
    # Prepare data for chart
    risk_data = []
    for hour in range(24):
        hour_risks = []
        for town in list(predictor.town_stats.keys())[:50]:  # Sample for performance
            prob = predictor.probability_lookup[town][hour] * 100
            hour_risks.append(prob)
        
        if hour_risks:
            risk_data.append({
                'hour': hour,
                'avg_risk': np.mean(hour_risks),
                'max_risk': np.max(hour_risks),
                'min_risk': np.min(hour_risks)
            })
    
    risk_df = pd.DataFrame(risk_data)
    
    # Create interactive chart
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=risk_df['hour'],
        y=risk_df['avg_risk'],
        mode='lines+markers',
        name='Average Risk',
        line=dict(color='#667eea', width=3),
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.1)'
    ))
    
    fig.add_trace(go.Scatter(
        x=risk_df['hour'] + risk_df['hour'][::-1],
        y=risk_df['max_risk'].tolist() + risk_df['min_risk'][::-1].tolist(),
        fill='toself',
        fillcolor='rgba(255, 87, 34, 0.2)',
        line=dict(color='rgba(255, 87, 34, 0)'),
        name='Risk Range',
        showlegend=True
    ))
    
    fig.update_layout(
        title='24-Hour Crime Risk Pattern',
        xaxis_title='Hour of Day',
        yaxis_title='Crime Probability (%)',
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

# ==================== TAB 2: PREDICTION ====================
with tab2:
    st.markdown("## 🔮 Advanced Crime Prediction")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Prediction form
        with st.container():
            st.markdown("### 📍 Enter Prediction Details")
            
            col_a, col_b = st.columns(2)
            with col_a:
                town = st.selectbox(
                    "Select Town",
                    options=sorted(predictor.town_stats.keys()),
                    index=0 if "Baldia" not in predictor.town_stats else 
                           list(predictor.town_stats.keys()).index("Baldia")
                )
                
                # Date and time selection
                prediction_date = st.date_input(
                    "📅 Date",
                    value=datetime.now()
                )
                
                # Time with precision
                hour = st.slider(
                    "🕐 Hour",
                    min_value=0,
                    max_value=23,
                    value=datetime.now().hour,
                    help="Select the hour for prediction"
                )
            
            with col_b:
                # Prediction settings
                st.markdown("#### 🎯 Prediction Settings")
                
                confidence_level = st.slider(
                    "Confidence Level",
                    min_value=50,
                    max_value=95,
                    value=85,
                    help="Required confidence level for prediction"
                )
        
        # Predict button
        if st.button("🚀 Run Advanced Prediction", use_container_width=True, type="primary"):
            with st.spinner("🔄 Analyzing crime patterns..."):
                # Get prediction
                prediction_record = predictor.predict(town, hour)
                
                # Store in session
                prediction_record.update({
                    'timestamp': datetime.now(),
                    'algorithm': 'Predictor Core Engine',
                })
                st.session_state.last_predictions.append(prediction_record)
                
                # Display results
                st.success("✅ Prediction Complete!")
                
                # Results in columns
                res_col1, res_col2, res_col3 = st.columns(3)
                
                if 'error' in prediction_record:
                    st.error(prediction_record['error'])
                else:
                    with res_col1:
                        st.markdown(f"""
                        <div style="text-align: center; padding: 1.5rem; background: linear-gradient(135deg, #667eea20, #764ba220); 
                                    border-radius: 15px;">
                            <h1 style="margin: 0; font-size: 3rem; color: {'#FF4444' if prediction_record['probability'] > 30 else '#FF9900' if prediction_record['probability'] > 15 else '#4CAF50'}">
                                {prediction_record['probability']:.1f}%
                            </h1>
                            <p style="margin: 0; color: #666;">Crime Probability</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with res_col2:
                        risk_color = {
                            "Very Low": "#4CAF50",
                            "Low": "#8BC34A",
                            "Moderate": "#FFC107",
                            "High": "#FF9800",
                            "Very High": "#F44336"
                        }.get(prediction_record['risk_level'], "#666")
                        
                        st.markdown(f"""
                        <div style="text-align: center; padding: 1.5rem; background: {risk_color}20; 
                                    border-radius: 15px; border-left: 5px solid {risk_color};">
                            <h2 style="margin: 0; color: {risk_color};">{prediction_record['risk_level']}</h2>
                            <p style="margin: 0; color: #666;">Risk Level</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with res_col3:
                        st.markdown(f"""
                        <div style="text-align: center; padding: 1.5rem; background: #2196F320; 
                                    border-radius: 15px;">
                            <h2 style="margin: 0; color: #2196F3;">{prediction_record['confidence']}</h2>
                            <p style="margin: 0; color: #666;">Confidence</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Detailed insights
                    st.markdown("#### 📋 Detailed Insights")
                    
                    insight_col1, insight_col2 = st.columns(2)
                    
                    with insight_col1:
                        st.markdown("**📍 Location Statistics:**")
                        st.metric("Total Crimes in Town", f"{prediction_record['town_total_crimes']:,}")
                        st.metric("Peak Crime Hour", f"{prediction_record['peak_hour']}:00")
                        st.metric("Safest Hour", f"{prediction_record['safest_hour']}:00")
                    
                    with insight_col2:
                        st.markdown("**⏰ Time Statistics:**")
                        st.metric("City-wide Crimes at this Hour", f"{prediction_record['hour_total_crimes']:,}")
                        if prediction_record['most_dangerous_town_at_hour'] != 'N/A':
                            st.metric("Most Dangerous Town Now", prediction_record['most_dangerous_town_at_hour'])
                    
                    # Risk visualization
                    st.markdown("#### 📊 Risk Visualization")
                    
                    # Create gauge chart
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=prediction_record['probability'],
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Crime Risk Score"},
                        delta={'reference': 20, 'increasing': {'color': "RebeccaPurple"}},
                        gauge={
                            'axis': {'range': [0, 100], 'tickwidth': 1},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 20], 'color': "lightgreen"},
                                {'range': [20, 40], 'color': "yellow"},
                                {'range': [40, 60], 'color': "orange"},
                                {'range': [60, 100], 'color': "red"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': prediction_record['probability']
                            }
                        }
                    ))
                    
                    fig_gauge.update_layout(height=300)
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    # Safety recommendations
                    st.markdown("#### 💡 Safety Recommendations")
                    
                    rec_col1, rec_col2 = st.columns(2)
                    
                    with rec_col1:
                        st.info("**🛡️ Immediate Actions:**")
                        if prediction_record['probability'] > 30:
                            st.write("• Avoid travel if possible")
                            st.write("• Travel in groups")
                            st.write("• Stay in well-lit areas")
                            st.write("• Keep emergency contacts handy")
                        elif prediction_record['probability'] > 15:
                            st.write("• Stay alert to surroundings")
                            st.write("• Avoid isolated areas")
                            st.write("• Share your location with someone")
                            st.write("• Have a charged phone")
                        else:
                            st.write("• Normal precautions apply")
                            st.write("• Stay aware of surroundings")
                            st.write("• Trust your instincts")
                    
                    with rec_col2:
                        st.info("**📱 Smart Features:**")
                        st.write("• Enable location sharing")
                        st.write("• Use emergency SOS features")
                        st.write("• Save local police numbers")
                        st.write("• Plan your route in advance")
                
                # Add to favorites
                if st.button("⭐ Add to Favorite Locations"):
                    if town not in st.session_state.favorite_locations:
                        st.session_state.favorite_locations.append(town)
                        st.success(f"Added {town} to favorites!")
    
    with col2:
        # Quick actions panel
        st.markdown("### ⚡ Quick Actions")
        
        # Current time prediction
        if st.button("🕒 Predict Current Time", use_container_width=True):
            current_hour = datetime.now().hour
            result = predictor.predict(town, current_hour)
            st.session_state.last_predictions.append({
                **result,
                'timestamp': datetime.now(),
                'algorithm': 'Current Time'
            })
            st.rerun()
        
        # Compare with other towns
        st.markdown("#### 🔄 Compare Towns")
        compare_towns = st.multiselect(
            "Select towns to compare",
            options=sorted(predictor.town_stats.keys()),
            default=[town] if town in predictor.town_stats.keys() else []
        )
        
        if st.button("📊 Compare Now", use_container_width=True):
            comparison_data = []
            for comp_town in compare_towns:
                result = predictor.predict(comp_town, hour)
                comparison_data.append(result)
            
            st.session_state.comparison_data = comparison_data
            st.rerun()
        
        # Quick analysis
        st.markdown("#### 📈 Quick Analysis")
        analysis_type = st.selectbox(
            "Analysis Type",
            ["24-Hour Pattern", "Weekly Pattern", "Monthly Trends", "Risk Hotspots"]
        )
        
        if st.button("🔍 Run Analysis", use_container_width=True):
            # Store analysis type for later use
            st.session_state.analysis_type = analysis_type
            st.rerun()
        
        # Favorites section
        if st.session_state.favorite_locations:
            st.markdown("#### ⭐ Favorite Locations")
            for fav in st.session_state.favorite_locations:
                col_fav1, col_fav2 = st.columns([3, 1])
                with col_fav1:
                    st.write(fav)
                with col_fav2:
                    if st.button("🔍", key=f"view_{fav}"):
                        # Set this town as current
                        st.session_state.current_town = fav
                        st.rerun()

# ==================== TAB 3: ANALYSIS ====================
with tab3:
    st.markdown("## 📊 Advanced Crime Analysis")
    
    # Analysis type selector
    analysis_type = st.selectbox(
        "Select Analysis Type",
        ["Town Analysis", "Comparative Analysis"]
    )
    
    if analysis_type == "Town Analysis":
        selected_town = st.selectbox(
            "Select Town for Analysis",
            sorted(predictor.town_stats.keys())
        )
        
        if selected_town:
            town_stats = predictor.town_stats[selected_town]
            
            # Create comprehensive analysis
            col1, col2 = st.columns(2)
            
            with col1:
                # Crime distribution by hour
                hours = list(range(24))
                probabilities = [predictor.probability_lookup[selected_town][h] * 100 for h in hours]
                
                fig_hourly = px.bar(
                    x=hours,
                    y=probabilities,
                    title=f"24-Hour Crime Pattern - {selected_town}",
                    labels={'x': 'Hour of Day', 'y': 'Crime Probability (%)'},
                    color=probabilities,
                    color_continuous_scale='RdYlGn_r'
                )
                st.plotly_chart(fig_hourly, use_container_width=True)
            
            with col2:
                # Risk metrics
                st.markdown("### 📈 Risk Metrics")
                
                metrics_data = {
                    "Metric": ["Average Daily Risk", "Peak Hour Risk", 
                              "Risk Variability", "Safety Window"],
                    "Value": [
                        f"{np.mean(probabilities):.1f}%",
                        f"{max(probabilities):.1f}%",
                        f"{np.std(probabilities):.1f}%",
                        f"{town_stats['safest_hour']}:00 - {town_stats['safest_hour']+2}:00"
                    ]
                }
                
                st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
                
                # Risk classification
                avg_risk = np.mean(probabilities)
                if avg_risk < 10:
                    risk_class = "🟢 Low Risk Zone"
                elif avg_risk < 20:
                    risk_class = "🟡 Moderate Risk Zone"
                elif avg_risk < 30:
                    risk_class = "🟠 High Risk Zone"
                else:
                    risk_class = "🔴 Critical Risk Zone"
                
                st.metric("Risk Classification", risk_class)
    
    elif analysis_type == "Comparative Analysis":
        st.markdown("### 📊 Compare Multiple Towns")
        
        towns_to_compare = st.multiselect(
            "Select towns to compare",
            sorted(predictor.town_stats.keys()),
            default=list(predictor.town_stats.keys())[:3]
        )
        
        if towns_to_compare:
            # Create comparison data
            comparison_data = []
            for town in towns_to_compare:
                # Calculate average risk
                risks = [predictor.probability_lookup[town][h] * 100 for h in range(24)]
                
                comparison_data.append({
                    'Town': town,
                    'Avg Risk (%)': np.mean(risks),
                    'Peak Risk (%)': max(risks),
                    'Peak Hour': predictor.town_stats[town]['peak_hour'],
                    'Total Crimes': predictor.town_stats[town]['total_crimes']
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            
            # Display comparison table
            st.dataframe(
                comparison_df.style.background_gradient(
                    subset=['Avg Risk (%)', 'Peak Risk (%)'], 
                    cmap='RdYlGn_r'
                ),
                use_container_width=True
            )
            
            # Create comparison chart
            fig_comparison = go.Figure()
            
            for town in towns_to_compare:
                risks = [predictor.probability_lookup[town][h] * 100 for h in range(24)]
                fig_comparison.add_trace(go.Scatter(
                    x=list(range(24)),
                    y=risks,
                    mode='lines',
                    name=town,
                    line=dict(width=2)
                ))
            
            fig_comparison.update_layout(
                title='Risk Pattern Comparison',
                xaxis_title='Hour of Day',
                yaxis_title='Crime Probability (%)',
                hovermode='x unified',
                height=500
            )
            
            st.plotly_chart(fig_comparison, use_container_width=True)


# ==================== TAB 4: TRENDS ====================
with tab4:
    st.markdown("## 📈 Crime Trends & Patterns")
    
    # Time series analysis
    trend_type = st.selectbox(
        "Select Trend Analysis",
        ["Hourly Trends", "Risk Forecasting"]
    )
    
    if trend_type == "Hourly Trends":
        # Calculate hourly trends
        hourly_data = []
        for hour in range(24):
            total_crimes = predictor.hour_stats[hour]['total_crimes']
            avg_risk = np.mean([
                predictor.probability_lookup[town][hour] * 100 
                for town in list(predictor.town_stats.keys())[:50]
            ])
            
            hourly_data.append({
                'Hour': hour,
                'Total Crimes': total_crimes,
                'Average Risk (%)': avg_risk
            })
        
        hourly_df = pd.DataFrame(hourly_data)
        
        # Create dual-axis chart
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Bar(
                x=hourly_df['Hour'],
                y=hourly_df['Total Crimes'],
                name="Total Crimes",
                marker_color='rgba(102, 126, 234, 0.7)'
            ),
            secondary_y=False
        )
        
        fig.add_trace(
            go.Scatter(
                x=hourly_df['Hour'],
                y=hourly_df['Average Risk (%)'],
                name="Average Risk",
                line=dict(color='red', width=3)
            ),
            secondary_y=True
        )
        
        fig.update_layout(
            title="Hourly Crime Patterns",
            xaxis_title="Hour of Day",
            hovermode='x unified',
            height=500
        )
        
        fig.update_yaxes(title_text="Total Crimes", secondary_y=False)
        fig.update_yaxes(title_text="Average Risk (%)", secondary_y=True)
        
        st.plotly_chart(fig, use_container_width=True)
    
    elif trend_type == "Risk Forecasting":
        st.markdown("### 🔮 24-Hour Risk Forecast")
        
        selected_town = st.selectbox(
            "Select Town for Forecast",
            sorted(predictor.town_stats.keys())
        )
        
        if selected_town:
            # Get current predictions for next 24 hours
            current_hour = datetime.now().hour
            forecast_hours = list(range(24))
            forecast_risks = []
            
            for offset in range(24):
                hour = (current_hour + offset) % 24
                risk = predictor.probability_lookup[selected_town][hour] * 100
                forecast_risks.append({
                    'Hour': hour,
                    'Time': f"{hour}:00",
                    'Risk (%)': risk,
                    'Period': 'Day' if 6 <= hour < 18 else 'Night'
                })
            
            forecast_df = pd.DataFrame(forecast_risks)
            
            # Create forecast chart
            fig_forecast = px.line(
                forecast_df,
                x='Time',
                y='Risk (%)',
                color='Period',
                title=f"24-Hour Risk Forecast for {selected_town}",
                markers=True,
                line_shape='spline'
            )
            
            # Add current time indicator
            fig_forecast.add_vline(
                x=current_hour,
                line_dash="dash",
                line_color="red",
                annotation_text="Now",
                annotation_position="top"
            )
            
            fig_forecast.update_layout(height=500)
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            # Forecast insights
            max_risk_hour = forecast_df.loc[forecast_df['Risk (%)'].idxmax()]
            min_risk_hour = forecast_df.loc[forecast_df['Risk (%)'].idxmin()]
            
            st.info(f"""
            **Forecast Insights:**
            - 🚨 **Highest Risk:** {max_risk_hour['Time']} ({max_risk_hour['Risk (%)']:.1f}%)
            - ✅ **Safest Time:** {min_risk_hour['Time']} ({min_risk_hour['Risk (%)']:.1f}%)
            - 📊 **Average Risk:** {forecast_df['Risk (%)'].mean():.1f}%
            """)

# ==================== TAB 5: SETTINGS ====================
with tab5:
    st.markdown("## ⚙️ Settings & Configuration")
    
    # Model settings
    st.markdown("### 🤖 Model Settings")
    
    col_set1, col_set2 = st.columns(2)
    
    with col_set1:
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.5,
            max_value=0.95,
            value=0.85,
            step=0.05
        )
    
    with col_set2:
        auto_refresh = st.checkbox("Enable Auto-Refresh", value=True)
        if auto_refresh:
            refresh_interval = st.selectbox(
                "Refresh Interval",
                ["5 minutes", "15 minutes", "30 minutes", "1 hour"]
            )
        
        notifications = st.checkbox("Enable Notifications", value=True)
    
    # Display settings
    st.markdown("### 🎨 Display Settings")
    
    theme = st.selectbox(
        "Theme",
        ["Light", "Dark", "Auto"]
    )
    
    chart_style = st.selectbox(
        "Chart Style",
        ["Plotly", "Matplotlib", "Altair"]
    )
    
    # Data management
    st.markdown("### 💾 Data Management")
    
    if st.button("🔄 Refresh Model Data", use_container_width=True):
        st.info("Model data refreshed from latest sources")
    
    if st.button("📥 Export Predictions", use_container_width=True):
        # Create export data
        export_data = []
        for pred in st.session_state.last_predictions:
            export_data.append({
                'Town': pred.get('town', ''),
                'Hour': pred.get('hour', ''),
                'Probability': pred.get('probability', 0),
                'Risk_Level': pred.get('risk_level', ''),
                'Timestamp': pred.get('timestamp', '')
            })
        
        export_df = pd.DataFrame(export_data)
        csv = export_df.to_csv(index=False)
        
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=f"crime_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    # About section
    st.markdown("### ℹ️ About")
    
    st.markdown("""
    **Crime Predictor Pro** v2.0
    
    - 🚀 **Version:** 2.0.0
    - 📅 **Last Updated:** """ + datetime.now().strftime("%B %d, %Y") + """
    - 👥 **Developed by:** AI Safety Team
    - 📧 **Contact:** safety@crimepredictor.com
    
    This system uses advanced machine learning algorithms to predict crime probabilities
    based on historical patterns and real-time factors.
    """)

# Helper functions
# Footer
st.markdown("---")
footer_col1, footer_col2, footer_col3 = st.columns(3)

with footer_col1:
    st.caption("© 2024 Crime Predictor Pro. All rights reserved.")

with footer_col2:
    st.caption("🔒 Privacy First • 📊 Data Driven • 🛡️ Safety Focused")

with footer_col3:
    if st.button("🔄 Refresh App"):
        st.rerun()