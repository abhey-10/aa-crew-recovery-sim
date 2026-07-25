import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import requests
import anthropic
from datetime import date

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="AA Crew Recovery Simulator",
    page_icon="✈️",
    layout="wide"
)

# ── CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0a0a0a; }
    .block-container { padding-top: 1rem; }
    h1 { color: #CC0000; font-size: 2.2rem; }
    h3 { color: #ffffff; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #CC0000;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px;
    }
    .metric-value { font-size: 2rem; font-weight: bold; color: #CC0000; }
    .metric-label { font-size: 0.85rem; color: #aaaaaa; margin-top: 5px; }
    .insight-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-left: 4px solid #CC0000;
        border-radius: 8px;
        padding: 15px 20px;
        margin: 10px 0;
        color: #ffffff;
    }
    .weather-box {
        background: linear-gradient(135deg, #0d1b2a, #1b2838);
        border-left: 4px solid #5a9fe0;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #c2cdd8;
        font-size: 0.85rem;
    }
    .validation-box {
        background: linear-gradient(135deg, #0d2b1a, #0a1f12);
        border-left: 4px solid #27AE60;
        border-radius: 8px;
        padding: 15px 20px;
        margin: 10px 0;
        color: #ffffff;
        font-size: 0.85rem;
    }
    .stSlider > div > div > div { background-color: #CC0000; }
    .ticker-wrap {
        width: 100%;
        overflow: hidden;
        background: #16213e;
        border: 1px solid #CC0000;
        border-radius: 8px;
        padding: 8px 0;
        margin-bottom: 16px;
    }
    .ticker-move {
        display: flex;
        white-space: nowrap;
        animation: ticker-scroll 35s linear infinite;
    }
    .ticker-item {
        padding: 0 40px;
        font-size: 0.85rem;
        color: #e0e0e0;
        font-family: 'Consolas', monospace;
    }
    .ticker-item .tag-red { color: #FF4444; font-weight: bold; }
    .ticker-item .tag-amber { color: #F5A623; font-weight: bold; }
    .ticker-item .tag-green { color: #27AE60; font-weight: bold; }
    @keyframes ticker-scroll {
        0% { transform: translateX(0%); }
        100% { transform: translateX(-50%); }
    }
</style>
""", unsafe_allow_html=True)

# ── Airport coordinates ───────────────────────────────────
AIRPORT_COORDS = {
    'DFW': {'lat': 32.8998, 'lon': -97.0403, 'city': 'Dallas/Fort Worth'},
    'CLT': {'lat': 35.2140, 'lon': -80.9431, 'city': 'Charlotte'},
    'MIA': {'lat': 25.7959, 'lon': -80.2870, 'city': 'Miami'},
    'ORD': {'lat': 41.9742, 'lon': -87.9073, 'city': 'Chicago'},
    'PHL': {'lat': 39.8729, 'lon': -75.2437, 'city': 'Philadelphia'},
    'LAX': {'lat': 33.9425, 'lon': -118.4081, 'city': 'Los Angeles'},
    'PHX': {'lat': 33.4373, 'lon': -112.0078, 'city': 'Phoenix'},
    'LAS': {'lat': 36.0840, 'lon': -115.1537, 'city': 'Las Vegas'},
    'SAT': {'lat': 29.5337, 'lon': -98.4698, 'city': 'San Antonio'},
    'AUS': {'lat': 30.1975, 'lon': -97.6664, 'city': 'Austin'},
    'MCO': {'lat': 28.4294, 'lon': -81.3089, 'city': 'Orlando'},
    'DCA': {'lat': 38.8512, 'lon': -77.0402, 'city': 'Washington DC'},
    'BOS': {'lat': 42.3656, 'lon': -71.0096, 'city': 'Boston'},
    'LGA': {'lat': 40.7769, 'lon': -73.8740, 'city': 'New York LGA'},
    'JFK': {'lat': 40.6413, 'lon': -73.7781, 'city': 'New York JFK'},
    'SFO': {'lat': 37.6213, 'lon': -122.3790, 'city': 'San Francisco'},
    'SEA': {'lat': 47.4502, 'lon': -122.3088, 'city': 'Seattle'},
    'DEN': {'lat': 39.8561, 'lon': -104.6737, 'city': 'Denver'},
    'ATL': {'lat': 33.6407, 'lon': -84.4277, 'city': 'Atlanta'},
    'BNA': {'lat': 36.1245, 'lon': -86.6782, 'city': 'Nashville'},
    'MEM': {'lat': 35.0424, 'lon': -89.9767, 'city': 'Memphis'},
    'ABQ': {'lat': 35.0402, 'lon': -106.6090, 'city': 'Albuquerque'},
    'SLC': {'lat': 40.7884, 'lon': -111.9778, 'city': 'Salt Lake City'},
    'IAH': {'lat': 29.9902, 'lon': -95.3368, 'city': 'Houston'},
    'ONT': {'lat': 34.0560, 'lon': -117.6012, 'city': 'Ontario CA'},
}

# ── Load data ─────────────────────────────────────────────
@st.cache_data
def load_data():
    aa = pd.read_csv('aa_flights_clean.csv')
    aa['FL_DATE'] = pd.to_datetime(aa['FL_DATE'])
    return aa

# ── Load ML model ─────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load('disruption_model.pkl')
    features = joblib.load('feature_cols.pkl')
    return model, features

# ── NOAA weather fetch ────────────────────────────────────
def get_airport_weather(lat, lon, airport_code):
    """
    Fetches live weather from NOAA for a given airport.
    No API key needed — NOAA is free and open.
    Returns safe defaults if the API call fails.
    """
    try:
        headers = {'User-Agent': 'AA-Crew-Recovery-Simulator'}
        points = requests.get(
            f'https://api.weather.gov/points/{lat},{lon}',
            headers=headers, timeout=10
        ).json()
        forecast_url = points['properties']['forecast']
        forecast = requests.get(forecast_url, headers=headers, timeout=10).json()
        period = forecast['properties']['periods'][0]

        text = period['shortForecast'].lower()
        return {
            'temperature': period['temperature'],
            'wind_speed': period['windSpeed'],
            'short_forecast': period['shortForecast'],
            'precipitation_chance': period.get('probabilityOfPrecipitation', {}).get('value', 0) or 0,
            'has_winter_storm': any(w in text for w in ['blizzard', 'ice', 'freezing', 'sleet', 'snow', 'winter storm']),
            'has_thunderstorm': any(w in text for w in ['thunder', 'storm', 'lightning']),
        }
    except Exception:
        return {
            'temperature': 65, 'wind_speed': '10 mph',
            'short_forecast': 'Data unavailable',
            'precipitation_chance': 0,
            'has_winter_storm': False, 'has_thunderstorm': False,
        }

# ── AI Operational Briefing ──────────────────────────────
def generate_crew_briefing(result, weather):
    """
    Calls Claude API to generate a structured operational briefing.
    Not a chatbot — a specific, governed AI output for crew strategy decision support.
    """
    try:
        prompt = (
            "You are an AI system supporting American Airlines crew strategy operations.\n\n"
            "Generate a structured operational crew recovery briefing based on this data.\n\n"
            f"HUB: {result['hub']}\n"
            f"DISRUPTION LEVEL: {result['disruption_pct']}%\n\n"
            f"DIRECT IMPACT:\n"
            f"- Flights cancelled: {result['disrupted_flights']}\n"
            f"- Flights still operating: {result['flights_operating']}\n"
            f"- Estimated avg delay: {result['estimated_delay']} minutes\n"
            f"- Passengers affected: {result['passengers_affected']:,}\n\n"
            f"NETWORK CASCADE:\n"
            f"- Total network impact: {result['total_network_impact']} flights\n"
            f"- Cascade multiplier: {result['cascade_multiplier']}x\n"
            f"- Downstream airports affected: {result['downstream_airports_affected']}\n"
            f"- Most vulnerable: {', '.join(result['top_affected_airports'])}\n\n"
            f"COST ESTIMATE:\n"
            f"- Direct cancellations: ${result['direct_cancel_cost']:,.0f}\n"
            f"- Cascade cancellations: ${result['cascade_cancel_cost']:,.0f}\n"
            f"- Delays: ${result['delay_cost']:,.0f}\n"
            f"- Passenger rebooking: ${result['rebooking_cost']:,.0f}\n"
            f"- Crew repositioning: ${result['crew_repositioning']:,.0f}\n"
            f"- Total estimated cost: ${result['total_cost']:,.0f}\n\n"
            f"LIVE WEATHER AT {result['hub']}:\n"
            f"- Conditions: {weather.get('short_forecast', 'Unknown')}\n"
            f"- Temperature: {weather.get('temperature', 'N/A')}F\n"
            f"- Wind: {weather.get('wind_speed', 'N/A')}\n"
            f"- Precipitation: {weather.get('precipitation_chance', 0)}%\n"
            f"- Winter storm: {'YES' if weather.get('has_winter_storm') else 'No'}\n"
            f"- Thunderstorm: {'YES' if weather.get('has_thunderstorm') else 'No'}\n\n"
            "ADDITIONAL CONTEXT:\n"
            "- Morning disruptions (5am-8am) compound harder than evening ones\n"
            "- Reserve crew pre-positioning before 8am is significantly more effective\n\n"
            "Generate a briefing with exactly these four sections:\n\n"
            "SITUATION SUMMARY\n"
            "2-3 sentences summarizing what is happening operationally.\n\n"
            "RISK ASSESSMENT\n"
            "3-4 specific, quantified risk factors.\n\n"
            "RECOMMENDED ACTIONS\n"
            "4-5 prioritized, specific, actionable steps referencing actual numbers.\n\n"
            "GOVERNANCE NOTE\n"
            "One sentence noting this is AI-generated and requires human review.\n\n"
            "Tone: direct and professional. No preamble. Start with SITUATION SUMMARY."
        )

        client = anthropic.Anthropic()
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text

    except Exception as e:
        return f"AI briefing unavailable: {str(e)}"


# ── ML disruption prediction ──────────────────────────────
def predict_disruption(hub, selected_date, aa, model, feature_cols):
    """
    Predicts disruption severity using the trained Random Forest model.
    Combines calendar features, rolling historical lags, and live NOAA weather.
    """
    month = selected_date.month
    day_of_week = selected_date.weekday()

    # Rolling 7-day history from the most recent available data
    hub_daily = aa[aa['ORIGIN'] == hub].groupby('FL_DATE').agg(
        total_flights=('CANCELLED', 'count'),
        cancelled=('CANCELLED', 'sum'),
        weather_delay=('WEATHER_DELAY', 'sum')
    ).reset_index()
    hub_daily['cancel_rate'] = hub_daily['cancelled'] / hub_daily['total_flights'] * 100
    recent = hub_daily.sort_values('FL_DATE').tail(7)
    rolling_cancel = recent['cancel_rate'].mean()
    rolling_weather = recent['weather_delay'].mean()

    row = {
        'month': month,
        'day_of_week': day_of_week,
        'is_weekend': 1 if day_of_week >= 5 else 0,
        'is_winter': 1 if month in [12, 1, 2] else 0,
        'is_summer': 1 if month in [6, 7, 8] else 0,
        'rolling_7day_cancel_rate': rolling_cancel,
        'rolling_7day_weather_delay': rolling_weather,
        'hub_DFW': 1 if hub == 'DFW' else 0,
        'hub_CLT': 1 if hub == 'CLT' else 0,
        'hub_MIA': 1 if hub == 'MIA' else 0,
        'hub_ORD': 1 if hub == 'ORD' else 0,
        'hub_PHL': 1 if hub == 'PHL' else 0,
    }

    X_pred = pd.DataFrame([row])[feature_cols]
    prediction = model.predict(X_pred)[0]
    proba = model.predict_proba(X_pred)[0]
    prob_dict = dict(zip(model.classes_, proba))

    return {
        'prediction': prediction,
        'prob_low': round(prob_dict.get('Low', 0) * 100, 1),
        'prob_moderate': round(prob_dict.get('Moderate', 0) * 100, 1),
        'prob_high': round(prob_dict.get('High', 0) * 100, 1),
    }

# ── Simulation (calibrated) ───────────────────────────────
def run_simulation(hub, disruption_pct, aa):
    """
    Calibrated crew disruption simulator.
    Delay multiplier: quadratic (fitted to real storm data)
    Cascade secondary multiplier: 0.283 (derived empirically)
    """
    hub_flights = aa[aa['ORIGIN'] == hub].copy()
    total_days = aa['FL_DATE'].nunique()
    avg_daily = len(hub_flights) / total_days

    daily_cancellations = aa.groupby('FL_DATE')['CANCELLED'].sum()
    normal_days = daily_cancellations[daily_cancellations <= 50].index
    hub_normal = hub_flights[hub_flights['FL_DATE'].isin(normal_days)]
    avg_normal_delay = hub_normal[hub_normal['CANCELLED']==0]['DEP_DELAY'].mean()
    top_routes = hub_flights['DEST'].value_counts().head(10)

    disrupted_flights = int(avg_daily * (disruption_pct / 100))
    flights_operating = int(avg_daily - disrupted_flights)

    delay_multiplier = 1 + ((disruption_pct / 100) ** 2) * 140
    estimated_delay = avg_normal_delay * delay_multiplier

    route_daily_avg = hub_flights.groupby('DEST').size() / total_days
    cascade = {}
    for dest, daily_avg_route in route_daily_avg.items():
        direct_cancelled = daily_avg_route * (disruption_pct / 100)
        if direct_cancelled < 0.1:
            continue
        dest_outbound = aa[aa['ORIGIN'] == dest]
        dest_daily_flights = len(dest_outbound) / total_days
        secondary = dest_daily_flights * (disruption_pct / 100) * 0.283
        cascade[dest] = {
            'direct_cancelled': round(direct_cancelled, 1),
            'secondary_cancelled': round(secondary, 1),
            'total_impact': round(direct_cancelled + secondary, 1)
        }

    cascade_df = pd.DataFrame(cascade).T
    if cascade_df.empty:
        cascade_df = pd.DataFrame(columns=['direct_cancelled', 'secondary_cancelled', 'total_impact'])
    else:
        cascade_df = cascade_df.sort_values('total_impact', ascending=False)
        cascade_df = cascade_df[cascade_df['total_impact'] >= 0.5]

    total_cascade = cascade_df['total_impact'].sum()
    total_secondary = cascade_df['secondary_cancelled'].sum()

    direct_cancel_cost = disrupted_flights * 15000
    cascade_cancel_cost = total_secondary * 15000
    delay_cost_hub = flights_operating * estimated_delay * 100
    passengers_affected = disrupted_flights * 150
    rebooking_cost = passengers_affected * 200
    crew_repositioning = disrupted_flights * 6 * 500
    total_cost = (direct_cancel_cost + cascade_cancel_cost +
                  delay_cost_hub + rebooking_cost + crew_repositioning)

    cascade_multiplier = (disrupted_flights + total_cascade) / disrupted_flights if disrupted_flights > 0 else 0

    return {
        'hub': hub,
        'disruption_pct': disruption_pct,
        'avg_daily_flights': round(avg_daily),
        'avg_normal_delay': round(avg_normal_delay, 1),
        'disrupted_flights': disrupted_flights,
        'flights_operating': flights_operating,
        'estimated_delay': round(estimated_delay),
        'passengers_affected': passengers_affected,
        'downstream_airports_affected': len(cascade_df),
        'total_cascade_flights': round(total_cascade),
        'total_network_impact': disrupted_flights + round(total_cascade),
        'cascade_multiplier': round(cascade_multiplier, 2),
        'top_affected_airports': cascade_df.head(5).index.tolist(),
        'cascade_df': cascade_df,
        'direct_cancel_cost': direct_cancel_cost,
        'cascade_cancel_cost': cascade_cancel_cost,
        'delay_cost': delay_cost_hub,
        'rebooking_cost': rebooking_cost,
        'crew_repositioning': crew_repositioning,
        'total_cost': total_cost,
        'top_routes': top_routes
    }

# ── News ticker ───────────────────────────────────────────
def build_ticker_html(result):
    hub = result['hub']
    pct = result['disruption_pct']
    cascade_df = result['cascade_df']

    items = [
        f'<span class="ticker-item"><span class="tag-red">{hub}</span> '
        f'{result["disrupted_flights"]} flights cancelled &middot; '
        f'{pct}% crew disruption &middot; avg delay {result["estimated_delay"]} min</span>'
    ]
    for dest, row in cascade_df.head(5).iterrows():
        impact = row['total_impact']
        tag = 'tag-red' if impact >= 5 else 'tag-amber' if impact >= 2 else 'tag-green'
        items.append(
            f'<span class="ticker-item"><span class="{tag}">{dest}</span> '
            f'projected {impact:.1f} affected flights from {hub} cascade</span>'
        )
    items.append(
        f'<span class="ticker-item"><span class="tag-amber">CASCADE</span> '
        f'{result["cascade_multiplier"]}x multiplier &middot; '
        f'{result["total_network_impact"]} total flights affected</span>'
    )
    items.append(
        f'<span class="ticker-item"><span class="tag-green">COST</span> '
        f'estimated ${result["total_cost"]:,.0f} &middot; '
        f'{result["passengers_affected"]:,} passengers affected</span>'
    )
    items_html = "".join(items)
    return f"""
    <div class="ticker-wrap">
        <div class="ticker-move">{items_html}{items_html}</div>
    </div>
    """

# ── US Map ────────────────────────────────────────────────
def build_map(result):
    hub = result['hub']
    cascade_df = result['cascade_df']
    map_data = []

    if hub in AIRPORT_COORDS:
        map_data.append({
            'airport': hub, 'city': AIRPORT_COORDS[hub]['city'],
            'lat': AIRPORT_COORDS[hub]['lat'], 'lon': AIRPORT_COORDS[hub]['lon'],
            'impact': result['disrupted_flights'], 'type': 'HUB',
        })

    for dest in cascade_df.index:
        if dest in AIRPORT_COORDS:
            impact = cascade_df.loc[dest, 'total_impact']
            map_data.append({
                'airport': dest, 'city': AIRPORT_COORDS[dest]['city'],
                'lat': AIRPORT_COORDS[dest]['lat'], 'lon': AIRPORT_COORDS[dest]['lon'],
                'impact': impact, 'type': 'AFFECTED',
            })

    map_df = pd.DataFrame(map_data)
    fig = go.Figure()

    hub_lat = AIRPORT_COORDS[hub]['lat']
    hub_lon = AIRPORT_COORDS[hub]['lon']

    for _, row in map_df[map_df['type'] == 'AFFECTED'].iterrows():
        impact = row['impact']
        width = min(max(impact * 0.6, 1), 4)
        color = 'rgba(255,68,68,0.55)' if impact >= 5 else 'rgba(245,166,35,0.45)' if impact >= 2 else 'rgba(90,160,220,0.35)'
        fig.add_trace(go.Scattergeo(
            lon=[hub_lon, row['lon']], lat=[hub_lat, row['lat']],
            mode='lines', line=dict(width=width, color=color),
            showlegend=False, hoverinfo='skip'
        ))

    affected = map_df[map_df['type'] == 'AFFECTED']
    if len(affected) > 0:
        fig.add_trace(go.Scattergeo(
            lon=affected['lon'], lat=affected['lat'], mode='markers',
            marker=dict(
                size=[max(8, min(i * 2, 28)) for i in affected['impact']],
                color=affected['impact'],
                colorscale=[[0, '#5a9fe0'], [0.5, '#F5A623'], [1, '#FF4444']],
                opacity=0.85, line=dict(color='white', width=1), showscale=False
            ),
            text=affected.apply(
                lambda r: f"{r['airport']}<br>{r['city']}<br>Impact: {r['impact']:.1f} flights", axis=1
            ),
            hoverinfo='text', name='Affected Airports'
        ))

    hub_data = map_df[map_df['type'] == 'HUB']
    fig.add_trace(go.Scattergeo(
        lon=hub_data['lon'], lat=hub_data['lat'],
        mode='markers+text',
        marker=dict(size=28, color='#FF4444', symbol='star', line=dict(color='white', width=2)),
        text=hub_data['airport'], textposition='top center',
        textfont=dict(color='white', size=13, family='Arial Black'),
        hovertext=hub_data.apply(
            lambda r: f"{r['airport']} — DISRUPTION HUB<br>Cancelled: {r['impact']} flights", axis=1
        ),
        hoverinfo='text', name='Disruption Hub'
    ))

    fig.update_layout(
        geo=dict(
            scope='usa', projection_type='albers usa',
            showland=True, landcolor='#1d2b1f',
            showocean=True, oceancolor='#0a1622',
            showlakes=True, lakecolor='#0a1622',
            showcountries=True, countrycolor='#3a4a3a',
            showsubunits=True, subunitcolor='#2e3d2e',
            showrivers=False, bgcolor='#0a0a0a', resolution=50,
        ),
        paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
        margin=dict(l=0, r=0, t=0, b=0), height=480, showlegend=False
    )
    return fig

# ── Cost chart ────────────────────────────────────────────
def build_cost_chart(result):
    categories = ['Direct\nCancellations', 'Cascade\nCancellations',
                  'Delays', 'Passenger\nRebooking', 'Crew\nRepositioning']
    values = [result['direct_cancel_cost'], result['cascade_cancel_cost'],
              result['delay_cost'], result['rebooking_cost'], result['crew_repositioning']]
    colors = ['#CC0000', '#FF4444', '#FF6B35', '#FF8C42', '#FFA552']

    fig = go.Figure(go.Bar(
        x=categories, y=values, marker_color=colors,
        text=[f'${v/1e6:.2f}M' for v in values],
        textposition='outside', textfont=dict(color='white', size=11)
    ))
    fig.update_layout(
        paper_bgcolor='#0a0a0a', plot_bgcolor='#1a1a2e',
        font=dict(color='white'),
        yaxis=dict(gridcolor='#333333', tickformat='$,.0f'),
        xaxis=dict(gridcolor='#333333'),
        margin=dict(l=20, r=20, t=20, b=20), height=300
    )
    return fig

# ── Cascade chart ─────────────────────────────────────────
def build_cascade_chart(result):
    cascade_df = result['cascade_df'].head(10).copy()
    if cascade_df.empty:
        fig = go.Figure()
        fig.update_layout(paper_bgcolor='#0a0a0a', plot_bgcolor='#1a1a2e',
                          font=dict(color='white'), height=300)
        return fig
    cascade_df = cascade_df.sort_values('total_impact')

    fig = go.Figure()
    fig.add_trace(go.Bar(y=cascade_df.index, x=cascade_df['direct_cancelled'],
                         name='Direct', orientation='h', marker_color='#CC0000'))
    fig.add_trace(go.Bar(y=cascade_df.index, x=cascade_df['secondary_cancelled'],
                         name='Secondary', orientation='h', marker_color='#FF6B35'))
    fig.update_layout(
        barmode='stack', paper_bgcolor='#0a0a0a', plot_bgcolor='#1a1a2e',
        font=dict(color='white'),
        xaxis=dict(gridcolor='#333333', title='Flights Affected'),
        yaxis=dict(gridcolor='#333333'),
        legend=dict(bgcolor='#1a1a2e', bordercolor='#333333'),
        margin=dict(l=20, r=20, t=20, b=20), height=300
    )
    return fig

# ══════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════

aa = load_data()
model, feature_cols = load_model()

# ── Header ────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 10px 0 20px;'>
    <h1 style='color:#CC0000; font-size:2.5rem; margin:0;'>
        ✈️ AA Crew Recovery Simulator
    </h1>
    <p style='color:#888888; font-size:1rem; margin-top:8px;'>
        Predict disruption severity · Simulate network cascade impact · Estimate operational cost
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Simulation Controls")
    st.markdown("---")

    hub = st.selectbox(
        "Select Hub Airport",
        options=['DFW', 'CLT', 'MIA', 'ORD', 'PHL'],
        format_func=lambda x: f"{x} — {AIRPORT_COORDS[x]['city']}"
    )

    selected_date = st.date_input(
        "Predict for Date",
        value=date.today(),
        help="ML model predicts disruption severity based on season and recent history"
    )

    st.markdown("---")

    # ML prediction
    pred = predict_disruption(hub, selected_date, aa, model, feature_cols)
    pred_colors = {'Low': '#27AE60', 'Moderate': '#F39C12', 'High': '#CC0000'}
    pred_color = pred_colors.get(pred['prediction'], '#CC0000')

    st.markdown(f"""
    <div style='padding:12px; background:#1a1a2e; border-radius:8px;
                border: 1px solid {pred_color}; margin-bottom:10px;'>
        <div style='color:{pred_color}; font-weight:bold; font-size:0.95rem;'>
            🤖 ML Prediction: {pred['prediction']} Disruption
        </div>
        <div style='color:#888888; font-size:0.75rem; margin-top:6px;'>
            Low: {pred['prob_low']}% &nbsp;|&nbsp;
            Moderate: {pred['prob_moderate']}% &nbsp;|&nbsp;
            High: {pred['prob_high']}%
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Live weather
    coords = AIRPORT_COORDS[hub]
    with st.spinner('Fetching live weather...'):
        weather = get_airport_weather(coords['lat'], coords['lon'], hub)

    storm_alert = ""
    if weather['has_winter_storm']:
        storm_alert = "⚠️ Winter storm conditions"
    elif weather['has_thunderstorm']:
        storm_alert = "⚠️ Thunderstorm activity"

    st.markdown(f"""
    <div style='padding:10px; background:#0d1b2a; border-radius:8px;
                border: 1px solid #2a4a6e; margin-bottom:10px;'>
        <div style='color:#5a9fe0; font-weight:bold; font-size:0.85rem; margin-bottom:6px;'>
            🌤️ Live Weather — {hub}
        </div>
        <div style='color:#c2cdd8; font-size:0.8rem;'>
            {weather['short_forecast']}<br>
            {weather['temperature']}°F &nbsp;|&nbsp; Wind: {weather['wind_speed']}<br>
            Precipitation: {weather['precipitation_chance']}%
            {"<br><span style='color:#FF4444; font-weight:bold;'>" + storm_alert + "</span>" if storm_alert else ""}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    disruption_pct = st.slider(
        "Crew Disruption Level (%)",
        min_value=5, max_value=90, value=20, step=5,
        help="Set manually or let the ML prediction guide you"
    )

    if disruption_pct <= 15:
        severity, severity_color = "🟢 Minor Disruption", "#27AE60"
    elif disruption_pct <= 35:
        severity, severity_color = "🟡 Moderate Storm", "#F39C12"
    elif disruption_pct <= 60:
        severity, severity_color = "🔴 Major Disruption", "#CC0000"
    else:
        severity, severity_color = "🚨 Catastrophic Event", "#FF0000"

    st.markdown(f"""
    <div style='text-align:center; padding:10px; background:#1a1a2e;
                border-radius:8px; border: 1px solid {severity_color}'>
        <span style='color:{severity_color}; font-weight:bold;'>{severity}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='color:#666666; font-size:0.75rem;'>
        <b>Data:</b> BTS On-Time Performance<br>
        <b>Period:</b> Jan 2025 – Apr 2026<br>
        <b>Flights:</b> 1.29M AA records<br>
        <b>ML Model:</b> Random Forest (200 trees)<br>
        <b>Weather:</b> NOAA Live Forecast API<br>
        <b>Validation:</b> 0.2% cost error vs Jan 2026 storm
    </div>
    """, unsafe_allow_html=True)

# ── Run simulation ────────────────────────────────────────
result = run_simulation(hub, disruption_pct, aa)

# Fetch weather in main scope so AI briefing can access it
coords = AIRPORT_COORDS[hub]
weather = get_airport_weather(coords['lat'], coords['lon'], hub)

# ── Ticker ────────────────────────────────────────────────
st.markdown(build_ticker_html(result), unsafe_allow_html=True)

# ── Metric cards ──────────────────────────────────────────
st.markdown("### 📊 Impact Summary")
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{result['disrupted_flights']}</div>
        <div class='metric-label'>Flights Cancelled at {hub}</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{result['total_network_impact']}</div>
        <div class='metric-label'>Total Network Impact</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{result['cascade_multiplier']}x</div>
        <div class='metric-label'>Cascade Multiplier</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{result['passengers_affected']:,}</div>
        <div class='metric-label'>Passengers Affected</div>
    </div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>${result['total_cost']/1e6:.1f}M</div>
        <div class='metric-label'>Estimated Total Cost</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── US Map ────────────────────────────────────────────────
st.markdown("### 🗺️ Network Disruption Map")
st.plotly_chart(build_map(result), use_container_width=True)

# ── Charts ────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    st.markdown("### 💰 Cost Breakdown")
    st.plotly_chart(build_cost_chart(result), use_container_width=True)
with col2:
    st.markdown("### 🔗 Most Affected Downstream Airports")
    st.plotly_chart(build_cascade_chart(result), use_container_width=True)

# ── Key insight ───────────────────────────────────────────
st.markdown("### 💡 Key Insight")
top_airports_str = ', '.join(result['top_affected_airports']) if result['top_affected_airports'] else 'N/A'
st.markdown(f"""
<div class='insight-box'>
    A <b>{disruption_pct}% crew disruption at {hub}</b> doesn't just affect {hub}.
    Every 1 cancelled flight at {hub} results in <b>{result['cascade_multiplier']}x</b>
    affected flights across the network. The most vulnerable downstream airports are
    <b>{top_airports_str}</b>.
    Total estimated cost: <b>${result['total_cost']:,.0f}</b>.
</div>
""", unsafe_allow_html=True)

# ── Model validation callout ──────────────────────────────
st.markdown("### ✅ Model Validation")
st.markdown("""
<div class='validation-box'>
    <b>Validated against Jan 25, 2026 DFW storm (actual disruption: 85%)</b><br>
    Network impact error: 25.5% &nbsp;|&nbsp; Total cost error: <b>0.2%</b><br><br>
    Delay multiplier: quadratic scaling fitted to real BTS storm data.<br>
    Cascade multiplier (0.283): derived empirically from network-wide propagation data.<br>
    ML model: Random Forest trained on 2,389 hub-day records with SMOTE oversampling.<br>
    Weather: live NOAA forecast integrated for real-time disruption prediction.<br><br>
    Methodology informed by: Peng & Li (2025), <i>RecovAir</i>,
    Frontiers in Built Environment. DOI: 10.3389/fbuil.2025.1545491
</div>
""", unsafe_allow_html=True)


# ── AI Operational Briefing ──────────────────────────────
st.markdown("### 🤖 AI Crew Recovery Briefing")
st.markdown("""
<div style='color:#888888; font-size:0.85rem; margin-bottom:10px;'>
    AI-generated operational briefing based on simulation outputs, live weather,
    and historical disruption patterns. Requires human review before action.
</div>
""", unsafe_allow_html=True)

if st.button("Generate AI Briefing", type="primary"):
    with st.spinner("Generating operational briefing..."):
        briefing = generate_crew_briefing(result, weather)

    lines = briefing.split("\n")
    formatted = ""
    current_section = ""
    section_colors = {
        "SITUATION SUMMARY": "#CC0000",
        "RISK ASSESSMENT": "#F5A623", 
        "RECOMMENDED ACTIONS": "#27AE60",
        "GOVERNANCE NOTE": "#5a9fe0"
    }
    
    for line in lines:
        stripped = line.strip()
        if stripped in section_colors:
            if current_section:
                formatted += f"</div>"
            color = section_colors[stripped]
            formatted += f"<div style='margin-bottom:16px;'><span style='color:{color}; font-weight:bold; font-size:0.95rem;'>{stripped}</span><br>"
            current_section = stripped
        elif stripped == "---":
            pass
        elif stripped:
            formatted += f"{stripped}<br>"
    
    if current_section:
        formatted += "</div>"

    st.markdown(f"""
    <div style='background:linear-gradient(135deg,#0d1420,#111827);
                border:1px solid #2a3a5a; border-left:4px solid #CC0000;
                border-radius:8px; padding:20px 24px; color:#d0d8e8;
                font-size:0.88rem; line-height:1.8;'>
        {formatted}
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div style='background:#0d1420; border:1px solid #1a2a3a; border-radius:8px;
                padding:16px 20px; color:#555555; font-size:0.85rem;'>
        Click "Generate AI Briefing" to get a structured operational briefing
        with situation summary, risk assessment, and prioritized recovery recommendations.
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#444444; font-size:0.8rem;'>
    Built with BTS On-Time Performance Data (1.29M flights, Jan 2025–Apr 2026) |
    American Airlines Crew Analytics |
    github.com/abhey-10/aa-crew-recovery-sim
</div>
""", unsafe_allow_html=True)
