from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import requests
import anthropic
import os
from typing import Optional

app = FastAPI(title="AA Crew Recovery Simulator API")

# Allow React frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Airport coordinates
AIRPORT_COORDS = {
    'DFW': {'lat': 32.8998, 'lon': -97.0403, 'city': 'Dallas/Fort Worth'},
    'CLT': {'lat': 35.2140, 'lon': -80.9431, 'city': 'Charlotte'},
    'MIA': {'lat': 25.7959, 'lon': -80.2870, 'city': 'Miami'},
    'ORD': {'lat': 41.9742, 'lon': -87.9073, 'city': 'Chicago'},
    'PHL': {'lat': 39.8729, 'lon': -75.2437, 'city': 'Philadelphia'},
    'LAX': {'lat': 33.9425, 'lon': -118.4081, 'city': 'Los Angeles'},
    'PHX': {'lat': 33.4373, 'lon': -112.0078, 'city': 'Phoenix'},
    'LAS': {'lat': 36.0840, 'lon': -115.1537, 'city': 'Las Vegas'},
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
    'AUS': {'lat': 30.1975, 'lon': -97.6664, 'city': 'Austin'},
    'SAT': {'lat': 29.5337, 'lon': -98.4698, 'city': 'San Antonio'},
}

# Load data and models at startup
print("Loading data...")
aa = pd.read_csv('aa_flights_clean.csv')
aa['FL_DATE'] = pd.to_datetime(aa['FL_DATE'])

print("Loading ML model...")
rf_model = joblib.load('disruption_model.pkl')
feature_cols = joblib.load('feature_cols.pkl')

print("Ready!")


# ── Simulation logic ──────────────────────────────────────
def run_simulation(hub, disruption_pct):
    hub_flights = aa[aa['ORIGIN'] == hub].copy()
    total_days = aa['FL_DATE'].nunique()
    avg_daily = len(hub_flights) / total_days

    daily_cancellations = aa.groupby('FL_DATE')['CANCELLED'].sum()
    normal_days = daily_cancellations[daily_cancellations <= 50].index
    hub_normal = hub_flights[hub_flights['FL_DATE'].isin(normal_days)]
    avg_normal_delay = hub_normal[hub_normal['CANCELLED']==0]['DEP_DELAY'].mean()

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
    total_cost = direct_cancel_cost + cascade_cancel_cost + delay_cost_hub + rebooking_cost + crew_repositioning

    cascade_multiplier = (disrupted_flights + total_cascade) / disrupted_flights if disrupted_flights > 0 else 0
    top_affected = cascade_df.head(5).index.tolist()

    # Build cascade map data
    cascade_map = []
    for dest in cascade_df.head(15).index:
        if dest in AIRPORT_COORDS:
            cascade_map.append({
                'airport': dest,
                'city': AIRPORT_COORDS[dest]['city'],
                'lat': AIRPORT_COORDS[dest]['lat'],
                'lon': AIRPORT_COORDS[dest]['lon'],
                'impact': cascade_df.loc[dest, 'total_impact'],
                'direct': cascade_df.loc[dest, 'direct_cancelled'],
                'secondary': cascade_df.loc[dest, 'secondary_cancelled'],
            })

    return {
        'hub': hub,
        'disruption_pct': disruption_pct,
        'avg_daily_flights': round(avg_daily),
        'avg_normal_delay': round(float(avg_normal_delay), 1),
        'disrupted_flights': disrupted_flights,
        'flights_operating': flights_operating,
        'estimated_delay': round(float(estimated_delay)),
        'passengers_affected': passengers_affected,
        'downstream_airports_affected': len(cascade_df),
        'total_cascade_flights': round(total_cascade),
        'total_network_impact': disrupted_flights + round(total_cascade),
        'cascade_multiplier': round(float(cascade_multiplier), 2),
        'top_affected_airports': top_affected,
        'cascade_map': cascade_map,
        'direct_cancel_cost': direct_cancel_cost,
        'cascade_cancel_cost': cascade_cancel_cost,
        'delay_cost': float(delay_cost_hub),
        'rebooking_cost': rebooking_cost,
        'crew_repositioning': crew_repositioning,
        'total_cost': float(total_cost),
        'hub_lat': AIRPORT_COORDS.get(hub, {}).get('lat', 0),
        'hub_lon': AIRPORT_COORDS.get(hub, {}).get('lon', 0),
        'hub_city': AIRPORT_COORDS.get(hub, {}).get('city', hub),
    }


# ── Weather fetch ─────────────────────────────────────────
def get_weather(hub):
    coords = AIRPORT_COORDS.get(hub)
    if not coords:
        return {'error': 'Hub not found'}
    try:
        headers = {'User-Agent': 'AA-Crew-Recovery-Simulator'}
        points = requests.get(
            f"https://api.weather.gov/points/{coords['lat']},{coords['lon']}",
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
    except Exception as e:
        return {
            'temperature': 65, 'wind_speed': '10 mph',
            'short_forecast': 'Data unavailable',
            'precipitation_chance': 0,
            'has_winter_storm': False, 'has_thunderstorm': False,
        }


# ── ML prediction ─────────────────────────────────────────
def predict_disruption(hub, month, day_of_week):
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

    X = pd.DataFrame([row])[feature_cols]
    prediction = rf_model.predict(X)[0]
    proba = rf_model.predict_proba(X)[0]
    prob_dict = dict(zip(rf_model.classes_, proba))

    return {
        'prediction': prediction,
        'prob_low': round(prob_dict.get('Low', 0) * 100, 1),
        'prob_moderate': round(prob_dict.get('Moderate', 0) * 100, 1),
        'prob_high': round(prob_dict.get('High', 0) * 100, 1),
    }


# ── API Routes ────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "AA Crew Recovery Simulator API is running"}


@app.get("/simulate/{hub}/{disruption_pct}")
def simulate(hub: str, disruption_pct: float):
    return run_simulation(hub, disruption_pct)


@app.get("/weather/{hub}")
def weather(hub: str):
    return get_weather(hub)


@app.get("/predict/{hub}/{month}/{day_of_week}")
def predict(hub: str, month: int, day_of_week: int):
    return predict_disruption(hub, month, day_of_week)


class BriefingRequest(BaseModel):
    hub: str
    disruption_pct: float
    disrupted_flights: int
    flights_operating: int
    estimated_delay: int
    passengers_affected: int
    total_network_impact: int
    cascade_multiplier: float
    top_affected_airports: list
    direct_cancel_cost: float
    cascade_cancel_cost: float
    delay_cost: float
    rebooking_cost: float
    crew_repositioning: float
    total_cost: float
    weather_forecast: str
    weather_temp: int
    weather_precip: int
    has_winter_storm: bool
    has_thunderstorm: bool


@app.post("/briefing")
def generate_briefing(req: BriefingRequest):
    try:
        prompt = (
            "You are an AI system supporting American Airlines crew strategy operations.\n\n"
            "Generate a structured operational crew recovery briefing.\n\n"
            f"HUB: {req.hub} | DISRUPTION: {req.disruption_pct}%\n"
            f"Flights cancelled: {req.disrupted_flights} | Operating: {req.flights_operating}\n"
            f"Avg delay: {req.estimated_delay} min | Passengers: {req.passengers_affected:,}\n"
            f"Network impact: {req.total_network_impact} flights | Cascade: {req.cascade_multiplier}x\n"
            f"Most vulnerable: {', '.join(req.top_affected_airports)}\n"
            f"Total cost: ${req.total_cost:,.0f}\n\n"
            f"WEATHER: {req.weather_forecast}, {req.weather_temp}F, {req.weather_precip}% precip\n"
            f"Winter storm: {'YES' if req.has_winter_storm else 'No'} | "
            f"Thunderstorm: {'YES' if req.has_thunderstorm else 'No'}\n\n"
            "Generate exactly four sections:\n"
            "SITUATION SUMMARY — 2-3 sentences\n"
            "RISK ASSESSMENT — 3-4 quantified risk factors\n"
            "RECOMMENDED ACTIONS — 4-5 prioritized actions with specific numbers\n"
            "GOVERNANCE NOTE — one sentence about human review requirement\n\n"
            "Direct, professional tone. Start with SITUATION SUMMARY."
        )

        client = anthropic.Anthropic()
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"briefing": message.content[0].text}
    except Exception as e:
        return {"briefing": f"Briefing unavailable: {str(e)}"}


@app.get("/hubs")
def get_hubs():
    return {
        "hubs": [
            {"code": "DFW", "city": "Dallas/Fort Worth", "lat": 32.8998, "lon": -97.0403},
            {"code": "CLT", "city": "Charlotte", "lat": 35.2140, "lon": -80.9431},
            {"code": "MIA", "city": "Miami", "lat": 25.7959, "lon": -80.2870},
            {"code": "ORD", "city": "Chicago", "lat": 41.9742, "lon": -87.9073},
            {"code": "PHL", "city": "Philadelphia", "lat": 39.8729, "lon": -75.2437},
        ]
    }