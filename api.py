from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import requests
import anthropic
import os
import pickle

app = FastAPI(title="AA Crew Recovery Simulator API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Real baselines from BTS data (Jan 2025 – Apr 2026, 1.29M flights) ────────
# These are the exact numbers computed from the full dataset
HUB_BASELINES = {
    'DFW': {
        'avg_daily_flights': 448,
        'avg_normal_delay': 18.9,
        'normal_cancel_rate': 0.26,
        'top_routes': ['LAX', 'PHX', 'MIA', 'LGA', 'LAS', 'ORD', 'AUS', 'CLT', 'MCO', 'SAT'],
    },
    'CLT': {
        'avg_daily_flights': 319,
        'avg_normal_delay': 11.9,
        'normal_cancel_rate': 0.16,
        'top_routes': ['MCO', 'DFW', 'MIA', 'TPA', 'RDU', 'LGA', 'ORD', 'PHL', 'PHX', 'BOS'],
    },
    'MIA': {
        'avg_daily_flights': 177,
        'avg_normal_delay': 15.8,
        'normal_cancel_rate': 0.27,
        'top_routes': ['DFW', 'DCA', 'LGA', 'CLT', 'ORD', 'MCO', 'LAX', 'TPA', 'JFK', 'PHL'],
    },
    'ORD': {
        'avg_daily_flights': 154,
        'avg_normal_delay': 20.4,
        'normal_cancel_rate': 0.69,
        'top_routes': ['DFW', 'MIA', 'CLT', 'LAX', 'PHX', 'LGA', 'PHL', 'DCA', 'MCO', 'BOS'],
    },
    'PHL': {
        'avg_daily_flights': 120,
        'avg_normal_delay': 13.2,
        'normal_cancel_rate': 0.32,
        'top_routes': ['DFW', 'CLT', 'ORD', 'MCO', 'MIA', 'PHX', 'LAX', 'BOS', 'TPA', 'FLL'],
    },
}

# Real route daily averages from dataset (flights per day per route from each hub)
ROUTE_DAILY_AVGS = {
    'DFW': {
        'LAX': 12.7, 'PHX': 12.5, 'MIA': 11.7, 'LGA': 11.5, 'LAS': 11.3,
        'ORD': 11.2, 'AUS': 10.1, 'CLT': 10.0, 'MCO': 9.9, 'SAT': 9.7,
        'DCA': 9.5, 'BOS': 8.8, 'SFO': 8.5, 'DEN': 8.2, 'ATL': 7.9,
        'BNA': 7.5, 'JFK': 7.2, 'SEA': 6.8, 'PHL': 6.5,
    },
    'CLT': {
        'MCO': 10.5, 'DFW': 10.0, 'MIA': 9.1, 'TPA': 8.9, 'LGA': 8.2,
        'ORD': 8.2, 'PHL': 8.1, 'PHX': 8.1, 'BOS': 7.6, 'LAX': 7.4,
        'DCA': 7.1, 'ATL': 6.8, 'DEN': 6.5,
    },
    'MIA': {
        'DFW': 11.7, 'DCA': 9.9, 'LGA': 9.7, 'CLT': 9.1, 'ORD': 8.4,
        'MCO': 8.4, 'LAX': 7.6, 'TPA': 7.2, 'JFK': 7.1, 'PHL': 6.9,
        'BOS': 6.5, 'ATL': 6.2,
    },
    'ORD': {
        'DFW': 11.1, 'MIA': 8.4, 'CLT': 8.2, 'LAX': 8.1, 'PHX': 8.1,
        'LGA': 8.1, 'PHL': 7.6, 'DCA': 6.5, 'MCO': 5.4, 'BOS': 4.7,
        'ATL': 4.5, 'DEN': 4.2,
    },
    'PHL': {
        'DFW': 8.4, 'CLT': 8.1, 'ORD': 7.6, 'MCO': 7.1, 'MIA': 6.9,
        'PHX': 6.3, 'LAX': 6.0, 'BOS': 5.9, 'TPA': 4.6, 'ATL': 4.2,
        'DEN': 3.8,
    },
}

# Daily outbound flights per destination airport (for cascade calculation)
DEST_DAILY_OUTBOUND = {
    'DFW': 448, 'CLT': 319, 'MIA': 177, 'ORD': 154, 'PHX': 153,
    'PHL': 120, 'LAX': 81, 'DCA': 76, 'MCO': 53, 'LGA': 46,
    'BOS': 44, 'LAS': 39, 'JFK': 39, 'TPA': 39, 'AUS': 32,
    'SFO': 32, 'RDU': 27, 'SAN': 26, 'BNA': 24, 'DEN': 24,
    'ATL': 22, 'SAT': 18, 'SEA': 16, 'FLL': 14,
}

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
    'TPA': {'lat': 27.9755, 'lon': -82.5332, 'city': 'Tampa'},
    'RDU': {'lat': 35.8801, 'lon': -78.7880, 'city': 'Raleigh-Durham'},
}

# ── Load ML model ─────────────────────────────────────────────────────────────
try:
    rf_model = joblib.load('disruption_model.pkl')
    feature_cols = joblib.load('feature_cols.pkl')
    ML_AVAILABLE = True
    print("ML model loaded successfully!")
except Exception as e:
    ML_AVAILABLE = False
    print(f"ML model not available: {e}")

print("API ready!")


# ── Simulation ────────────────────────────────────────────────────────────────
def run_simulation(hub, disruption_pct):
    baseline = HUB_BASELINES.get(hub, HUB_BASELINES['DFW'])
    avg_daily = baseline['avg_daily_flights']
    avg_normal_delay = baseline['avg_normal_delay']

    disrupted_flights = int(avg_daily * (disruption_pct / 100))
    flights_operating = int(avg_daily - disrupted_flights)

    # Calibrated quadratic delay multiplier
    delay_multiplier = 1 + ((disruption_pct / 100) ** 2) * 140
    estimated_delay = avg_normal_delay * delay_multiplier

    # Cascade calculation
    route_avgs = ROUTE_DAILY_AVGS.get(hub, {})
    cascade = {}
    for dest, daily_avg_route in route_avgs.items():
        direct_cancelled = daily_avg_route * (disruption_pct / 100)
        if direct_cancelled < 0.1:
            continue
        dest_daily = DEST_DAILY_OUTBOUND.get(dest, 20)
        secondary = dest_daily * (disruption_pct / 100) * 0.283
        cascade[dest] = {
            'airport': dest,
            'city': AIRPORT_COORDS.get(dest, {}).get('city', dest),
            'lat': AIRPORT_COORDS.get(dest, {}).get('lat', 0),
            'lon': AIRPORT_COORDS.get(dest, {}).get('lon', 0),
            'direct': round(direct_cancelled, 1),
            'secondary': round(secondary, 1),
            'impact': round(direct_cancelled + secondary, 1),
        }

    cascade_list = sorted(cascade.values(), key=lambda x: x['impact'], reverse=True)
    cascade_list = [c for c in cascade_list if c['impact'] >= 0.5]

    total_cascade = sum(c['impact'] for c in cascade_list)
    total_secondary = sum(c['secondary'] for c in cascade_list)

    direct_cancel_cost = disrupted_flights * 15000
    cascade_cancel_cost = total_secondary * 15000
    delay_cost = flights_operating * estimated_delay * 100
    passengers_affected = disrupted_flights * 150
    rebooking_cost = passengers_affected * 200
    crew_repositioning = disrupted_flights * 6 * 500
    total_cost = direct_cancel_cost + cascade_cancel_cost + delay_cost + rebooking_cost + crew_repositioning

    cascade_multiplier = (disrupted_flights + total_cascade) / disrupted_flights if disrupted_flights > 0 else 0
    top_affected = [c['airport'] for c in cascade_list[:5]]

    return {
        'hub': hub,
        'disruption_pct': disruption_pct,
        'avg_daily_flights': avg_daily,
        'avg_normal_delay': avg_normal_delay,
        'disrupted_flights': disrupted_flights,
        'flights_operating': flights_operating,
        'estimated_delay': round(estimated_delay),
        'passengers_affected': passengers_affected,
        'downstream_airports_affected': len(cascade_list),
        'total_cascade_flights': round(total_cascade),
        'total_network_impact': disrupted_flights + round(total_cascade),
        'cascade_multiplier': round(cascade_multiplier, 2),
        'top_affected_airports': top_affected,
        'cascade_map': cascade_list[:15],
        'direct_cancel_cost': direct_cancel_cost,
        'cascade_cancel_cost': cascade_cancel_cost,
        'delay_cost': delay_cost,
        'rebooking_cost': rebooking_cost,
        'crew_repositioning': crew_repositioning,
        'total_cost': total_cost,
        'hub_lat': AIRPORT_COORDS.get(hub, {}).get('lat', 0),
        'hub_lon': AIRPORT_COORDS.get(hub, {}).get('lon', 0),
        'hub_city': AIRPORT_COORDS.get(hub, {}).get('city', hub),
    }


# ── Weather ───────────────────────────────────────────────────────────────────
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
    except Exception:
        return {
            'temperature': 65, 'wind_speed': '10 mph',
            'short_forecast': 'Data unavailable',
            'precipitation_chance': 0,
            'has_winter_storm': False, 'has_thunderstorm': False,
        }


# ── ML Prediction ─────────────────────────────────────────────────────────────
def predict_disruption(hub, month, day_of_week):
    if not ML_AVAILABLE:
        return {'prediction': 'Low', 'prob_low': 70.0, 'prob_moderate': 20.0, 'prob_high': 10.0}

    # Use hardcoded recent rolling averages (from end of dataset Apr 2026)
    rolling_cancel_rates = {'DFW': 2.1, 'CLT': 0.8, 'MIA': 1.2, 'ORD': 2.3, 'PHL': 1.5}
    rolling_weather = {'DFW': 45.2, 'CLT': 18.3, 'MIA': 22.1, 'ORD': 38.7, 'PHL': 28.4}

    row = {
        'month': month,
        'day_of_week': day_of_week,
        'is_weekend': 1 if day_of_week >= 5 else 0,
        'is_winter': 1 if month in [12, 1, 2] else 0,
        'is_summer': 1 if month in [6, 7, 8] else 0,
        'rolling_7day_cancel_rate': rolling_cancel_rates.get(hub, 1.5),
        'rolling_7day_weather_delay': rolling_weather.get(hub, 25.0),
        'hub_DFW': 1 if hub == 'DFW' else 0,
        'hub_CLT': 1 if hub == 'CLT' else 0,
        'hub_MIA': 1 if hub == 'MIA' else 0,
        'hub_ORD': 1 if hub == 'ORD' else 0,
        'hub_PHL': 1 if hub == 'PHL' else 0,
    }

    import pandas as pd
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


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "AA Crew Recovery Simulator API is running", "version": "2.0"}


@app.get("/simulate/{hub}/{disruption_pct}")
def simulate(hub: str, disruption_pct: float):
    return run_simulation(hub, disruption_pct)


@app.get("/weather/{hub}")
def weather(hub: str):
    return get_weather(hub)


@app.get("/predict/{hub}/{month}/{day_of_week}")
def predict(hub: str, month: int, day_of_week: int):
    return predict_disruption(hub, month, day_of_week)


@app.get("/hubs")
def get_hubs():
    return {"hubs": [
        {"code": "DFW", "city": "Dallas/Fort Worth", "lat": 32.8998, "lon": -97.0403},
        {"code": "CLT", "city": "Charlotte", "lat": 35.2140, "lon": -80.9431},
        {"code": "MIA", "city": "Miami", "lat": 25.7959, "lon": -80.2870},
        {"code": "ORD", "city": "Chicago", "lat": 41.9742, "lon": -87.9073},
        {"code": "PHL", "city": "Philadelphia", "lat": 39.8729, "lon": -75.2437},
    ]}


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
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return {"briefing": "AI briefing unavailable — API key not configured."}

        prompt = (
            "You are generating a scenario-analysis operational briefing for an independent "
            "airline-operations analytics prototype. The prototype studies American Airlines "
            "hub operations using public BTS flight data. It is not an official American "
            "Airlines system and was not commissioned, operated, or endorsed by American "
            "Airlines.\n\n"
            "Generate a structured crew recovery briefing using ONLY the data provided below.\n\n"
            f"HUB: {req.hub} | SCENARIO SEVERITY: {req.disruption_pct}% crew disruption "
            "(a hypothetical scenario input, not a live event)\n"
            f"Flights cancelled: {req.disrupted_flights} | Operating: {req.flights_operating}\n"
            f"Avg delay: {req.estimated_delay} min | Passengers: {req.passengers_affected:,}\n"
            f"Network impact: {req.total_network_impact} flights | Cascade multiplier: {req.cascade_multiplier}x\n"
            f"Most vulnerable downstream airports: {', '.join(req.top_affected_airports)}\n"
            f"Cost breakdown — Direct cancellation: ${req.direct_cancel_cost:,.0f}, "
            f"Cascade cancellation: ${req.cascade_cancel_cost:,.0f}, Delay: ${req.delay_cost:,.0f}, "
            f"Passenger rebooking: ${req.rebooking_cost:,.0f}, Crew repositioning: ${req.crew_repositioning:,.0f}\n"
            f"Total estimated cost: ${req.total_cost:,.0f}\n\n"
            f"WEATHER: {req.weather_forecast}, {req.weather_temp}F, {req.weather_precip}% precip\n"
            f"Winter storm: {'YES' if req.has_winter_storm else 'No'} | "
            f"Thunderstorm: {'YES' if req.has_thunderstorm else 'No'}\n\n"
            "STRICT DATA RULES (follow exactly):\n"
            "- Use only quantitative values explicitly provided above. Never invent, estimate, "
            "interpolate, or infer a number that is not present in this data — this includes "
            "dollar figures, percentages, crew counts, capacity numbers, thresholds, or "
            "probabilities.\n"
            "- If a quantitative claim would be useful but is not available above, say plainly "
            "that this system does not calculate that metric. Do not approximate it instead.\n"
            "- Keep observed/model-generated values, the scenario assumption, and your own "
            "qualitative interpretation clearly distinct from one another.\n"
            "- Avoid unsupported certainty (e.g. 'requiring immediate coordinated recovery'). "
            "Prefer language such as 'the scenario indicates elevated recovery pressure' or "
            "'coordinated recovery planning may be warranted'.\n"
            "- Avoid promotional or overconfident language such as 'industry-leading', "
            "'production-ready', 'guaranteed', 'optimal', or 'real-time operational command'. "
            "Prefer 'scenario simulation', 'historically calibrated', 'estimated', 'simulated', "
            "'prototype', and 'decision support'.\n\n"
            "Generate exactly four sections:\n"
            "SITUATION SUMMARY — 2-3 sentences describing the scenario\n"
            "RISK ASSESSMENT — 3-4 risk factors, citing only figures given above\n"
            "RECOMMENDED ACTIONS — 4-5 prioritized, qualitative actions; reference numbers only "
            "from the data above, never fabricate new ones\n"
            "GOVERNANCE NOTE — output exactly this sentence, unchanged: \"All crew reassignment, "
            "cancellation, and network recovery decisions generated by this prototype require "
            "review and explicit authorization by qualified airline operations personnel.\"\n\n"
            "Direct, professional, analytical tone. Start with SITUATION SUMMARY."
        )

        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"briefing": message.content[0].text}
    except Exception as e:
        return {"briefing": f"Briefing unavailable: {str(e)}"}
