import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="AA Crew Recovery Simulator",
    page_icon="✈️",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────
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
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #CC0000;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #aaaaaa;
        margin-top: 5px;
    }
    .insight-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-left: 4px solid #CC0000;
        border-radius: 8px;
        padding: 15px 20px;
        margin: 10px 0;
        color: #ffffff;
    }
    .stSlider > div > div > div { background-color: #CC0000; }

    /* News ticker */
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

# ── Simulation function ───────────────────────────────────
def run_simulation(hub, disruption_pct, aa):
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
    delay_multiplier = 1 + (disruption_pct / 100) * 5
    estimated_delay = avg_normal_delay * delay_multiplier

    route_daily_avg = hub_flights.groupby('DEST').size() / total_days
    cascade = {}
    for dest, daily_avg_route in route_daily_avg.items():
        direct_cancelled = daily_avg_route * (disruption_pct / 100)
        if direct_cancelled < 0.1:
            continue
        dest_outbound = aa[aa['ORIGIN'] == dest]
        dest_daily_flights = len(dest_outbound) / total_days
        secondary = dest_daily_flights * (disruption_pct / 100) * 0.15
        cascade[dest] = {
            'direct_cancelled': round(direct_cancelled, 1),
            'secondary_cancelled': round(secondary, 1),
            'total_impact': round(direct_cancelled + secondary, 1)
        }

    cascade_df = pd.DataFrame(cascade).T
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
    top_affected = cascade_df.head(5).index.tolist()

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
        'top_affected_airports': top_affected,
        'cascade_df': cascade_df,
        'direct_cancel_cost': direct_cancel_cost,
        'cascade_cancel_cost': cascade_cancel_cost,
        'delay_cost': delay_cost_hub,
        'rebooking_cost': rebooking_cost,
        'crew_repositioning': crew_repositioning,
        'total_cost': total_cost,
        'top_routes': top_routes
    }

# ── Build News Ticker ─────────────────────────────────────
def build_ticker_html(result):
    hub = result['hub']
    pct = result['disruption_pct']
    cascade_df = result['cascade_df']

    items = []
    items.append(
        f'<span class="ticker-item"><span class="tag-red">{hub}</span> '
        f'{result["disrupted_flights"]} flights cancelled &middot; '
        f'{pct}% crew disruption modeled &middot; '
        f'avg delay {result["estimated_delay"]} min '
        f'(normal: {result["avg_normal_delay"]:.0f} min)</span>'
    )

    for dest, row in cascade_df.head(5).iterrows():
        impact = row['total_impact']
        tag = 'tag-red' if impact >= 5 else 'tag-amber' if impact >= 2 else 'tag-green'
        items.append(
            f'<span class="ticker-item"><span class="{tag}">{dest}</span> '
            f'projected {impact:.1f} affected flights from {hub} cascade</span>'
        )

    items.append(
        f'<span class="ticker-item"><span class="tag-amber">CASCADE</span> '
        f'multiplier {result["cascade_multiplier"]}x &middot; '
        f'total network impact {result["total_network_impact"]} flights &middot; '
        f'{result["downstream_airports_affected"]} airports affected</span>'
    )

    items.append(
        f'<span class="ticker-item"><span class="tag-green">COST</span> '
        f'total estimated impact ${result["total_cost"]:,.0f} &middot; '
        f'{result["passengers_affected"]:,} passengers affected</span>'
    )

    items_html = "".join(items)
    # duplicate for seamless loop
    html = f"""
    <div class="ticker-wrap">
        <div class="ticker-move">
            {items_html}
            {items_html}
        </div>
    </div>
    """
    return html

# ── Build Satellite-style US Map ──────────────────────────
def build_map(result):
    hub = result['hub']
    cascade_df = result['cascade_df']

    map_data = []

    if hub in AIRPORT_COORDS:
        map_data.append({
            'airport': hub,
            'city': AIRPORT_COORDS[hub]['city'],
            'lat': AIRPORT_COORDS[hub]['lat'],
            'lon': AIRPORT_COORDS[hub]['lon'],
            'impact': result['disrupted_flights'],
            'type': 'HUB',
        })

    for dest in cascade_df.index:
        if dest in AIRPORT_COORDS:
            impact = cascade_df.loc[dest, 'total_impact']
            map_data.append({
                'airport': dest,
                'city': AIRPORT_COORDS[dest]['city'],
                'lat': AIRPORT_COORDS[dest]['lat'],
                'lon': AIRPORT_COORDS[dest]['lon'],
                'impact': impact,
                'type': 'AFFECTED',
            })

    map_df = pd.DataFrame(map_data)

    fig = go.Figure()

    hub_lat = AIRPORT_COORDS[hub]['lat']
    hub_lon = AIRPORT_COORDS[hub]['lon']

    # Animated-looking arcs from hub to affected airports
    for _, row in map_df[map_df['type'] == 'AFFECTED'].iterrows():
        impact = row['impact']
        width = min(max(impact * 0.6, 1), 4)
        color = 'rgba(255,68,68,0.55)' if impact >= 5 else 'rgba(245,166,35,0.45)' if impact >= 2 else 'rgba(90,160,220,0.35)'
        fig.add_trace(go.Scattergeo(
            lon=[hub_lon, row['lon']],
            lat=[hub_lat, row['lat']],
            mode='lines',
            line=dict(width=width, color=color),
            showlegend=False,
            hoverinfo='skip'
        ))

    # Affected airports
    affected = map_df[map_df['type'] == 'AFFECTED']
    if len(affected) > 0:
        fig.add_trace(go.Scattergeo(
            lon=affected['lon'],
            lat=affected['lat'],
            mode='markers',
            marker=dict(
                size=[max(8, min(i * 2, 28)) for i in affected['impact']],
                color=affected['impact'],
                colorscale=[[0, '#5a9fe0'], [0.5, '#F5A623'], [1, '#FF4444']],
                opacity=0.85,
                line=dict(color='white', width=1),
                showscale=False
            ),
            text=affected.apply(
                lambda r: f"{r['airport']}<br>{r['city']}<br>Impact: {r['impact']:.1f} flights",
                axis=1
            ),
            hoverinfo='text',
            name='Affected Airports'
        ))

    # Hub airport
    hub_data = map_df[map_df['type'] == 'HUB']
    fig.add_trace(go.Scattergeo(
        lon=hub_data['lon'],
        lat=hub_data['lat'],
        mode='markers+text',
        marker=dict(
            size=28,
            color='#FF4444',
            symbol='star',
            line=dict(color='white', width=2)
        ),
        text=hub_data['airport'],
        textposition='top center',
        textfont=dict(color='white', size=13, family='Arial Black'),
        hovertext=hub_data.apply(
            lambda r: f"{r['airport']} \u2014 DISRUPTION HUB<br>Cancelled: {r['impact']} flights",
            axis=1
        ),
        hoverinfo='text',
        name='Disruption Hub'
    ))

    fig.update_layout(
        geo=dict(
            scope='usa',
            projection_type='albers usa',
            showland=True,
            landcolor='#1d2b1f',
            showocean=True,
            oceancolor='#0a1622',
            showlakes=True,
            lakecolor='#0a1622',
            showcountries=True,
            countrycolor='#3a4a3a',
            showsubunits=True,
            subunitcolor='#2e3d2e',
            showrivers=False,
            bgcolor='#0a0a0a',
            resolution=50,
        ),
        paper_bgcolor='#0a0a0a',
        plot_bgcolor='#0a0a0a',
        margin=dict(l=0, r=0, t=0, b=0),
        height=480,
        showlegend=False
    )

    return fig

# ── Build cost chart ──────────────────────────────────────
def build_cost_chart(result):
    categories = [
        'Direct\nCancellations',
        'Cascade\nCancellations',
        'Delays',
        'Passenger\nRebooking',
        'Crew\nRepositioning'
    ]
    values = [
        result['direct_cancel_cost'],
        result['cascade_cancel_cost'],
        result['delay_cost'],
        result['rebooking_cost'],
        result['crew_repositioning']
    ]
    colors = ['#CC0000', '#FF4444', '#FF6B35', '#FF8C42', '#FFA552']

    fig = go.Figure(go.Bar(
        x=categories,
        y=values,
        marker_color=colors,
        text=[f'${v/1e6:.2f}M' for v in values],
        textposition='outside',
        textfont=dict(color='white', size=11)
    ))

    fig.update_layout(
        paper_bgcolor='#0a0a0a',
        plot_bgcolor='#1a1a2e',
        font=dict(color='white'),
        yaxis=dict(gridcolor='#333333', tickformat='$,.0f'),
        xaxis=dict(gridcolor='#333333'),
        margin=dict(l=20, r=20, t=20, b=20),
        height=300
    )
    return fig

# ── Build cascade chart ───────────────────────────────────
def build_cascade_chart(result):
    cascade_df = result['cascade_df'].head(10).copy()
    cascade_df = cascade_df.sort_values('total_impact')

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=cascade_df.index, x=cascade_df['direct_cancelled'],
        name='Direct', orientation='h', marker_color='#CC0000'
    ))
    fig.add_trace(go.Bar(
        y=cascade_df.index, x=cascade_df['secondary_cancelled'],
        name='Secondary', orientation='h', marker_color='#FF6B35'
    ))

    fig.update_layout(
        barmode='stack',
        paper_bgcolor='#0a0a0a',
        plot_bgcolor='#1a1a2e',
        font=dict(color='white'),
        xaxis=dict(gridcolor='#333333', title='Flights Affected'),
        yaxis=dict(gridcolor='#333333'),
        legend=dict(bgcolor='#1a1a2e', bordercolor='#333333'),
        margin=dict(l=20, r=20, t=20, b=20),
        height=300
    )
    return fig

# ══════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════

aa = load_data()

# ── Header ────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 10px 0 20px;'>
    <h1 style='color:#CC0000; font-size:2.5rem; margin:0;'>
        ✈️ AA Crew Recovery Simulator
    </h1>
    <p style='color:#888888; font-size:1rem; margin-top:8px;'>
        Model the cascading impact of crew disruptions across the American Airlines network
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar controls ──────────────────────────────────────
with st.sidebar:
    st.markdown("### \u2699\ufe0f Simulation Controls")
    st.markdown("---")

    hub = st.selectbox(
        "Select Hub Airport",
        options=['DFW', 'CLT', 'MIA', 'ORD', 'PHL'],
        format_func=lambda x: f"{x} \u2014 {AIRPORT_COORDS[x]['city']}"
    )

    disruption_pct = st.slider(
        "Crew Disruption Level (%)",
        min_value=5, max_value=50, value=20, step=5,
        help="Percentage of crew unavailable due to weather or other disruption"
    )

    st.markdown("---")

    if disruption_pct <= 10:
        severity, severity_color = "\U0001F7E2 Minor Disruption", "#27AE60"
    elif disruption_pct <= 25:
        severity, severity_color = "\U0001F7E1 Moderate Storm", "#F39C12"
    else:
        severity, severity_color = "\U0001F534 Major Disruption", "#CC0000"

    st.markdown(f"""
    <div style='text-align:center; padding:10px; background:#1a1a2e;
                border-radius:8px; border: 1px solid {severity_color}'>
        <span style='color:{severity_color}; font-weight:bold;'>{severity}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='color:#666666; font-size:0.75rem;'>
        <b>Data Source:</b> BTS Airline On-Time Performance<br>
        <b>Period:</b> January 2024<br>
        <b>Carrier:</b> American Airlines (AA)
    </div>
    """, unsafe_allow_html=True)

# ── Run simulation ────────────────────────────────────────
result = run_simulation(hub, disruption_pct, aa)

# ── News Ticker ───────────────────────────────────────────
st.markdown(build_ticker_html(result), unsafe_allow_html=True)

# ── Metric cards ──────────────────────────────────────────
st.markdown("### \U0001F4CA Impact Summary")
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
st.markdown("### \U0001F5FA\ufe0f Network Disruption Map")
st.plotly_chart(build_map(result), use_container_width=True)

# ── Charts row ────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.markdown("### \U0001F4B0 Cost Breakdown")
    st.plotly_chart(build_cost_chart(result), use_container_width=True)

with col2:
    st.markdown("### \U0001F517 Most Affected Downstream Airports")
    st.plotly_chart(build_cascade_chart(result), use_container_width=True)

# ── Insight box ───────────────────────────────────────────
st.markdown("### \U0001F4A1 Key Insight")
top_airports_str = ', '.join(result['top_affected_airports'])
total_cost_str = f"${result['total_cost']:,.0f}"
cascade_str = f"{result['cascade_multiplier']}x"

st.markdown(f"""
<div class='insight-box'>
    A <b>{disruption_pct}% crew disruption at {hub}</b> doesn't just affect {hub}.
    Every 1 cancelled flight at {hub} results in <b>{cascade_str}</b>
    affected flights across the network. The most vulnerable downstream airports are
    <b>{top_airports_str}</b>.
    Total estimated cost to American Airlines: <b>{total_cost_str}</b>.
</div>
""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#444444; font-size:0.8rem;'>
    Built with BTS On-Time Performance Data |
    American Airlines Crew Analytics |
    github.com/abhey-10/aa-crew-recovery-sim
</div>
""", unsafe_allow_html=True)
