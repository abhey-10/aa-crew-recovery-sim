import streamlit as st
import pandas as pd
import streamlit.components.v1 as components

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Crew Recovery Simulator | Americana Airlines OCC",
    page_icon=":material/flight:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Hide default streamlit chrome for a more "OCC" feel ──
st.markdown("""
<style>
    .block-container { padding-top: 0.5rem; padding-bottom: 0; max-width: 100% !important; }
    #MainMenu, header, footer { visibility: hidden; }
    iframe { display: block; }
</style>
""", unsafe_allow_html=True)

# ── Airport coordinates (for map positioning) ────────────
AIRPORT_INFO = {
    'DFW': {'city': 'Dallas/Fort Worth', 'x': 130, 'y': 100},
    'CLT': {'city': 'Charlotte', 'x': 360, 'y': 80},
    'MIA': {'city': 'Miami', 'x': 310, 'y': 170},
    'ORD': {'city': 'Chicago', 'x': 280, 'y': 60},
    'PHL': {'city': 'Philadelphia', 'x': 380, 'y': 55},
    'LAX': {'city': 'Los Angeles', 'x': 60, 'y': 110},
    'PHX': {'city': 'Phoenix', 'x': 90, 'y': 130},
    'LAS': {'city': 'Las Vegas', 'x': 70, 'y': 95},
    'SAT': {'city': 'San Antonio', 'x': 150, 'y': 150},
    'AUS': {'city': 'Austin', 'x': 160, 'y': 140},
    'MCO': {'city': 'Orlando', 'x': 380, 'y': 175},
    'DCA': {'city': 'Washington DC', 'x': 400, 'y': 75},
    'BOS': {'city': 'Boston', 'x': 430, 'y': 45},
    'LGA': {'city': 'New York LGA', 'x': 415, 'y': 60},
    'JFK': {'city': 'New York JFK', 'x': 418, 'y': 62},
    'SFO': {'city': 'San Francisco', 'x': 45, 'y': 90},
    'SEA': {'city': 'Seattle', 'x': 55, 'y': 40},
    'DEN': {'city': 'Denver', 'x': 130, 'y': 80},
    'ATL': {'city': 'Atlanta', 'x': 340, 'y': 130},
    'BNA': {'city': 'Nashville', 'x': 320, 'y': 110},
    'MEM': {'city': 'Memphis', 'x': 290, 'y': 120},
    'ABQ': {'city': 'Albuquerque', 'x': 100, 'y': 110},
    'SLC': {'city': 'Salt Lake City', 'x': 85, 'y': 75},
    'IAH': {'city': 'Houston', 'x': 175, 'y': 165},
    'ONT': {'city': 'Ontario CA', 'x': 55, 'y': 115},
}

# ── Load data ─────────────────────────────────────────────
@st.cache_data
def load_data():
    aa = pd.read_csv('aa_flights_clean.csv')
    aa['FL_DATE'] = pd.to_datetime(aa['FL_DATE'])
    return aa

# ── Simulation function (same logic as Phase 2) ──────────
def run_simulation(hub, disruption_pct, aa):
    hub_flights = aa[aa['ORIGIN'] == hub].copy()
    total_days = aa['FL_DATE'].nunique()
    avg_daily = len(hub_flights) / total_days

    daily_cancellations = aa.groupby('FL_DATE')['CANCELLED'].sum()
    normal_days = daily_cancellations[daily_cancellations <= 50].index
    hub_normal = hub_flights[hub_flights['FL_DATE'].isin(normal_days)]
    avg_normal_delay = hub_normal[hub_normal['CANCELLED']==0]['DEP_DELAY'].mean()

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
    }

# ── Build dynamic recovery recommendations from cascade_df ─
def build_recommendations(result):
    cascade_df = result['cascade_df']
    recos = []

    if len(cascade_df) > 0:
        top = cascade_df.index[0]
        top_impact = cascade_df.iloc[0]['total_impact']
        top_secondary = cascade_df.iloc[0]['secondary_cancelled']
        est_saving = int(top_impact * 15000)
        recos.append({
            'title': f'Reposition reserve crew toward {top}',
            'rank': 'RANK 1',
            'rank_color': '#3ddc84',
            'detail': f'{top} is the highest-impact downstream airport, projected to absorb '
                      f'{top_impact:.1f} affected flights ({top_secondary:.1f} from crew '
                      f'repositioning shortfalls). Pre-positioning reserve crew here first '
                      f'reduces the largest single point of cascade risk.',
            'impact': f'Addresses ~{top_impact:.1f} flights &middot; est. ${est_saving:,} exposure'
        })

    if len(cascade_df) > 1:
        second = cascade_df.index[1]
        second_impact = cascade_df.iloc[1]['total_impact']
        recos.append({
            'title': f'Monitor {second} for secondary cancellations',
            'rank': 'RANK 2',
            'rank_color': '#f5cd7c',
            'detail': f'{second} is the second most exposed airport with '
                      f'{second_impact:.1f} flights at risk. Recommend flagging '
                      f'inbound/outbound pairings through {second} for early swap '
                      f'consideration before duty-time pressure builds.',
            'impact': f'Addresses ~{second_impact:.1f} flights'
        })

    delay_min = result['estimated_delay']
    recos.append({
        'title': f'Plan for {delay_min} min average delay at {result["hub"]}',
        'rank': 'RANK 3',
        'rank_color': '#f5cd7c',
        'detail': f'At {result["disruption_pct"]}% disruption, operating flights at '
                  f'{result["hub"]} are projected to run ~{delay_min} minutes late on '
                  f'average (vs. {result["avg_normal_delay"]:.0f} min on a normal day). '
                  f'Recommend proactive passenger rebooking communications for the '
                  f'{result["passengers_affected"]:,} affected passengers.',
        'impact': f'{result["passengers_affected"]:,} passengers affected'
    })

    return recos

# ── Build live alerts from result ─────────────────────────
def build_alerts(result):
    hub = result['hub']
    pct = result['disruption_pct']
    cascade_df = result['cascade_df']
    alerts = []

    alerts.append(('NOW', f'<span class="hub">{hub}</span> simulation run: {pct}% crew disruption, '
                           f'{result["disrupted_flights"]} flights cancelled'))
    alerts.append(('NOW', f'Total network impact projected at {result["total_network_impact"]} flights '
                           f'(cascade multiplier {result["cascade_multiplier"]}x)'))

    for i, (dest, row) in enumerate(cascade_df.head(4).iterrows()):
        alerts.append(('NOW', f'<span class="hub">{dest}</span> projected to absorb '
                               f'{row["total_impact"]:.1f} affected flights from {hub} disruption'))

    alerts.append(('NOW', f'Estimated total cost to network: ${result["total_cost"]:,.0f}'))
    alerts.append(('NOW', f'{result["passengers_affected"]:,} passengers require rebooking support'))
    alerts.append(('NOW', f'Recovery recommendation generated for {hub} hub'))

    return alerts[:7]

# ── Render OCC dashboard HTML ─────────────────────────────
def render_occ_dashboard(result, aa):
    hub = result['hub']
    pct = result['disruption_pct']
    cascade_df = result['cascade_df']
    recos = build_recommendations(result)
    alerts = build_alerts(result)

    hub_info = AIRPORT_INFO.get(hub, {'x': 130, 'y': 100, 'city': hub})

    # severity label
    if pct <= 10:
        severity_text = "MINOR DISRUPTION"
        severity_dot = "green"
    elif pct <= 25:
        severity_text = f"MODERATE STORM &mdash; {hub}"
        severity_dot = "amber"
    else:
        severity_text = f"SEVERE DISRUPTION &mdash; {hub}"
        severity_dot = "red"

    # --- timeline bars (derived from real numbers) ---
    disrupted = result['disrupted_flights']
    operating = result['flights_operating']
    total_flights = disrupted + operating
    cancel_pct = (disrupted / total_flights * 100) if total_flights > 0 else 0
    delay_pct_share = min(cancel_pct * 1.3, 100 - cancel_pct)
    onsched_pct_share = max(100 - cancel_pct - delay_pct_share, 0)

    # Recovery timeline: simulate ramp-up of cancellations through the morning,
    # then recovery via reserves in the afternoon
    timeline_rows = ""
    hours = ['05:00','06:00','07:00','08:00','09:00','12:00']
    progression = [0.1, 0.5, 0.8, 0.9, 0.7, 0.3]  # fraction of full disruption realized at each hour
    for h, frac in zip(hours, progression):
        c = cancel_pct * frac
        d = delay_pct_share * frac
        r = 0
        if h in ['08:00','09:00','12:00']:
            r = min(8 + (frac*5), 20)
            c = max(c - r*0.4, 0)
        o = max(100 - c - d - r, 0)
        bars = ""
        left = 0
        if r > 0:
            bars += f'<div class="timeline-bar bar-reserve" style="left:{left}%; width:{r:.0f}%;">reserve</div>'
            left += r
        if o > 0:
            bars += f'<div class="timeline-bar bar-onsched" style="left:{left}%; width:{o:.0f}%;">on sched</div>'
            left += o
        if d > 0:
            bars += f'<div class="timeline-bar bar-delay" style="left:{left}%; width:{d:.0f}%;">delayed</div>'
            left += d
        if c > 0:
            bars += f'<div class="timeline-bar bar-cancel" style="left:{left}%; width:{c:.0f}%;">cancelled</div>'
        timeline_rows += f'''
        <div class="timeline-row">
            <span class="timeline-time">{h}</span>
            <div class="timeline-bar-wrap">{bars}</div>
        </div>'''

    # --- network disruption map nodes ---
    map_nodes_svg = ""
    map_routes_svg = ""
    if hub_info:
        hx, hy = hub_info['x'], hub_info['y']
        map_nodes_svg += f'''
        <circle cx="{hx}" cy="{hy}" r="14" fill="#b3343f" opacity="0.25"/>
        <circle cx="{hx}" cy="{hy}" r="6" fill="#e63946"/>
        <text x="{hx+12}" y="{hy-2}" fill="#eef2f6" font-size="11" font-family="Consolas, monospace" font-weight="600">{hub} &mdash; {disrupted}</text>'''

        for dest, row in cascade_df.head(6).iterrows():
            dinfo = AIRPORT_INFO.get(dest)
            if not dinfo:
                continue
            dx, dy = dinfo['x'], dinfo['y']
            impact = row['total_impact']
            color = '#b3343f' if impact >= 5 else '#d99a2b' if impact >= 2 else '#5a86b8'
            r = min(max(impact * 1.3, 4), 10)
            map_routes_svg += f'<path d="M{hx} {hy} Q {(hx+dx)//2} {(hy+dy)//2 - 20}, {dx} {dy}" stroke="{color}" stroke-width="{min(impact*0.5+0.8, 3):.1f}" fill="none" opacity="0.6"/>'
            map_nodes_svg += f'''
            <circle cx="{dx}" cy="{dy}" r="{r:.0f}" fill="{color}" opacity="0.6"/>
            <text x="{dx+10}" y="{dy+3}" fill="#c2cdd8" font-size="10" font-family="Consolas, monospace">{dest} &mdash; {impact:.0f}</text>'''

    # --- recommendations HTML ---
    recos_html = ""
    for r in recos:
        recos_html += f'''
        <div class="reco-item">
            <div class="reco-title">{r['title']} <span style="color:{r['rank_color']};">{r['rank']}</span></div>
            <div class="reco-detail">{r['detail']}</div>
            <div class="reco-impact">{r['impact']}</div>
        </div>'''

    # --- alerts HTML ---
    alerts_html = ""
    for t, text in alerts:
        alerts_html += f'<div class="alert-item"><span class="alert-time">{t}</span><span class="alert-text">{text}</span></div>'

    # --- ticker text ---
    ticker_text = (
        f'<span class="label-red">{hub}</span> &mdash; {disrupted} flights cancelled, '
        f'{pct}% crew disruption modeled, network impact {result["total_network_impact"]} flights &mdash;&mdash;&mdash; '
        f'<span class="label-amber">CASCADE</span> &mdash; multiplier {result["cascade_multiplier"]}x, '
        f'top exposure: {", ".join(result["top_affected_airports"][:3])} &mdash;&mdash;&mdash; '
        f'<span class="label-green">COST</span> &mdash; total estimated network impact ${result["total_cost"]:,.0f}'
    )

    html = f"""
    <!DOCTYPE html>
    <html><head><style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
        font-family: 'Segoe UI', 'Roboto', Arial, sans-serif;
        background: #0b0e13;
        color: #d6dde5;
    }}
    .topbar {{
        height: 40px; background: #11151c; border-bottom: 1px solid #1f2731;
        display: flex; align-items: center; justify-content: space-between;
        padding: 0 16px; font-size: 11px; color: #8a96a3; letter-spacing: 0.5px;
    }}
    .topbar .brand {{ color: #e63946; font-weight: 600; letter-spacing: 1px; font-size: 12px; }}
    .topbar .status {{ display: flex; gap: 18px; align-items: center; }}
    .dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 5px; }}
    .dot.green {{ background: #3ddc84; }}
    .dot.amber {{ background: #f0b429; }}
    .dot.red {{ background: #e63946; }}

    .hero {{
        position: relative; height: 280px; overflow: hidden;
        background: radial-gradient(ellipse at 30% 20%, rgba(40,60,90,0.35) 0%, transparent 50%),
                    radial-gradient(ellipse at 70% 80%, rgba(30,50,80,0.3) 0%, transparent 55%), #0b0e13;
    }}
    .map-grid {{
        position: absolute; inset: 0;
        background-image: linear-gradient(rgba(80,110,150,0.06) 1px, transparent 1px),
                          linear-gradient(90deg, rgba(80,110,150,0.06) 1px, transparent 1px);
        background-size: 40px 40px; opacity: 0.6;
    }}
    .route {{ stroke: #3a6ea5; stroke-width: 1; fill: none; opacity: 0.3; }}
    .route.active {{ stroke: #e63946; opacity: 0.7; stroke-width: 1.4; }}
    .ghost-plane {{ position: absolute; top: 14%; left: -40%; width: 60%; opacity: 0.06; animation: flyghost 70s linear infinite; }}
    @keyframes flyghost {{ from {{ left: -50%; }} to {{ left: 110%; }} }}
    .cloud-blob {{
        position: absolute; border-radius: 50%;
        background: radial-gradient(circle, rgba(120,150,190,0.10) 0%, transparent 70%);
        filter: blur(6px); animation: driftcloud linear infinite;
    }}
    @keyframes driftcloud {{ from {{ transform: translateX(-10%); }} to {{ transform: translateX(10%); }} }}

    .hero-content {{
        position: relative; z-index: 5; height: 100%; display: flex; flex-direction: column;
        justify-content: center; padding: 0 50px; max-width: 600px;
    }}
    .hero-content .eyebrow {{ font-size: 11px; letter-spacing: 3px; color: #5a86b8; font-weight: 600; margin-bottom: 10px; text-transform: uppercase; }}
    .hero-content h1 {{ font-size: 32px; font-weight: 600; color: #eef2f6; margin-bottom: 8px; line-height: 1.2; }}
    .hero-content h1 span {{ color: #e63946; }}
    .hero-content p {{ font-size: 13px; color: #9aa8b8; line-height: 1.6; max-width: 460px; }}

    .ticker {{
        position: absolute; bottom: 0; left: 0; right: 0; height: 30px;
        background: rgba(17,21,28,0.92); border-top: 1px solid #1f2731;
        display: flex; align-items: center; overflow: hidden; z-index: 6;
        font-size: 11px; color: #8a96a3; font-family: 'Consolas', monospace;
    }}
    .ticker-track {{ display: flex; gap: 50px; white-space: nowrap; animation: ticker 30s linear infinite; padding-left: 20px; }}
    @keyframes ticker {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
    .label-amber {{ color: #f0b429; }}
    .label-red {{ color: #e63946; }}
    .label-green {{ color: #3ddc84; }}

    .dashboard {{ padding: 14px; display: grid; grid-template-columns: 1.3fr 1fr 1fr; gap: 12px; }}
    .panel {{ background: #11151c; border: 1px solid #1f2731; border-radius: 4px; padding: 12px 14px; }}
    .panel-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid #1f2731; }}
    .panel-header h3 {{ font-size: 12px; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; color: #c2cdd8; }}
    .panel-header .tag {{ font-size: 10px; color: #5a86b8; border: 1px solid #2a4a6e; padding: 2px 8px; border-radius: 2px; letter-spacing: 1px; }}

    .timeline {{ display: flex; flex-direction: column; gap: 10px; }}
    .timeline-row {{ display: grid; grid-template-columns: 60px 1fr; align-items: center; gap: 10px; font-size: 11px; }}
    .timeline-time {{ color: #5a86b8; font-family: 'Consolas', monospace; }}
    .timeline-bar-wrap {{ position: relative; height: 18px; background: #1a2128; border-radius: 2px; overflow: hidden; }}
    .timeline-bar {{ position: absolute; top: 0; bottom: 0; border-radius: 2px; font-size: 10px; display: flex; align-items: center; padding-left: 6px; font-weight: 600; letter-spacing: 0.5px; overflow: hidden; white-space: nowrap; }}
    .bar-onsched {{ background: #2f6f4f; color: #c8f0da; }}
    .bar-delay {{ background: #d99a2b; color: #2b1c00; }}
    .bar-cancel {{ background: #b3343f; color: #fbdde0; }}
    .bar-reserve {{ background: #3a6ea5; color: #dbe9fa; }}

    .disruption-map {{ height: 200px; position: relative; background: #0d1117; border-radius: 3px; overflow: hidden; }}

    .reco-list {{ display: flex; flex-direction: column; gap: 10px; }}
    .reco-item {{ font-size: 11px; padding: 10px; background: #161c24; border-radius: 3px; border: 1px solid #1f2731; }}
    .reco-item .reco-title {{ color: #eef2f6; font-weight: 600; margin-bottom: 4px; display: flex; justify-content: space-between; gap: 8px; }}
    .reco-item .reco-detail {{ color: #8a96a3; line-height: 1.5; }}
    .reco-item .reco-impact {{ margin-top: 6px; font-family: 'Consolas', monospace; color: #3ddc84; font-size: 10px; }}

    .cost-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .cost-item {{ background: #161c24; border-radius: 3px; padding: 10px 12px; }}
    .cost-item .cost-label {{ font-size: 10px; color: #8a96a3; letter-spacing: 0.5px; margin-bottom: 4px; }}
    .cost-item .cost-value {{ font-size: 17px; font-weight: 600; color: #eef2f6; font-family: 'Consolas', monospace; }}
    .cost-item .cost-value.red {{ color: #f29ba1; }}
    .cost-bar-wrap {{ margin-top: 8px; height: 5px; background: #1a2128; border-radius: 2px; overflow: hidden; }}
    .cost-bar {{ height: 100%; background: #3a6ea5; }}

    .alert-list {{ display: flex; flex-direction: column; gap: 8px; max-height: 220px; overflow-y: auto; }}
    .alert-item {{ font-size: 11px; padding: 8px 10px; background: #161c24; border-radius: 3px; display: flex; gap: 8px; }}
    .alert-time {{ color: #5a86b8; font-family: 'Consolas', monospace; font-size: 10px; white-space: nowrap; }}
    .alert-text {{ color: #c2cdd8; line-height: 1.4; }}
    .alert-text .hub {{ color: #eef2f6; font-weight: 600; }}

    .span-2 {{ grid-column: span 2; }}
    .span-3 {{ grid-column: span 3; }}
    ::-webkit-scrollbar {{ width: 6px; }}
    ::-webkit-scrollbar-track {{ background: #0d1117; }}
    ::-webkit-scrollbar-thumb {{ background: #2a3644; border-radius: 3px; }}
    </style></head>
    <body>

    <div class="topbar">
        <div class="brand">AMERICANA AIRLINES &middot; OCC &middot; CREW STRATEGY &amp; INTELLIGENCE</div>
        <div class="status">
            <span><span class="dot {severity_dot}"></span>{severity_text}</span>
            <span id="clock" style="color:#c2cdd8; font-family:'Consolas',monospace;">--:--:--Z</span>
        </div>
    </div>

    <div class="hero">
        <div class="map-grid"></div>
        <svg class="ghost-plane" viewBox="0 0 400 120" aria-hidden="true">
            <ellipse cx="200" cy="60" rx="180" ry="16" fill="#ffffff"/>
            <path d="M190 48 L290 5 L310 8 L230 48 Z" fill="#ffffff"/>
            <path d="M190 72 L290 115 L310 112 L230 72 Z" fill="#ffffff"/>
            <path d="M55 50 L10 35 L12 42 L42 58 Z" fill="#ffffff"/>
            <path d="M55 70 L10 85 L12 78 L42 62 Z" fill="#ffffff"/>
            <ellipse cx="255" cy="65" rx="26" ry="14" fill="#ffffff"/>
            <ellipse cx="85" cy="58" rx="18" ry="10" fill="#ffffff"/>
        </svg>
        <div class="cloud-blob" style="width:300px; height:130px; top:10%; left:5%; animation-duration:130s;"></div>
        <div class="cloud-blob" style="width:220px; height:100px; top:55%; left:60%; animation-duration:170s; animation-direction:reverse;"></div>

        <svg style="position:absolute; inset:0; width:100%; height:100%;" viewBox="0 0 600 280" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
            <path d="M40 90 L120 70 L200 90 L230 140 L190 200 L110 220 L50 180 Z" fill="#161c24" stroke="#2a3644" stroke-width="0.5"/>
            <path d="M260 50 L380 40 L460 80 L440 140 L360 160 L290 120 Z" fill="#161c24" stroke="#2a3644" stroke-width="0.5"/>
            <path d="M280 170 L360 165 L390 230 L330 245 L290 210 Z" fill="#161c24" stroke="#2a3644" stroke-width="0.5"/>
            <path d="M120 100 Q 250 30, 380 60" class="route active"/>
            <path d="M120 100 Q 200 180, 320 200" class="route active"/>
            <path d="M120 100 Q 280 160, 440 110" class="route"/>
            <circle cx="120" cy="100" r="5" fill="#e63946"/>
            <text x="130" y="98" fill="#eef2f6" font-size="11" font-family="Consolas, monospace" font-weight="600">{hub}</text>
        </svg>

        <div class="hero-content">
            <div class="eyebrow">Operations Control Center &mdash; Live Simulation Result</div>
            <h1>Crew Recovery <span>Simulator</span></h1>
            <p>
                {hub} &mdash; {pct}% crew disruption modeled. {disrupted} flights cancelled directly,
                {result['total_cascade_flights']} additional flights affected across the network
                (cascade multiplier {result['cascade_multiplier']}x). Estimated total cost: ${result['total_cost']:,.0f}.
            </p>
        </div>

        <div class="ticker">
            <div class="ticker-track">
                <span>{ticker_text}</span>
                <span>{ticker_text}</span>
            </div>
        </div>
    </div>

    <div class="dashboard">

        <div class="panel span-2">
            <div class="panel-header">
                <h3>Crew Recovery Timeline &mdash; {hub} Hub</h3>
                <span class="tag">{pct}% DISRUPTION</span>
            </div>
            <div class="timeline">{timeline_rows}</div>
        </div>

        <div class="panel">
            <div class="panel-header">
                <h3>Cost Impact Analysis</h3>
                <span class="tag">DATA-DRIVEN EST.</span>
            </div>
            <div class="cost-grid">
                <div class="cost-item">
                    <div class="cost-label">CANCELLATIONS</div>
                    <div class="cost-value red">${result['direct_cancel_cost']/1e6:.2f}M</div>
                    <div class="cost-bar-wrap"><div class="cost-bar" style="width:{min(result['direct_cancel_cost']/result['total_cost']*100,100):.0f}%; background:#b3343f;"></div></div>
                </div>
                <div class="cost-item">
                    <div class="cost-label">CASCADE IMPACT</div>
                    <div class="cost-value red">${result['cascade_cancel_cost']/1e6:.2f}M</div>
                    <div class="cost-bar-wrap"><div class="cost-bar" style="width:{min(result['cascade_cancel_cost']/result['total_cost']*100,100):.0f}%; background:#b3343f;"></div></div>
                </div>
                <div class="cost-item">
                    <div class="cost-label">PAX REBOOKING</div>
                    <div class="cost-value">${result['rebooking_cost']/1e6:.2f}M</div>
                    <div class="cost-bar-wrap"><div class="cost-bar" style="width:{min(result['rebooking_cost']/result['total_cost']*100,100):.0f}%;"></div></div>
                </div>
                <div class="cost-item">
                    <div class="cost-label">CREW REPOSITION</div>
                    <div class="cost-value">${result['crew_repositioning']/1e6:.2f}M</div>
                    <div class="cost-bar-wrap"><div class="cost-bar" style="width:{min(result['crew_repositioning']/result['total_cost']*100,100):.0f}%;"></div></div>
                </div>
            </div>
            <div class="cost-item" style="margin-top:10px; border:1px solid #2a3644;">
                <div class="cost-label">TOTAL NETWORK IMPACT</div>
                <div class="cost-value">${result['total_cost']:,.0f} &middot; {result['total_network_impact']} flights</div>
            </div>
        </div>

        <div class="panel">
            <div class="panel-header">
                <h3>Recovery Recommendations</h3>
                <span class="tag">GENERATED FROM CASCADE MODEL</span>
            </div>
            <div class="reco-list">{recos_html}</div>
        </div>

        <div class="panel span-2">
            <div class="panel-header">
                <h3>Network Disruption Map</h3>
                <span class="tag">CASCADE x{result['cascade_multiplier']}</span>
            </div>
            <div class="disruption-map">
                <svg style="width:100%; height:100%;" viewBox="0 0 600 220" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
                    <path d="M40 60 L120 40 L200 60 L230 110 L190 170 L110 190 L50 150 Z" fill="#161c24" stroke="#2a3644" stroke-width="0.5"/>
                    <path d="M260 30 L380 20 L460 50 L440 110 L360 130 L290 90 Z" fill="#161c24" stroke="#2a3644" stroke-width="0.5"/>
                    <path d="M280 140 L360 135 L390 200 L330 215 L290 180 Z" fill="#161c24" stroke="#2a3644" stroke-width="0.5"/>
                    <path d="M480 60 L570 50 L590 110 L520 140 L470 100 Z" fill="#161c24" stroke="#2a3644" stroke-width="0.5"/>
                    {map_routes_svg}
                    {map_nodes_svg}
                </svg>
            </div>
        </div>

        <div class="panel">
            <div class="panel-header">
                <h3>Live Operational Alerts</h3>
                <span class="tag">SIMULATION OUTPUT</span>
            </div>
            <div class="alert-list">{alerts_html}</div>
        </div>

    </div>

    <script>
        function updateClock() {{
            const now = new Date();
            const h = String(now.getUTCHours()).padStart(2,'0');
            const m = String(now.getUTCMinutes()).padStart(2,'0');
            const s = String(now.getUTCSeconds()).padStart(2,'0');
            document.getElementById('clock').textContent = h+':'+m+':'+s+'Z';
        }}
        setInterval(updateClock, 1000);
        updateClock();
    </script>

    </body></html>
    """

    return html

# ══════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════

aa = load_data()

with st.sidebar:
    st.markdown("### Simulation controls")
    hub = st.selectbox(
        "Hub airport",
        options=['DFW', 'CLT', 'MIA', 'ORD', 'PHL'],
        format_func=lambda x: f"{x} \u2014 {AIRPORT_INFO[x]['city']}"
    )
    disruption_pct = st.slider(
        "Crew disruption level (%)",
        min_value=5, max_value=50, value=20, step=5,
        help="Percentage of crew unavailable due to weather or other disruption"
    )
    st.markdown("---")
    st.markdown(
        "**Data source:** BTS Airline On-Time Performance  \n"
        "**Period:** January 2024  \n"
        "**Carrier:** American Airlines (AA)"
    )
    st.markdown("---")
    st.caption(
        "Crew legality (FAR 117) warnings and reserve crew allocation "
        "are not yet included \u2014 these require crew-level pairing data "
        "planned for Project 2 (Fatigue Risk Tool)."
    )

result = run_simulation(hub, disruption_pct, aa)
html = render_occ_dashboard(result, aa)

components.html(html, height=1000, scrolling=True)
