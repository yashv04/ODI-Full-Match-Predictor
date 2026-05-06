"""
ODI Match Intelligence Engine — Streamlit App

FLOW:
  Phase 1: Pre-Match Setup (team, venue, toss, XI selection)
  Phase 2: Enter Match (confirms setup, enters match)
  Phase 3: Live Match (1st innings ball-by-ball)
  Phase 4: Live Match (2nd innings ball-by-ball)

HOW TO RUN:
    streamlit run app.py

REQUIRES:
    model_output/prematch_model.pkl
    model_output/innings1_model.pkl
    model_output/innings2_model.pkl
    ratings_output/*.csv
    prematch_model.py  (for predict_prematch, get_xi_strength)
    innings1_model.py  (for predict_1st_innings)
    innings2_model.py  (for predict_2nd_innings)
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sys
import os

# ── Page config — must be first Streamlit call ────────────────────
st.set_page_config(
    page_title="ODI Match Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@400;600;700;800&family=Barlow:wght@300;400;500&family=JetBrains+Mono:wght@400;500&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'Barlow', sans-serif;
}

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

/* App header */
.app-header {
    background: linear-gradient(135deg, #0a0a0a 0%, #111827 100%);
    border-bottom: 2px solid #f59e0b;
    padding: 20px 32px;
    margin: -2rem -2rem 2rem -2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.app-title {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 28px;
    font-weight: 800;
    color: #f59e0b;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin: 0;
}

.app-subtitle {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #6b7280;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 4px;
}

/* Phase indicator */
.phase-bar {
    display: flex;
    gap: 4px;
    margin-bottom: 28px;
}

.phase-step {
    flex: 1;
    padding: 10px 16px;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    text-align: center;
    border: 1px solid #1f2937;
    color: #4b5563;
    background: #111827;
}

.phase-step.active {
    background: #f59e0b;
    color: #000;
    border-color: #f59e0b;
}

.phase-step.done {
    background: #065f46;
    color: #6ee7b7;
    border-color: #065f46;
}

/* Section headers */
.section-header {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #f59e0b;
    border-bottom: 1px solid #1f2937;
    padding-bottom: 8px;
    margin-bottom: 20px;
    margin-top: 8px;
}

/* Metric cards */
.metric-card {
    background: #111827;
    border: 1px solid #1f2937;
    padding: 16px 20px;
    text-align: center;
}

.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #6b7280;
    margin-bottom: 6px;
}

.metric-value {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 36px;
    font-weight: 800;
    color: #f9fafb;
    line-height: 1;
}

.metric-value.highlight { color: #f59e0b; }
.metric-value.green { color: #34d399; }
.metric-value.red { color: #f87171; }

/* Probability bar */
.prob-bar-container {
    background: #1f2937;
    height: 12px;
    margin: 8px 0;
    position: relative;
    overflow: hidden;
}

.prob-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #f59e0b, #fbbf24);
    transition: width 0.5s ease;
}

/* Team comparison */
.team-compare {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 16px;
    align-items: center;
    background: #111827;
    border: 1px solid #1f2937;
    padding: 24px;
    margin-bottom: 16px;
}

.team-block { text-align: center; }

.team-name {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 28px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #f9fafb;
    text-transform: uppercase;
}

.team-prob {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 56px;
    font-weight: 800;
    line-height: 1;
    margin-top: 4px;
}

.vs-block {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: #4b5563;
    letter-spacing: 2px;
}

/* XI player list */
.xi-player {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 14px;
    border-bottom: 1px solid #1f2937;
    font-size: 14px;
}

.xi-player:last-child { border-bottom: none; }

.xi-player-name { color: #f9fafb; font-weight: 500; }

.xi-rating {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #6b7280;
}

/* Situation badge */
.situation-badge {
    display: inline-block;
    padding: 4px 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 1px;
    font-weight: 600;
    text-transform: uppercase;
}

.sit-comfortable { background: #065f46; color: #6ee7b7; }
.sit-competitive  { background: #92400e; color: #fde68a; }
.sit-pressure     { background: #7c2d12; color: #fca5a5; }
.sit-difficult    { background: #450a0a; color: #f87171; }
.sit-impossible   { background: #1c0505; color: #ef4444; }

/* Timeline */
.timeline-item {
    display: grid;
    grid-template-columns: 100px 80px 1fr 100px 100px;
    gap: 12px;
    align-items: center;
    padding: 10px 16px;
    border-bottom: 1px solid #111827;
    font-size: 13px;
}

.timeline-item:nth-child(even) { background: #0d1117; }

.timeline-stage {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: #6b7280;
    text-transform: uppercase;
}

/* Swap result */
.swap-result {
    background: #111827;
    border: 1px solid #1f2937;
    padding: 20px;
    margin-top: 16px;
}

.swap-verdict {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 1px;
}

.swap-verdict.positive { color: #34d399; }
.swap-verdict.negative { color: #f87171; }

/* Info boxes */
.info-box {
    background: #0c1a2e;
    border-left: 3px solid #3b82f6;
    padding: 12px 16px;
    margin: 12px 0;
    font-size: 13px;
    color: #93c5fd;
    font-family: 'JetBrains Mono', monospace;
}

/* Buttons */
.stButton > button {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    font-size: 14px !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# KNOWN SQUADS — dropdown pools per team
# ─────────────────────────────────────────────

TEAM_SQUADS = {
    "India": [
        "RG Sharma", "Shubman Gill", "V Kohli", "KL Rahul", "SS Iyer",
        "HH Pandya", "RA Jadeja", "AT Rayudu", "Axar Patel",
        "JJ Bumrah", "Mohammed Shami", "Mohammed Siraj", "KK Ahmed",
        "Kuldeep Yadav", "WP Saha", "R Ashwin", "YK Pathan",
        "SK Raina", "MS Dhoni", "Virat Kohli",
    ],
    "Australia": [
        "DA Warner", "MT Head", "SPD Smith", "MR Marsh", "GJ Maxwell",
        "AT Carey", "JP Inglis", "PA Cummins", "MA Starc", "JR Hazlewood",
        "A Zampa", "TM Head", "MS Wade", "CD Green", "MA Stoinis",
        "KR Patterson", "NM Coulter-Nile", "AJ Tye",
    ],
    "England": [
        "JE Root", "EJG Morgan", "JM Bairstow", "BA Stokes", "JC Buttler",
        "MA Wood", "CR Woakes", "AU Rashid", "TK Curran", "JC Archer",
        "DJ Willey", "JL Denly", "JJ Roy", "RJ Burns", "MJ Leach",
    ],
    "New Zealand": [
        "KS Williamson", "MJ Guptill", "LRPL Taylor", "JDS Neesham",
        "MJ Santner", "TG Southee", "TA Boult", "IS Sodhi", "C de Grandhomme",
        "GH Worker", "BJ Watling", "TWM Latham", "HM Nicholls",
    ],
    "South Africa": [
        "HM Amla", "Q de Kock", "RR Rossouw", "F du Plessis", "DA Miller",
        "JN Malan", "KA Maharaj", "DW Steyn", "K Rabada", "Imran Tahir",
        "LA Ngidi", "A Nortje", "WD Parnell", "JJ Smuts",
    ],
    "Pakistan": [
        "Babar Azam", "Imam-ul-Haq", "Fakhar Zaman", "Mohammad Rizwan",
        "Shoaib Malik", "Shadab Khan", "Imad Wasim", "Shaheen Shah Afridi",
        "Haris Rauf", "Mohammad Nawaz", "Naseem Shah", "Abrar Ahmed",
        "Sarfaraz Ahmed", "Iftikhar Ahmed",
    ],
    "Sri Lanka": [
        "P Nissanka", "MD Gunathilaka", "BKG Mendis", "KIC Asalanka",
        "DN Wellalage", "DM de Silva", "MD Shanaka", "C Karunaratne",
        "MF Maharoof", "DS Madushanka", "PWH de Silva",
    ],
    "West Indies": [
        "KA Pollard", "CH Gayle", "ES Lewis", "SD Hope", "SO Hetmyer",
        "JO Holder", "DM Bravo", "KMA Paul", "O Thomas", "SS Cottrell",
        "AF Russell", "C Brathwaite", "SJ Benn",
    ],
    "Bangladesh": [
        "Tamim Iqbal", "Litton Das", "Shakib Al Hasan", "Mushfiqur Rahim",
        "Mahmudullah", "Afif Hossain", "Mehidy Hasan Miraz",
        "Mustafizur Rahman", "Taskin Ahmed", "Shoriful Islam",
    ],
    "Afghanistan": [
        "Mohammad Shahzad (2)", "Rahmanullah Gurbaz", "Hashmatullah Shahidi",
        "Asghar Afghan", "Mohammad Nabi", "Rashid Khan", "Mujeeb Ur Rahman",
        "Gulbadin Naib", "Fazalhaq Farooqi", "Naveen-ul-Haq",
    ],
}

TEAMS = sorted(TEAM_SQUADS.keys())

VENUES = [
    "Narendra Modi Stadium, Ahmedabad",
    "Wankhede Stadium, Mumbai",
    "MA Chidambaram Stadium, Chennai",
    "Eden Gardens, Kolkata",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad",
    "M Chinnaswamy Stadium, Bangalore",
    "Arun Jaitley Stadium, Delhi",
    "Holkar Cricket Stadium, Indore",
    "JSCA International Stadium Complex, Ranchi",
    "Melbourne Cricket Ground",
    "Sydney Cricket Ground",
    "Adelaide Oval",
    "Perth Stadium",
    "Brisbane Cricket Ground",
    "Lord's Cricket Ground",
    "The Oval, London",
    "Edgbaston, Birmingham",
    "Headingley, Leeds",
    "Old Trafford, Manchester",
    "Trent Bridge, Nottingham",
    "Dubai International Cricket Stadium",
    "Sharjah Cricket Stadium",
    "National Stadium, Karachi",
    "Gaddafi Stadium, Lahore",
    "Rawalpindi Cricket Stadium",
    "R.Premadasa Stadium, Colombo",
    "Pallekele International Cricket Stadium",
    "SuperSport Park, Centurion",
    "Newlands, Cape Town",
    "Kingsmead, Durban",
    "Wanderers Stadium, Johannesburg",
    "Shere Bangla National Stadium, Mirpur",
    "Seddon Park, Hamilton",
    "Basin Reserve, Wellington",
    "Hagley Oval, Christchurch",
    "Eden Park, Auckland",
    "Other (type below)",
]

# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────

@st.cache_resource
def load_all_models():
    """Load all three models and rating DataFrames. Cached after first load."""
    try:
        with open("model_output/prematch_model.pkl", "rb") as f:
            pm = pickle.load(f)
        with open("model_output/innings1_model.pkl", "rb") as f:
            i1 = pickle.load(f)
        with open("model_output/innings2_model.pkl", "rb") as f:
            i2 = pickle.load(f)

        ratings = {
            'matches':      pd.read_csv("ratings_output/matches.csv",
                                         parse_dates=['date']),
            'team_ratings': pd.read_csv("ratings_output/team_ratings.csv",
                                         parse_dates=['date']),
            'batting':      pd.read_csv("ratings_output/batting_ratings.csv",
                                         parse_dates=['date']),
            'bowling':      pd.read_csv("ratings_output/bowling_ratings.csv",
                                         parse_dates=['date']),
            'venue':        pd.read_csv("ratings_output/venue_stats.csv"),
        }
        return pm, i1, i2, ratings, None
    except Exception as e:
        return None, None, None, None, str(e)


# ─────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────

def init_state():
    defaults = {
        'phase':        'setup',      # setup | live1 | live2
        'team1':        'India',
        'team2':        'Australia',
        'venue':        VENUES[0],
        'venue_custom': '',
        'match_date':   pd.Timestamp.today().strftime('%Y-%m-%d'),
        'toss_winner':  'India',
        'toss_decision':'bat',
        'team1_xi':     [],
        'team2_xi':     [],
        'prematch_result': None,
        # 1st innings state
        'inn1_over':    0,
        'inn1_runs':    0,
        'inn1_wickets': 0,
        'inn1_history': [],   # list of over snapshots
        'inn1_final':   None,
        # 2nd innings state
        'target':       None,
        'inn2_over':    0,
        'inn2_runs':    0,
        'inn2_wickets': 0,
        'inn2_history': [],
        # Unified timeline
        'timeline':     [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def render_header():
    st.markdown("""
    <div class="app-header">
        <div>
            <div class="app-title">🏏 ODI Match Intelligence Engine</div>
            <div class="app-subtitle">Pre-Match · 1st Innings · 2nd Innings · Live Win Probability</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_phase_bar(current):
    phases = ['Setup', '1st Innings', '2nd Innings']
    idx = {'setup': 0, 'live1': 1, 'live2': 2}[current]
    html = '<div class="phase-bar">'
    for i, p in enumerate(phases):
        cls = 'active' if i == idx else ('done' if i < idx else '')
        html += f'<div class="phase-step {cls}">{p}</div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def prob_color(prob):
    """Return colour class based on probability value."""
    if prob >= 65:   return 'green'
    elif prob <= 35: return 'red'
    else:            return 'highlight'


def render_team_probs(t1, t2, p1, p2):
    c1 = prob_color(p1)
    c2 = prob_color(p2)
    st.markdown(f"""
    <div class="team-compare">
        <div class="team-block">
            <div class="team-name">{t1}</div>
            <div class="team-prob" style="color: {'#34d399' if c1=='green' else ('#f87171' if c1=='red' else '#f59e0b')}">{p1}%</div>
        </div>
        <div class="vs-block">VS</div>
        <div class="team-block">
            <div class="team-name">{t2}</div>
            <div class="team-prob" style="color: {'#34d399' if c2=='green' else ('#f87171' if c2=='red' else '#f59e0b')}">{p2}%</div>
        </div>
    </div>
    <div class="prob-bar-container">
        <div class="prob-bar-fill" style="width: {p1}%"></div>
    </div>
    """, unsafe_allow_html=True)


def xi_selector(team, key_prefix):
    """
    Playing XI selector: dropdown from known squad + option to add custom names.
    Returns list of 11 player names.
    """
    squad = TEAM_SQUADS.get(team, [])
    st.markdown(f"**{team} — Select 11 Players**")

    selected = st.multiselect(
        f"Select from known {team} squad",
        options=squad,
        default=squad[:11] if len(squad) >= 11 else squad,
        max_selections=11,
        key=f"{key_prefix}_multi",
        help="Select exactly 11 players. Use the custom field below for unlisted players."
    )

    custom_input = st.text_input(
        "Add unlisted player (type Cricsheet name, press Enter)",
        key=f"{key_prefix}_custom",
        placeholder="e.g. HH Pandya",
        help="Use exact Cricsheet naming: Initials + Surname (e.g. 'JJ Bumrah')"
    )

    if custom_input and custom_input not in selected:
        if len(selected) < 11:
            selected.append(custom_input)
        else:
            st.warning("Already 11 players selected. Remove one first.")

    count = len(selected)
    if count < 11:
        st.markdown(
            f'<div class="info-box">⚠ {11-count} more player(s) needed</div>',
            unsafe_allow_html=True)
    elif count == 11:
        st.markdown(
            '<div class="info-box" style="border-color:#34d399;color:#6ee7b7">'
            '✓ XI complete</div>',
            unsafe_allow_html=True)

    return selected


def render_xi_ratings(xi, date, batting_df, bowling_df, label):
    """Show per-player batting/bowling ratings in a compact table."""
    sys.path.insert(0, '.')
    try:
        from prematch_model import (get_player_batting_rating,
                                     get_player_bowling_rating)
        date_ts = pd.Timestamp(date)
        rows = []
        for p in xi:
            bat  = get_player_batting_rating(p, date_ts, batting_df)
            bowl = get_player_bowling_rating(p, date_ts, bowling_df)
            rows.append({'Player': p,
                         'Bat Rating': round(bat, 1),
                         'Bowl Rating': round(bowl, 1)})
        df = pd.DataFrame(rows)
        st.caption(f"{label} ratings")
        st.dataframe(df, hide_index=True, use_container_width=True,
                     column_config={
                         'Bat Rating':  st.column_config.ProgressColumn(
                             min_value=0, max_value=100, format="%.1f"),
                         'Bowl Rating': st.column_config.ProgressColumn(
                             min_value=0, max_value=80, format="%.1f"),
                     })
    except Exception:
        st.write(xi)


def situation_badge(situation):
    cls_map = {
        'COMFORTABLE CHASE': 'sit-comfortable',
        'COMPETITIVE':       'sit-competitive',
        'UNDER PRESSURE':    'sit-pressure',
        'DIFFICULT CHASE':   'sit-difficult',
        'NEAR IMPOSSIBLE':   'sit-impossible',
    }
    cls = cls_map.get(situation, 'sit-competitive')
    return (f'<span class="situation-badge {cls}">{situation}</span>')


# ─────────────────────────────────────────────
# PHASE 1: SETUP
# ─────────────────────────────────────────────

def render_setup(pm, i1, i2, ratings):
    render_phase_bar('setup')
    st.markdown('<div class="section-header">Match Setup</div>',
                unsafe_allow_html=True)

    # ── Team selection ────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.team1 = st.selectbox(
            "Team 1", TEAMS,
            index=TEAMS.index(st.session_state.team1),
            key='sel_team1')
    with col2:
        other_teams = [t for t in TEAMS if t != st.session_state.team1]
        t2_idx = other_teams.index(st.session_state.team2) \
            if st.session_state.team2 in other_teams else 0
        st.session_state.team2 = st.selectbox(
            "Team 2", other_teams, index=t2_idx, key='sel_team2')

    # ── Venue ─────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Venue & Date</div>',
                unsafe_allow_html=True)

    venue_sel = st.selectbox("Venue", VENUES,
                              index=VENUES.index(st.session_state.venue)
                              if st.session_state.venue in VENUES else 0,
                              key='sel_venue')
    if venue_sel == "Other (type below)":
        venue_custom = st.text_input("Enter venue name",
                                      value=st.session_state.venue_custom,
                                      key='venue_custom_input')
        st.session_state.venue = venue_custom or venue_sel
        st.session_state.venue_custom = venue_custom
    else:
        st.session_state.venue = venue_sel

    match_date = st.date_input("Match Date",
                                value=pd.Timestamp(st.session_state.match_date),
                                key='sel_date')
    st.session_state.match_date = str(match_date)

    # ── Toss ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Toss</div>',
                unsafe_allow_html=True)

    col3, col4 = st.columns(2)
    with col3:
        st.session_state.toss_winner = st.radio(
            "Toss won by",
            [st.session_state.team1, st.session_state.team2],
            key='sel_toss_winner')
    with col4:
        st.session_state.toss_decision = st.radio(
            "Elected to",
            ['bat', 'field'],
            key='sel_toss_decision')

    # ── Playing XIs ───────────────────────────────────────────────
    st.markdown('<div class="section-header">Playing XIs</div>',
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs([
        f"🏏 {st.session_state.team1} XI",
        f"🏏 {st.session_state.team2} XI",
    ])

    with tab1:
        xi1 = xi_selector(st.session_state.team1, 'xi1')
        st.session_state.team1_xi = xi1

    with tab2:
        xi2 = xi_selector(st.session_state.team2, 'xi2')
        st.session_state.team2_xi = xi2

    # ── Pre-match prediction ──────────────────────────────────────
    st.markdown('<div class="section-header">Pre-Match Prediction</div>',
                unsafe_allow_html=True)

    ready = (len(st.session_state.team1_xi) == 11 and
             len(st.session_state.team2_xi) == 11 and
             st.session_state.team1 != st.session_state.team2)

    if not ready:
        st.markdown(
            '<div class="info-box">Complete both XIs (11 players each) '
            'to generate pre-match prediction.</div>',
            unsafe_allow_html=True)
    else:
        col_pred, col_enter = st.columns([2, 1])

        with col_pred:
            if st.button("🔮 Generate Pre-Match Prediction",
                          use_container_width=True, type="primary"):
                with st.spinner("Computing..."):
                    try:
                        sys.path.insert(0, '.')
                        from prematch_model import predict_prematch
                        result = predict_prematch(
                            team1=st.session_state.team1,
                            team2=st.session_state.team2,
                            venue=st.session_state.venue,
                            match_date=st.session_state.match_date,
                            toss_winner=st.session_state.toss_winner,
                            toss_decision=st.session_state.toss_decision,
                            team1_xi=st.session_state.team1_xi,
                            team2_xi=st.session_state.team2_xi,
                            model=pm['model'],
                            scaler=pm['scaler'],
                            team_ratings_df=ratings['team_ratings'],
                            batting_df=ratings['batting'],
                            bowling_df=ratings['bowling'],
                            venue_df=ratings['venue'],
                            matches_df=ratings['matches'],
                        )
                        st.session_state.prematch_result = result
                        # Add to timeline
                        st.session_state.timeline = [{
                            'stage': 'Pre-Match',
                            'innings': 0, 'over': 0,
                            'event': 'Pre-match prediction',
                            f"{st.session_state.team1}_prob":
                                result['team1_win_prob'],
                            f"{st.session_state.team2}_prob":
                                result['team2_win_prob'],
                        }]
                    except Exception as e:
                        st.error(f"Prediction error: {e}")

        with col_enter:
            if (st.session_state.prematch_result and
                    st.button("▶ Enter Match",
                               use_container_width=True)):
                st.session_state.phase = 'live1'
                st.rerun()

    # Show pre-match result if available
    if st.session_state.prematch_result:
        r = st.session_state.prematch_result
        render_team_probs(
            st.session_state.team1, st.session_state.team2,
            r['team1_win_prob'], r['team2_win_prob']
        )

        # Feature breakdown (technical mode)
        with st.expander("📊 Feature Breakdown (Technical View)"):
            c1, c2, c3 = st.columns(3)
            fv = r['feature_values']
            with c1:
                st.metric("Elo Diff",
                          f"{fv['rating_diff']:.0f}",
                          help="Positive = Team 1 stronger")
                st.metric("Batting Diff",
                          f"{fv['batting_rating_diff']:.1f}")
            with c2:
                st.metric("Form Diff",
                          f"{fv['form_diff']:.2f}",
                          help="Last 5 matches win rate diff")
                st.metric("H2H Win Rate",
                          f"{fv['h2h_win_rate']:.1%}")
            with c3:
                st.metric("Venue Avg Score",
                          f"{fv['venue_avg_1st_innings']:.0f}")
                st.metric("Venue Chase Rate",
                          f"{fv['venue_chasing_win_rate']:.1%}")

        # XI ratings
        with st.expander("👥 XI Ratings Breakdown"):
            c1, c2 = st.columns(2)
            with c1:
                render_xi_ratings(
                    st.session_state.team1_xi,
                    st.session_state.match_date,
                    ratings['batting'], ratings['bowling'],
                    st.session_state.team1
                )
            with c2:
                render_xi_ratings(
                    st.session_state.team2_xi,
                    st.session_state.match_date,
                    ratings['batting'], ratings['bowling'],
                    st.session_state.team2
                )

        # Swap simulator
        with st.expander("🔄 Player Swap Simulator"):
            st.caption("See how swapping a player changes win probability")
            col_s1, col_s2, col_s3 = st.columns(3)
            with col_s1:
                swap_team = st.radio("Swap for team",
                                      [st.session_state.team1,
                                       st.session_state.team2],
                                      key='swap_team')
            xi_for_swap = (st.session_state.team1_xi
                           if swap_team == st.session_state.team1
                           else st.session_state.team2_xi)
            with col_s2:
                player_out = st.selectbox("Player out",
                                           xi_for_swap, key='swap_out')
            with col_s3:
                squad = TEAM_SQUADS.get(swap_team, [])
                available_in = [p for p in squad if p not in xi_for_swap]
                player_in_options = available_in + ["(type custom)"]
                player_in_sel = st.selectbox("Player in",
                                              player_in_options,
                                              key='swap_in_sel')
                if player_in_sel == "(type custom)":
                    player_in = st.text_input("Custom player name",
                                               key='swap_in_custom')
                else:
                    player_in = player_in_sel

            if st.button("Simulate Swap", key='btn_swap'):
                if player_in and player_out:
                    with st.spinner("Computing..."):
                        try:
                            from prematch_model import simulate_swap
                            other = (st.session_state.team2
                                     if swap_team == st.session_state.team1
                                     else st.session_state.team1)
                            other_xi = (st.session_state.team2_xi
                                        if swap_team == st.session_state.team1
                                        else st.session_state.team1_xi)
                            swap_r = simulate_swap(
                                team=swap_team,
                                player_out=player_out,
                                player_in=player_in,
                                xi=xi_for_swap,
                                date=pd.Timestamp(st.session_state.match_date),
                                batting_df=ratings['batting'],
                                bowling_df=ratings['bowling'],
                                other_team_xi=other_xi,
                                other_team=other,
                                model=pm['model'],
                                scaler=pm['scaler'],
                                team_ratings_df=ratings['team_ratings'],
                                matches_df=ratings['matches'],
                                venue_df=ratings['venue'],
                                venue=st.session_state.venue,
                                toss_winner=st.session_state.toss_winner,
                                toss_decision=st.session_state.toss_decision,
                            )
                            change = swap_r['prob_change']
                            cls   = 'positive' if change > 0 else 'negative'
                            sign  = '+' if change > 0 else ''
                            st.markdown(f"""
                            <div class="swap-result">
                                <div class="swap-verdict {cls}">
                                    {sign}{change:.1f}% win probability
                                </div>
                                <div style="margin-top:12px;font-size:13px;color:#9ca3af">
                                    {player_out} (Bat:{swap_r['player_out_batting']}
                                    Bowl:{swap_r['player_out_bowling']}) →
                                    {player_in} (Bat:{swap_r['player_in_batting']}
                                    Bowl:{swap_r['player_in_bowling']})
                                </div>
                                <div style="margin-top:8px;font-size:12px;
                                            font-family:'JetBrains Mono',monospace;
                                            color:#6b7280">
                                    Old: {swap_r['old_win_prob']}% → New: {swap_r['new_win_prob']}%
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        except Exception as e:
                            st.error(f"Swap error: {e}")


# ─────────────────────────────────────────────
# PHASE 2: 1ST INNINGS LIVE
# ─────────────────────────────────────────────

def render_live1(pm, i1, i2, ratings):
    render_phase_bar('live1')

    # Determine batting/bowling teams
    t1 = st.session_state.team1
    t2 = st.session_state.team2
    toss_w = st.session_state.toss_winner
    toss_d = st.session_state.toss_decision

    if (toss_w == t1 and toss_d == 'bat') or (toss_w == t2 and toss_d == 'field'):
        batting  = t1
        bowling  = t2
    else:
        batting  = t2
        bowling  = t1

    prematch_prob = (st.session_state.prematch_result['team1_win_prob'] / 100
                     if st.session_state.prematch_result and batting == t1
                     else (st.session_state.prematch_result['team2_win_prob'] / 100
                           if st.session_state.prematch_result else 0.5))

    st.markdown(
        f'<div class="section-header">1st Innings — {batting} Batting</div>',
        unsafe_allow_html=True)

    # Current score input
    col1, col2, col3 = st.columns(3)
    with col1:
        runs = st.number_input("Runs scored", min_value=0, max_value=500,
                                value=st.session_state.inn1_runs,
                                step=1, key='inn1_runs_input')
    with col2:
        wickets = st.number_input("Wickets fallen", min_value=0, max_value=10,
                                   value=st.session_state.inn1_wickets,
                                   step=1, key='inn1_wkts_input')
    with col3:
        over = st.number_input("Overs completed", min_value=0.1, max_value=50.0,
                                value=max(0.1, st.session_state.inn1_over),
                                step=0.1, format="%.1f",
                                key='inn1_over_input')

    # Convert overs to balls
    over_int  = int(over)
    over_frac = round(over - over_int, 1)
    balls = over_int * 6 + min(int(round(over_frac * 10)), 5)

    col_pred, col_end = st.columns([3, 1])

    with col_pred:
        if st.button("📊 Update 1st Innings Projection",
                      use_container_width=True, type="primary"):
            with st.spinner("Computing..."):
                try:
                    from innings1_model import predict_1st_innings
                    result = predict_1st_innings(
                        cum_runs=runs,
                        cum_wickets=wickets,
                        balls_bowled=balls,
                        batting_team=batting,
                        bowling_team=bowling,
                        venue=st.session_state.venue,
                        match_date=st.session_state.match_date,
                        gbr_model=i1['gbr'],
                        xgb_low=i1['xgb_low'],
                        xgb_high=i1['xgb_high'],
                        venue_df=ratings['venue'],
                        batting_df=ratings['batting'],
                        bowling_df=ratings['bowling'],
                        team_ratings_df=ratings['team_ratings'],
                        pre_match_prob=prematch_prob,
                    )
                    st.session_state.inn1_runs    = runs
                    st.session_state.inn1_wickets = wickets
                    st.session_state.inn1_over    = over
                    st.session_state.inn1_history.append({
                        'over':      over_int,
                        'runs':      runs,
                        'wickets':   wickets,
                        'projected': result['projected_score'],
                        'low':       result['score_low'],
                        'high':      result['score_high'],
                        'win_pct':   result['win_probability'],
                        'par':       result['ahead_of_par'],
                    })

                    win_pct = result['win_probability']
                    batting_win = win_pct
                    bowling_win = round(100 - win_pct, 1)
                    t1p = batting_win if batting == t1 else bowling_win
                    t2p = 100 - t1p

                    st.session_state.timeline.append({
                        'stage': f'Inn1 Over {over_int}',
                        'innings': 1, 'over': over_int,
                        'event': result['summary'],
                        f'{t1}_prob': round(t1p, 1),
                        f'{t2}_prob': round(t2p, 1),
                    })

                    # Display results
                    render_team_probs(t1, t2, round(t1p, 1), round(t2p, 1))

                    # Score projection metrics
                    m1, m2, m3, m4 = st.columns(4)
                    with m1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">Projected Score</div>
                            <div class="metric-value highlight">
                                {result['projected_score']}
                            </div>
                        </div>""", unsafe_allow_html=True)
                    with m2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">Range</div>
                            <div class="metric-value" style="font-size:24px">
                                {result['score_low']}–{result['score_high']}
                            </div>
                        </div>""", unsafe_allow_html=True)
                    with m3:
                        par_val = result['ahead_of_par']
                        par_col = '#34d399' if par_val >= 0 else '#f87171'
                        par_sign = '+' if par_val >= 0 else ''
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">vs Par</div>
                            <div class="metric-value"
                                 style="color:{par_col}">
                                {par_sign}{par_val:.0f}
                            </div>
                        </div>""", unsafe_allow_html=True)
                    with m4:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">Current RR</div>
                            <div class="metric-value">
                                {result['current_rr']}
                            </div>
                        </div>""", unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"1st innings error: {e}")
                    import traceback
                    st.code(traceback.format_exc())

    with col_end:
        if st.button("⏹ End Innings", use_container_width=True):
            st.session_state.inn1_final    = runs
            st.session_state.target        = runs + 1
            st.session_state.inn1_runs     = runs
            st.session_state.inn1_wickets  = wickets
            st.session_state.phase         = 'live2'
            st.rerun()

    # Over history chart
    if st.session_state.inn1_history:
        st.markdown("**Innings Progress**")
        hist_df = pd.DataFrame(st.session_state.inn1_history)
        st.line_chart(hist_df.set_index('over')[['projected', 'runs']],
                       use_container_width=True)

        with st.expander("Over-by-over history"):
            disp = hist_df[['over', 'runs', 'wickets',
                             'projected', 'low', 'high',
                             'win_pct', 'par']].copy()
            disp.columns = ['Over', 'Runs', 'Wkts', 'Projected',
                             'Low', 'High', 'Win%', 'vs Par']
            st.dataframe(disp, hide_index=True, use_container_width=True)


# ─────────────────────────────────────────────
# PHASE 3: 2ND INNINGS LIVE
# ─────────────────────────────────────────────

def render_live2(pm, i1, i2, ratings):
    render_phase_bar('live2')

    t1 = st.session_state.team1
    t2 = st.session_state.team2
    toss_w = st.session_state.toss_winner
    toss_d = st.session_state.toss_decision

    if (toss_w == t1 and toss_d == 'bat') or (toss_w == t2 and toss_d == 'field'):
        batting  = t2   # team batting second
        bowling  = t1
    else:
        batting  = t1
        bowling  = t2

    target = st.session_state.target or 250

    # Pre-match prob for chasing team
    chasing_prematch = (
        st.session_state.prematch_result['team2_win_prob'] / 100
        if st.session_state.prematch_result and batting == t2
        else (st.session_state.prematch_result['team1_win_prob'] / 100
              if st.session_state.prematch_result else 0.5)
    )

    st.markdown(
        f'<div class="section-header">'
        f'2nd Innings — {batting} Chasing {target}</div>',
        unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        runs = st.number_input("Runs scored", min_value=0, max_value=target,
                                value=st.session_state.inn2_runs,
                                step=1, key='inn2_runs_input')
    with col2:
        wickets = st.number_input("Wickets fallen", min_value=0, max_value=10,
                                   value=st.session_state.inn2_wickets,
                                   step=1, key='inn2_wkts_input')
    with col3:
        over = st.number_input("Overs completed", min_value=0.1, max_value=50.0,
                                value=max(0.1, st.session_state.inn2_over),
                                step=0.1, format="%.1f",
                                key='inn2_over_input')

    over_int  = int(over)
    over_frac = round(over - over_int, 1)
    balls     = over_int * 6 + min(int(round(over_frac * 10)), 5)

    if st.button("📊 Update Live Win Probability",
                  use_container_width=True, type="primary"):
        with st.spinner("Computing..."):
            try:
                from innings2_model import predict_2nd_innings
                result = predict_2nd_innings(
                    cum_runs=runs,
                    cum_wickets=wickets,
                    balls_bowled=balls,
                    target=target,
                    batting_team=batting,
                    bowling_team=bowling,
                    venue=st.session_state.venue,
                    match_date=st.session_state.match_date,
                    model=i2['model'],
                    venue_df=ratings['venue'],
                    batting_df=ratings['batting'],
                    team_ratings_df=ratings['team_ratings'],
                    pre_match_prob=chasing_prematch,
                )

                st.session_state.inn2_runs    = runs
                st.session_state.inn2_wickets = wickets
                st.session_state.inn2_over    = over

                chase_pct   = result['chasing_win_prob']
                defend_pct  = result['defending_win_prob']
                t1p = defend_pct if batting == t2 else chase_pct
                t2p = 100 - t1p

                st.session_state.inn2_history.append({
                    'over':     over_int,
                    'runs':     runs,
                    'wickets':  wickets,
                    'rrr':      result['rrr'],
                    'crr':      result['crr'],
                    'chase_pct': chase_pct,
                    'situation': result['situation'],
                })
                st.session_state.timeline.append({
                    'stage': f'Inn2 Over {over_int}',
                    'innings': 2, 'over': over_int,
                    'event': result['summary'],
                    f'{t1}_prob': round(t1p, 1),
                    f'{t2}_prob': round(t2p, 1),
                })

                render_team_probs(t1, t2, round(t1p, 1), round(t2p, 1))

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Runs Needed</div>
                        <div class="metric-value highlight">
                            {result['runs_remaining']}
                        </div>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    rrr_col = ('#f87171' if result['rrr'] > 10
                               else ('#34d399' if result['rrr'] < 7
                                     else '#f59e0b'))
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Required RR</div>
                        <div class="metric-value"
                             style="color:{rrr_col}">
                            {result['rrr']:.1f}
                        </div>
                    </div>""", unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Wickets Left</div>
                        <div class="metric-value">
                            {result['wickets_remaining']}
                        </div>
                    </div>""", unsafe_allow_html=True)
                with m4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Situation</div>
                        <div style="margin-top:8px">
                            {situation_badge(result['situation'])}
                        </div>
                    </div>""", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"2nd innings error: {e}")
                import traceback
                st.code(traceback.format_exc())

    # Chase history
    if st.session_state.inn2_history:
        st.markdown("**Chase Progress**")
        h2 = pd.DataFrame(st.session_state.inn2_history)
        chart_df = h2.set_index('over')[['crr', 'rrr']]
        st.line_chart(chart_df, use_container_width=True)

        with st.expander("Over-by-over chase history"):
            disp = h2[['over', 'runs', 'wickets',
                        'crr', 'rrr', 'chase_pct', 'situation']].copy()
            disp.columns = ['Over', 'Runs', 'Wkts',
                             'CRR', 'RRR', 'Chase%', 'Situation']
            st.dataframe(disp, hide_index=True, use_container_width=True)

    # Full match timeline
    if len(st.session_state.timeline) > 1:
        with st.expander("📈 Full Match Probability Timeline"):
            tl = pd.DataFrame(st.session_state.timeline)
            if f'{t1}_prob' in tl.columns:
                st.line_chart(
                    tl.set_index('stage')[[f'{t1}_prob', f'{t2}_prob']],
                    use_container_width=True)
            st.dataframe(
                tl[['stage', 'event',
                    f'{t1}_prob', f'{t2}_prob']].rename(columns={
                    f'{t1}_prob': f'{t1} Win%',
                    f'{t2}_prob': f'{t2} Win%',
                }),
                hide_index=True, use_container_width=True)

    # Reset button
    st.divider()
    if st.button("🔄 New Match", use_container_width=False):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    render_header()

    pm, i1, i2, ratings, err = load_all_models()

    if err:
        st.error(f"Could not load models: {err}")
        st.info("Run rating_engine.py → prematch_model.py → "
                "innings1_model.py → innings2_model.py first.")
        return

    phase = st.session_state.phase

    if phase == 'setup':
        render_setup(pm, i1, i2, ratings)
    elif phase == 'live1':
        render_live1(pm, i1, i2, ratings)
    elif phase == 'live2':
        render_live2(pm, i1, i2, ratings)


if __name__ == "__main__":
    main()
