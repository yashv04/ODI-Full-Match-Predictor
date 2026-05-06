"""
ODI Match Intelligence Engine
Week 2: Pre-Match Win Prediction Model

What this file does:
1. Builds the 13-feature matrix for all historical ODI matches
2. Trains XGBoost with temporal split (train ≤ 2022, val 2023, test ≥ 2024)
3. Adds calibration layer so output probabilities are statistically trustworthy
4. Saves the trained model
5. Provides predict_prematch() function used by the Streamlit app
6. Provides get_xi_strength() for the playing XI selector

HOW TO RUN:
    python prematch_model.py

REQUIREMENTS:
    ratings_output/ folder must exist with all 6 CSV files from rating_engine.py
"""

import os
import pandas as pd
import numpy as np
import pickle
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# ── Dependencies ──────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import (accuracy_score, roc_auc_score,
                                  f1_score, brier_score_loss)
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
except ImportError:
    print("Installing required packages...")
    os.system("pip install xgboost scikit-learn --break-system-packages -q")
    from xgboost import XGBClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import (accuracy_score, roc_auc_score,
                                  f1_score, brier_score_loss)
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RATINGS_FOLDER  = "./ratings_output"
MODEL_FOLDER    = "./model_output"
os.makedirs(MODEL_FOLDER, exist_ok=True)

TRAIN_CUTOFF    = "2022-12-31"   # train on data up to end of 2022
VAL_CUTOFF      = "2023-12-31"   # validate on 2023
# test set = 2024 onwards

MIN_VENUE_MATCHES = 10  # ignore venue stats if fewer than this many matches


# ─────────────────────────────────────────────
# STEP 1: LOAD ALL RATING FILES
# ─────────────────────────────────────────────

def load_ratings():
    """Load all 6 CSV files produced by rating_engine.py"""
    print("Loading rating files...")

    matches_df       = pd.read_csv(f"{RATINGS_FOLDER}/matches.csv",
                                    parse_dates=['date'])
    team_ratings_df  = pd.read_csv(f"{RATINGS_FOLDER}/team_ratings.csv",
                                    parse_dates=['date'])
    batting_df       = pd.read_csv(f"{RATINGS_FOLDER}/batting_ratings.csv",
                                    parse_dates=['date'])
    bowling_df       = pd.read_csv(f"{RATINGS_FOLDER}/bowling_ratings.csv",
                                    parse_dates=['date'])
    venue_df         = pd.read_csv(f"{RATINGS_FOLDER}/venue_stats.csv")
    deliveries_df    = pd.read_csv(f"{RATINGS_FOLDER}/deliveries.csv",
                                    parse_dates=['date'])

    print(f"  {len(matches_df)} matches, {len(team_ratings_df)} team rating records")
    print(f"  {len(batting_df)} batting records, {len(bowling_df)} bowling records")
    print(f"  {len(venue_df)} venues")

    return matches_df, team_ratings_df, batting_df, bowling_df, venue_df, deliveries_df


# ─────────────────────────────────────────────
# STEP 2: LOOKUP FUNCTIONS
# ─────────────────────────────────────────────

def get_team_rating(team, date, team_ratings_df, default=1000):
    """Most recent weighted_rating for a team before a given date."""
    subset = team_ratings_df[
        (team_ratings_df['team'] == team) &
        (team_ratings_df['date'] < date)
    ]
    if len(subset) == 0:
        return default
    return subset.sort_values('date').iloc[-1]['weighted_rating']


def get_player_batting_rating(player, date, batting_df, default=20):
    """Most recent batting_rating for a player before a given date. With decay."""
    subset = batting_df[
        (batting_df['player'] == player) &
        (batting_df['date'] < date)
    ]
    if len(subset) == 0:
        return default
    latest = subset.sort_values('date').iloc[-1]
    days_since = (date - latest['date']).days
    rating = latest['batting_rating']
    if days_since > 60:
        rating *= 0.95
    return max(0, rating)


def get_player_bowling_rating(player, date, bowling_df, default=10):
    """Most recent bowling_rating for a player before a given date. With decay."""
    subset = bowling_df[
        (bowling_df['player'] == player) &
        (bowling_df['date'] < date)
    ]
    if len(subset) == 0:
        return default
    latest = subset.sort_values('date').iloc[-1]
    days_since = (date - latest['date']).days
    rating = latest['bowling_rating']
    if days_since > 60:
        rating *= 0.95
    return max(0, rating)


def get_xi_strength(xi_players, date, batting_df, bowling_df):
    """
    Given 11 player names and a date, compute team batting/bowling strength.
    Used by the XI selector in the Streamlit app.

    Returns dict with:
        avg_batting      — mean batting rating of all 11
        avg_bowling      — mean bowling rating of all 11
        top6_batting     — mean of top 6 batting ratings (the batting order)
        top4_bowling     — mean of top 4 bowling ratings (the bowling attack)
        player_batting   — dict of {player: batting_rating}
        player_bowling   — dict of {player: bowling_rating}
    """
    bat_ratings  = {p: get_player_batting_rating(p, date, batting_df)
                    for p in xi_players}
    bowl_ratings = {p: get_player_bowling_rating(p, date, bowling_df)
                    for p in xi_players}

    bat_vals  = list(bat_ratings.values())
    bowl_vals = list(bowl_ratings.values())

    return {
        'avg_batting':    np.mean(bat_vals),
        'avg_bowling':    np.mean(bowl_vals),
        'top6_batting':   np.mean(sorted(bat_vals,  reverse=True)[:6]),
        'top4_bowling':   np.mean(sorted(bowl_vals, reverse=True)[:4]),
        'player_batting': bat_ratings,
        'player_bowling': bowl_ratings,
    }


def get_recent_form(team, date, matches_df, n=5):
    """Win rate for a team in their last n matches before date."""
    team_matches = matches_df[
        ((matches_df['team1'] == team) | (matches_df['team2'] == team)) &
        (matches_df['date'] < date) &
        (matches_df['winner'].notna())
    ].sort_values('date').tail(n)

    if len(team_matches) == 0:
        return 0.5  # neutral prior
    wins = (team_matches['winner'] == team).sum()
    return wins / len(team_matches)


def get_h2h_form(team1, team2, date, matches_df, n=5):
    """team1 win rate vs team2 in last n head-to-head meetings."""
    h2h = matches_df[
        (((matches_df['team1'] == team1) & (matches_df['team2'] == team2)) |
         ((matches_df['team1'] == team2) & (matches_df['team2'] == team1))) &
        (matches_df['date'] < date) &
        (matches_df['winner'].notna())
    ].sort_values('date').tail(n)

    if len(h2h) == 0:
        return 0.5  # no history
    wins = (h2h['winner'] == team1).sum()
    return wins / len(h2h)


def get_venue_features(venue, venue_df):
    """Return venue features dict. Falls back to global averages if venue unknown."""
    row = venue_df[venue_df['venue'] == venue]

    if len(row) == 0 or row.iloc[0]['total_matches'] < MIN_VENUE_MATCHES:
        # Global averages as fallback
        return {
            'venue_avg_1st_innings':  venue_df['avg_1st_innings_score'].mean(),
            'venue_chasing_win_rate': venue_df['chasing_win_rate'].mean(),
            'venue_toss_bat_win_rate': venue_df['toss_bat_win_rate'].mean(),
            'venue_spin_ratio':       venue_df['spin_wicket_ratio'].mean(),
            'venue_pace_ratio':       venue_df['pace_wicket_ratio'].mean(),
        }

    r = row.iloc[0]
    return {
        'venue_avg_1st_innings':  r['avg_1st_innings_score'],
        'venue_chasing_win_rate': r['chasing_win_rate'],
        'venue_toss_bat_win_rate': r.get('toss_bat_win_rate', 0.5),
        'venue_spin_ratio':       r['spin_wicket_ratio'],
        'venue_pace_ratio':       r['pace_wicket_ratio'],
    }


# ─────────────────────────────────────────────
# STEP 3: BUILD FEATURE MATRIX
# ─────────────────────────────────────────────

def build_feature_matrix(matches_df, team_ratings_df, batting_df,
                          bowling_df, venue_df, deliveries_df):
    """
    Build the 13-feature matrix for all historical matches.

    For each match, we need the playing XIs.
    Cricsheet YAML gives us the full squad (players field).
    We use the full squad as a proxy for the XI — acceptable approximation
    since most squads in Cricsheet are the actual playing XI.

    Features:
        1.  team1_rating          — ICC-style Elo before match
        2.  team2_rating          — ICC-style Elo before match
        3.  rating_diff           — team1 - team2
        4.  batting_rating_diff   — avg batting rating XI1 - XI2
        5.  bowling_rating_diff   — avg bowling rating XI1 - XI2
        6.  form_diff             — win rate last 5: team1 - team2
        7.  h2h_win_rate          — team1 H2H win rate vs team2 (last 5)
        8.  team1_won_toss        — binary
        9.  team1_bats_first      — binary
        10. home_advantage        — binary (team1 playing at home venue)
        11. venue_avg_1st_innings — historical avg score at venue
        12. venue_chasing_win_rate— % matches won chasing at venue
        13. venue_toss_bat_win_rate — win rate when toss winner batted here

    Label: team1_won (1 if team1 wins, 0 if team2 wins)
    """
    print("Building feature matrix...")

    # Only use matches with a clear winner
    valid = matches_df[
        matches_df['winner'].notna() &
        matches_df['result_type'].isin(['normal', '', None, 'NaN']) &
        matches_df['team1'].notna() &
        matches_df['team2'].notna()
    ].copy()

    print(f"  Valid matches with winner: {len(valid)}")

    # Get team home venues (most common venue for each team)
    # Used for home_advantage feature
    team_home_venues = {}
    for team in valid['team1'].unique():
        team_matches = valid[
            (valid['team1'] == team) | (valid['team2'] == team)
        ]
        if len(team_matches) > 0:
            home_candidates = team_matches[
                (team_matches['team1'] == team) | (team_matches['team2'] == team)
            ]['venue'].value_counts()
            if len(home_candidates) > 0:
                team_home_venues[team] = home_candidates.index[0]

    # Known home country → venue keywords mapping
    home_country_keywords = {
        'India': ['India', 'Mumbai', 'Delhi', 'Chennai', 'Kolkata', 'Bangalore',
                  'Hyderabad', 'Ahmedabad', 'Pune', 'Indore', 'Nagpur', 'Vizag',
                  'Rajkot', 'Ranchi', 'Dharamsala', 'Cuttack', 'Guwahati'],
        'Australia': ['Australia', 'Sydney', 'Melbourne', 'Brisbane', 'Adelaide',
                      'Perth', 'Hobart', 'Canberra'],
        'England': ['England', 'Lord', 'Oval', 'Edgbaston', 'Leeds', 'Headingley',
                    'Old Trafford', 'Trent Bridge', 'Southampton', 'Bristol', 'Cardiff'],
        'New Zealand': ['New Zealand', 'Auckland', 'Wellington', 'Christchurch',
                        'Hamilton', 'Napier', 'Dunedin', 'Nelson'],
        'South Africa': ['South Africa', 'Johannesburg', 'Cape Town', 'Durban',
                         'Port Elizabeth', 'Centurion', 'Kimberley', 'Paarl',
                         'Bloemfontein', 'East London'],
        'Pakistan': ['Pakistan', 'Karachi', 'Lahore', 'Islamabad', 'Faisalabad',
                     'Rawalpindi', 'Multan', 'Peshawar'],
        'Sri Lanka': ['Sri Lanka', 'Colombo', 'Kandy', 'Galle', 'Dambulla',
                      'Hambantota', 'Pallekele'],
        'West Indies': ['West Indies', 'Barbados', 'Jamaica', 'Trinidad',
                        'Antigua', 'Guyana', 'St Lucia', 'Grenada'],
        'Bangladesh': ['Bangladesh', 'Dhaka', 'Chittagong', 'Mirpur', 'Sylhet'],
        'Zimbabwe': ['Zimbabwe', 'Harare', 'Bulawayo'],
        'Afghanistan': ['Afghanistan', 'Kabul', 'Sharjah'],
    }

    def is_home(team, venue):
        if not isinstance(venue, str):
            return 0
        keywords = home_country_keywords.get(team, [])
        return int(any(kw.lower() in venue.lower() for kw in keywords))

    rows = []
    skipped = 0

    for idx, match in valid.iterrows():
        team1  = match['team1']
        team2  = match['team2']
        date   = match['date']
        winner = match['winner']
        venue  = match['venue']

        # Label
        team1_won = 1 if winner == team1 else 0

        # Team ratings
        r1 = get_team_rating(team1, date, team_ratings_df)
        r2 = get_team_rating(team2, date, team_ratings_df)

        # Playing XI ratings
        xi1 = match['team1_players']
        xi2 = match['team2_players']

        # Parse player lists (stored as string in CSV)
        if isinstance(xi1, str):
            xi1 = [p.strip().strip("'\"")
                   for p in xi1.strip("[]").split(',')
                   if p.strip()]
        if isinstance(xi2, str):
            xi2 = [p.strip().strip("'\"")
                   for p in xi2.strip("[]").split(',')
                   if p.strip()]

        if not xi1 or not xi2:
            skipped += 1
            continue

        # Batting and bowling ratings for both XIs
        bat1  = np.mean([get_player_batting_rating(p, date, batting_df) for p in xi1])
        bat2  = np.mean([get_player_batting_rating(p, date, batting_df) for p in xi2])
        bowl1 = np.mean([get_player_bowling_rating(p, date, bowling_df) for p in xi1])
        bowl2 = np.mean([get_player_bowling_rating(p, date, bowling_df) for p in xi2])

        # Form and H2H
        form1 = get_recent_form(team1, date, matches_df)
        form2 = get_recent_form(team2, date, matches_df)
        h2h   = get_h2h_form(team1, team2, date, matches_df)

        # Toss features
        toss_winner   = match['toss_winner']
        toss_decision = match['toss_decision']
        team1_won_toss   = int(toss_winner == team1)
        # team1 bats first if: they won toss and chose bat, OR lost toss and opponent chose field
        if toss_winner == team1:
            team1_bats_first = int(toss_decision == 'bat')
        else:
            team1_bats_first = int(toss_decision == 'field')

        # Home advantage
        home_adv = is_home(team1, venue)

        # Venue features
        vf = get_venue_features(venue, venue_df)

        rows.append({
            'match_id':               match['match_id'],
            'date':                   date,
            'team1':                  team1,
            'team2':                  team2,
            'venue':                  venue,
            'winner':                 winner,
            'team1_won':              team1_won,
            # Features
            'team1_rating':           r1,
            'team2_rating':           r2,
            'rating_diff':            r1 - r2,
            'batting_rating_diff':    bat1 - bat2,
            'bowling_rating_diff':    bowl1 - bowl2,
            'form_diff':              form1 - form2,
            'h2h_win_rate':           h2h,
            'team1_won_toss':         team1_won_toss,
            'team1_bats_first':       team1_bats_first,
            'home_advantage':         home_adv,
            'venue_avg_1st_innings':  vf['venue_avg_1st_innings'],
            'venue_chasing_win_rate': vf['venue_chasing_win_rate'],
            'venue_toss_bat_win_rate':vf['venue_toss_bat_win_rate'],
        })

    features_df = pd.DataFrame(rows)
    print(f"  Feature matrix built: {len(features_df)} rows "
          f"(skipped {skipped} matches with missing XI data)")
    return features_df


# ─────────────────────────────────────────────
# STEP 4: TRAIN AND EVALUATE MODEL
# ─────────────────────────────────────────────

FEATURE_COLS = [
    'team1_rating', 'team2_rating', 'rating_diff',
    'batting_rating_diff', 'bowling_rating_diff',
    'form_diff', 'h2h_win_rate',
    'team1_won_toss', 'team1_bats_first', 'home_advantage',
    'venue_avg_1st_innings', 'venue_chasing_win_rate',
    'venue_toss_bat_win_rate',
]


def train_model(features_df):
    """
    Temporal train/val/test split.
    Primary model: Logistic Regression (consistently outperforms XGBoost
    on this dataset size — 2000 matches, 13 features).
    XGBoost and Random Forest kept as benchmarks only.

    Scaler is fitted on train set only and applied to val/test —
    no data leakage through scaling.

    Returns: calibrated_lr, scaler (both needed at prediction time)
    """
    print("\nTraining pre-match model...")

    df = features_df.dropna(subset=FEATURE_COLS + ['team1_won']).copy()

    # Temporal split
    train = df[df['date'] <= TRAIN_CUTOFF]
    val   = df[(df['date'] > TRAIN_CUTOFF) & (df['date'] <= VAL_CUTOFF)]
    test  = df[df['date'] > VAL_CUTOFF]

    print(f"  Train: {len(train)} matches (up to {TRAIN_CUTOFF})")
    print(f"  Val:   {len(val)} matches (2023)")
    print(f"  Test:  {len(test)} matches (2024+)")

    X_train_raw = train[FEATURE_COLS].values
    y_train     = train['team1_won'].values
    X_val_raw   = val[FEATURE_COLS].values
    y_val       = val['team1_won'].values
    X_test_raw  = test[FEATURE_COLS].values
    y_test      = test['team1_won'].values

    # ── Scaler — fit on train only, apply to val/test ────────────
    # LR requires scaling. Fitted only on train to prevent leakage.
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val   = scaler.transform(X_val_raw)
    X_test  = scaler.transform(X_test_raw)

    # ── Train all three models for benchmarking ──────────────────
    lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    lr.fit(X_train, y_train)

    xgb = XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric='logloss', random_state=42, verbosity=0,
    )
    xgb.fit(X_train_raw, y_train,
            eval_set=[(X_val_raw, y_val)], verbose=False)

    rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                 random_state=42, n_jobs=-1)
    rf.fit(X_train_raw, y_train)

    print("\n  Model comparison on validation set (2023):")
    print(f"  {'Model':<25} {'Accuracy':>10} {'AUC-ROC':>10} {'F1':>10}")
    print(f"  {'-'*55}")
    for name, model, X in [
        ('Logistic Regression', lr,  X_val),
        ('XGBoost',             xgb, X_val_raw),
        ('Random Forest',       rf,  X_val_raw),
    ]:
        preds = model.predict(X)
        proba = model.predict_proba(X)[:, 1]
        acc   = accuracy_score(y_val, preds)
        auc   = roc_auc_score(y_val, proba)
        f1    = f1_score(y_val, preds)
        print(f"  {name:<25} {acc:>10.3f} {auc:>10.3f} {f1:>10.3f}")

    # ── Calibration — LR is primary model ────────────────────────
    # LR probabilities are already reasonably calibrated but isotonic
    # regression tightens this further on the val set.
    # IMPORTANT: CalibratedClassifierCV with cv='prefit' expects the
    # model's predict_proba to work — LR does this natively.
    # We wrap the scaler + LR into a pipeline-style approach:
    # calibrated_lr.predict_proba(X_scaled) — X must be scaled before calling.
    print("\n  Adding calibration layer (isotonic regression on val set)...")
    calibrated_lr = CalibratedClassifierCV(lr, method='sigmoid', cv='prefit')
    calibrated_lr.fit(X_val, y_val)

    # ── Final evaluation on test set (2024+) ─────────────────────
    print("\n  Final evaluation on TEST set (2024+, never seen during training):")
    print(f"  {'Model':<30} {'Acc':>8} {'AUC':>8} {'F1':>8} {'Brier':>8}")
    print(f"  {'-'*64}")
    for name, model, X in [
        ('LR (raw)',        lr,            X_test),
        ('LR (calibrated)', calibrated_lr, X_test),
        ('XGBoost',         xgb,           X_test_raw),
    ]:
        preds = model.predict(X)
        proba = model.predict_proba(X)[:, 1]
        acc   = accuracy_score(y_test, preds)
        auc   = roc_auc_score(y_test, proba)
        f1    = f1_score(y_test, preds)
        brier = brier_score_loss(y_test, proba)
        print(f"  {name:<30} {acc:>8.3f} {auc:>8.3f} {f1:>8.3f} {brier:>8.3f}")
    print(f"  (Brier: lower=better | 0.25=random | 0.0=perfect)")

    # ── LR feature coefficients (equivalent to importance) ───────
    coefs = pd.Series(np.abs(lr.coef_[0]), index=FEATURE_COLS)
    print("\n  Feature coefficients — Logistic Regression (abs value):")
    for feat, coef in coefs.sort_values(ascending=False).items():
        bar = '█' * int(coef * 10)
        print(f"  {feat:<30} {coef:.3f} {bar}")

    return calibrated_lr, scaler, features_df


# ─────────────────────────────────────────────
# STEP 5: PREDICTION FUNCTION
# ─────────────────────────────────────────────

def predict_prematch(
    team1, team2, venue, match_date,
    toss_winner, toss_decision,
    team1_xi, team2_xi,
    model, scaler,
    team_ratings_df, batting_df, bowling_df, venue_df, matches_df
):
    """
    Predict pre-match win probability for team1.

    Args:
        team1, team2      : team names (must match Cricsheet naming)
        venue             : ground name
        match_date        : datetime or date string 'YYYY-MM-DD'
        toss_winner       : team name that won the toss
        toss_decision     : 'bat' or 'field'
        team1_xi          : list of 11 player name strings (Cricsheet names)
        team2_xi          : list of 11 player name strings
        model             : calibrated Logistic Regression model
        scaler            : StandardScaler fitted on training data
                            MUST be applied before model.predict_proba()
        ... rating DataFrames from load_ratings()

    Returns dict with team1_win_prob, team2_win_prob, ratings,
    xi_strengths, feature_values, venue_context.

    NOTE ON SCALER:
        LR requires features to be on the same scale.
        The scaler was fitted ONLY on training data (pre-2023).
        At prediction time we apply scaler.transform() — not fit_transform().
        This is the correct pattern — no data leakage.
    """
    if isinstance(match_date, str):
        match_date = pd.Timestamp(match_date)

    # Team ratings
    r1 = get_team_rating(team1, match_date, team_ratings_df)
    r2 = get_team_rating(team2, match_date, team_ratings_df)

    # XI strengths
    xi1_strength = get_xi_strength(team1_xi, match_date, batting_df, bowling_df)
    xi2_strength = get_xi_strength(team2_xi, match_date, batting_df, bowling_df)

    bat_diff  = xi1_strength['avg_batting'] - xi2_strength['avg_batting']
    bowl_diff = xi1_strength['avg_bowling'] - xi2_strength['avg_bowling']

    # Form and H2H
    form1 = get_recent_form(team1, match_date, matches_df)
    form2 = get_recent_form(team2, match_date, matches_df)
    h2h   = get_h2h_form(team1, team2, match_date, matches_df)

    # Toss features
    team1_won_toss = int(toss_winner == team1)
    if toss_winner == team1:
        team1_bats_first = int(toss_decision == 'bat')
    else:
        team1_bats_first = int(toss_decision == 'field')

    # Home advantage
    home_country_keywords = {
        'India':        ['India', 'Mumbai', 'Delhi', 'Chennai', 'Kolkata',
                         'Bangalore', 'Hyderabad', 'Ahmedabad', 'Pune',
                         'Indore', 'Nagpur', 'Vizag', 'Rajkot', 'Ranchi',
                         'Dharamsala', 'Cuttack', 'Guwahati', 'Thiruvananthapuram'],
        'Australia':    ['Australia', 'Sydney', 'Melbourne', 'Brisbane',
                         'Adelaide', 'Perth', 'Hobart', 'Canberra', 'Darwin'],
        'England':      ['England', "Lord's", 'Oval', 'Edgbaston', 'Leeds',
                         'Headingley', 'Old Trafford', 'Trent Bridge',
                         'Southampton', 'Bristol', 'Cardiff', 'Chester-le-Street'],
        'New Zealand':  ['New Zealand', 'Auckland', 'Wellington', 'Christchurch',
                         'Hamilton', 'Napier', 'Dunedin', 'Nelson', 'Mount Maunganui'],
        'South Africa': ['South Africa', 'Johannesburg', 'Cape Town', 'Durban',
                         'Centurion', 'Port Elizabeth', 'Gqeberha', 'Bloemfontein',
                         'East London', 'Kimberley', 'Paarl', 'Benoni'],
        'Pakistan':     ['Pakistan', 'Karachi', 'Lahore', 'Islamabad', 'Faisalabad',
                         'Rawalpindi', 'Multan', 'Peshawar', 'Hyderabad'],
        'Sri Lanka':    ['Sri Lanka', 'Colombo', 'Kandy', 'Galle', 'Dambulla',
                         'Hambantota', 'Pallekele'],
        'West Indies':  ['Barbados', 'Jamaica', 'Trinidad', 'Tobago', 'Antigua',
                         'Guyana', 'St Lucia', 'Grenada', 'St Kitts', 'Dominica'],
        'Bangladesh':   ['Bangladesh', 'Dhaka', 'Chittagong', 'Mirpur',
                         'Sylhet', 'Fatullah'],
        'Zimbabwe':     ['Zimbabwe', 'Harare', 'Bulawayo'],
        'Afghanistan':  ['Afghanistan', 'Kabul', 'Sharjah', 'Kandahar'],
        'Ireland':      ['Ireland', 'Dublin', 'Belfast', 'Malahide', 'Clontarf'],
        'Scotland':     ['Scotland', 'Edinburgh', 'Glasgow', 'Aberdeen'],
    }
    home_adv = int(any(
        kw.lower() in str(venue).lower()
        for kw in home_country_keywords.get(team1, [])
    ))

    # Venue features
    vf = get_venue_features(venue, venue_df)

    # Build feature vector — order must match FEATURE_COLS exactly
    features = {
        'team1_rating':            r1,
        'team2_rating':            r2,
        'rating_diff':             r1 - r2,
        'batting_rating_diff':     bat_diff,
        'bowling_rating_diff':     bowl_diff,
        'form_diff':               form1 - form2,
        'h2h_win_rate':            h2h,
        'team1_won_toss':          team1_won_toss,
        'team1_bats_first':        team1_bats_first,
        'home_advantage':          home_adv,
        'venue_avg_1st_innings':   vf['venue_avg_1st_innings'],
        'venue_chasing_win_rate':  vf['venue_chasing_win_rate'],
        'venue_toss_bat_win_rate': vf['venue_toss_bat_win_rate'],
    }

    # Build raw feature array
    X_raw = np.array([[features[f] for f in FEATURE_COLS]])

    # Apply scaler — LR requires scaled features
    # scaler was fitted on training data only — apply transform here, not fit_transform
    X_scaled = scaler.transform(X_raw)

    # Predict
    proba      = model.predict_proba(X_scaled)[0]
    team1_prob = proba[1]
    team2_prob = proba[0]

    return {
        'team1':             team1,
        'team2':             team2,
        'team1_win_prob':    round(team1_prob * 100, 1),
        'team2_win_prob':    round(team2_prob * 100, 1),
        'team1_rating':      round(r1, 1),
        'team2_rating':      round(r2, 1),
        'team1_xi_strength': xi1_strength,
        'team2_xi_strength': xi2_strength,
        'feature_values':    features,
        'venue_context':     vf,
    }


def simulate_swap(team, player_out, player_in, xi, date,
                  batting_df, bowling_df,
                  other_team_xi, other_team,
                  model, scaler,
                  team_ratings_df, matches_df, venue_df,
                  venue, toss_winner, toss_decision):
    """
    What happens to win probability if one player is swapped?

    Args:
        team        : the team making the swap (treated as team1)
        player_out  : Cricsheet name of player being dropped
        player_in   : Cricsheet name of player coming in
        xi          : current list of 11 players for 'team'
        scaler      : same StandardScaler used during training — required for LR

    Returns dict with old_prob, new_prob, prob_change,
    batting/bowling change, and individual player ratings.
    """
    new_xi = [player_in if p == player_out else p for p in xi]

    old_result = predict_prematch(
        team, other_team, venue, date,
        toss_winner, toss_decision,
        xi, other_team_xi,
        model, scaler,
        team_ratings_df, batting_df, bowling_df, venue_df, matches_df
    )
    new_result = predict_prematch(
        team, other_team, venue, date,
        toss_winner, toss_decision,
        new_xi, other_team_xi,
        model, scaler,
        team_ratings_df, batting_df, bowling_df, venue_df, matches_df
    )

    old_xi_str = get_xi_strength(xi,     date, batting_df, bowling_df)
    new_xi_str = get_xi_strength(new_xi, date, batting_df, bowling_df)

    prob_change = new_result['team1_win_prob'] - old_result['team1_win_prob']

    return {
        'player_out':               player_out,
        'player_in':                player_in,
        'old_win_prob':             old_result['team1_win_prob'],
        'new_win_prob':             new_result['team1_win_prob'],
        'prob_change':              round(prob_change, 1),
        'batting_change':           round(new_xi_str['avg_batting']  - old_xi_str['avg_batting'],  2),
        'bowling_change':           round(new_xi_str['avg_bowling'] - old_xi_str['avg_bowling'], 2),
        'player_out_batting':       round(old_xi_str['player_batting'].get(player_out, 0), 1),
        'player_out_bowling':       round(old_xi_str['player_bowling'].get(player_out, 0), 1),
        'player_in_batting':        round(new_xi_str['player_batting'].get(player_in, 0), 1),
        'player_in_bowling':        round(new_xi_str['player_bowling'].get(player_in, 0), 1),
        'verdict': (f"Swapping {player_out} → {player_in} "
                    f"{'improves' if prob_change > 0 else 'reduces'} win probability "
                    f"by {abs(prob_change):.1f}%")
    }


# ─────────────────────────────────────────────
# STEP 6: VALIDATE ON KNOWN MATCH
# ─────────────────────────────────────────────

def validate_on_known_match(model, scaler, team_ratings_df, batting_df,
                             bowling_df, venue_df, matches_df):
    """
    Validate on 2023 ODI World Cup Final: India vs Australia.
    India lost — model should give India 55-65% pre-match (slight favourites).
    Also validates a swap: what if India dropped Siraj for Kuldeep Yadav?
    """
    print("\n--- Validation: 2023 ODI World Cup Final ---")
    print("India vs Australia · Narendra Modi Stadium · Nov 19 2023")
    print("Actual result: Australia won by 6 wickets\n")

    india_xi = ['RG Sharma', 'Shubman Gill', 'V Kohli', 'KL Rahul',
                'SS Iyer', 'HH Pandya', 'RA Jadeja',
                'Mohammed Shami', 'JJ Bumrah', 'Mohammed Siraj', 'KK Ahmed']

    australia_xi = ['DA Warner', 'MT Head', 'SPD Smith', 'MR Marsh',
                    'JP Inglis', 'GJ Maxwell', 'AT Carey',
                    'PA Cummins', 'MA Starc', 'JR Hazlewood', 'A Zampa']

    result = predict_prematch(
        team1='India', team2='Australia',
        venue='Narendra Modi Stadium, Ahmedabad',
        match_date='2023-11-18',
        toss_winner='Australia', toss_decision='field',
        team1_xi=india_xi, team2_xi=australia_xi,
        model=model, scaler=scaler,
        team_ratings_df=team_ratings_df,
        batting_df=batting_df, bowling_df=bowling_df,
        venue_df=venue_df, matches_df=matches_df,
    )

    print(f"  India win probability:     {result['team1_win_prob']}%")
    print(f"  Australia win probability: {result['team2_win_prob']}%")
    print(f"\n  India Elo:     {result['team1_rating']}  |  "
          f"Australia Elo: {result['team2_rating']}")
    print(f"  India avg batting:     {result['team1_xi_strength']['avg_batting']:.1f}  |  "
          f"Australia avg batting: {result['team2_xi_strength']['avg_batting']:.1f}")
    print(f"  India avg bowling:     {result['team1_xi_strength']['avg_bowling']:.1f}  |  "
          f"Australia avg bowling: {result['team2_xi_strength']['avg_bowling']:.1f}")
    print(f"\n  Venue avg 1st innings: {result['venue_context']['venue_avg_1st_innings']:.0f}")
    print(f"  Venue chasing win rate: {result['venue_context']['venue_chasing_win_rate']:.1%}")

    print(f"\n  All 13 feature values:")
    for k, v in result['feature_values'].items():
        print(f"    {k:<30} {v:.3f}")

    # Swap simulation: what if India played Kuldeep instead of Siraj?
    print(f"\n--- Swap Simulation: Siraj → Kuldeep Yadav ---")
    swap = simulate_swap(
        team='India', player_out='Mohammed Siraj', player_in='Kuldeep Yadav',
        xi=india_xi, date=pd.Timestamp('2023-11-18'),
        batting_df=batting_df, bowling_df=bowling_df,
        other_team_xi=australia_xi, other_team='Australia',
        model=model, scaler=scaler,
        team_ratings_df=team_ratings_df, matches_df=matches_df,
        venue_df=venue_df,
        venue='Narendra Modi Stadium, Ahmedabad',
        toss_winner='Australia', toss_decision='field',
    )
    print(f"  {swap['verdict']}")
    print(f"  Siraj  — batting: {swap['player_out_batting']}  "
          f"bowling: {swap['player_out_bowling']}")
    print(f"  Kuldeep — batting: {swap['player_in_batting']}  "
          f"bowling: {swap['player_in_bowling']}")

    return result


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_prematch_model():
    print("=" * 60)
    print("ODI Match Intelligence Engine — Pre-Match Model (Week 2)")
    print("=" * 60)

    # Load ratings
    (matches_df, team_ratings_df, batting_df,
     bowling_df, venue_df, deliveries_df) = load_ratings()

    # Build feature matrix
    features_df = build_feature_matrix(
        matches_df, team_ratings_df, batting_df,
        bowling_df, venue_df, deliveries_df
    )
    features_df.to_csv(f"{MODEL_FOLDER}/features.csv", index=False)
    print(f"  Saved features.csv")

    # Train — returns calibrated LR + scaler (both needed at prediction time)
    calibrated_lr, scaler, features_df = train_model(features_df)

    # Save model + scaler together — always load both as a pair
    with open(f"{MODEL_FOLDER}/prematch_model.pkl", 'wb') as f:
        pickle.dump({
            'model':        calibrated_lr,
            'scaler':       scaler,
            'feature_cols': FEATURE_COLS,
            'model_type':   'LogisticRegression_calibrated_isotonic',
            'trained_date': datetime.now().isoformat(),
            'note':         'Always apply scaler.transform(X) before model.predict_proba(X)',
        }, f)
    print(f"\n  Saved prematch_model.pkl (model + scaler bundled together)")

    # Validate on known match
    validate_on_known_match(
        calibrated_lr, scaler,
        team_ratings_df, batting_df, bowling_df, venue_df, matches_df
    )

    print("\n" + "=" * 60)
    print("PRE-MATCH MODEL COMPLETE")
    print("=" * 60)
    print(f"\nOutput files in: {MODEL_FOLDER}/")
    print("  ✓ features.csv         — 13-feature matrix for all matches")
    print("  ✓ prematch_model.pkl   — calibrated LR model + scaler bundled")
    print("\nNext step: Week 3 — 1st Innings Live Model")

    return calibrated_lr, scaler, features_df, matches_df, \
           team_ratings_df, batting_df, bowling_df, venue_df


if __name__ == "__main__":
    run_prematch_model()