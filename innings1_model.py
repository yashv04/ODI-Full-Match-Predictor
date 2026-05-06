"""
ODI Match Intelligence Engine
Week 3: 1st Innings Live Model

What this file does:
1. Builds ball-by-ball training data from all historical ODI 1st innings
2. Trains two models:
   - Score projector: predicts final 1st innings score at any ball (regression)
   - Win probability: converts projected score + venue context into win probability
3. Adds prediction intervals (10th–90th percentile range) using quantile regression
4. Provides predict_1st_innings() function used by the Streamlit app
5. Connects to pre-match probability as a prior (pre-match output flows in here)

HOW TO RUN:
    python innings1_model.py

REQUIRES:
    ratings_output/  — all 6 CSVs from rating_engine.py
    model_output/    — prematch_model.pkl from prematch_model.py

KEY DESIGN DECISION:
    During the 1st innings there is no target yet — so "win probability"
    means: given the current score at this ball, what will the final score
    be, and is that score likely to be defendable at this venue?

    This is a regression problem (predict final score) not classification.
    Win probability comes from: P(final_score > venue_average_chase_target)
    weighted by venue chasing win rate.
"""

import os
import pickle
import warnings
import pandas as pd
import numpy as np
from datetime import datetime

warnings.filterwarnings('ignore')

try:
    from xgboost import XGBRegressor
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import QuantileRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.preprocessing import StandardScaler
except ImportError:
    os.system("pip install xgboost scikit-learn --break-system-packages -q")
    from xgboost import XGBRegressor
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import QuantileRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RATINGS_FOLDER = "./ratings_output"
MODEL_FOLDER   = "./model_output"
os.makedirs(MODEL_FOLDER, exist_ok=True)

TRAIN_CUTOFF = "2022-12-31"
VAL_CUTOFF   = "2023-12-31"

# ODI phase definitions
POWERPLAY_END = 9    # overs 0–9  (balls 0–59)
MIDDLE_END    = 39   # overs 10–39 (balls 60–239)
DEATH_END     = 49   # overs 40–49 (balls 240–299)


# ─────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────

def load_data():
    print("Loading data...")
    deliveries_df   = pd.read_csv(f"{RATINGS_FOLDER}/deliveries.csv",
                                   parse_dates=['date'])
    matches_df      = pd.read_csv(f"{RATINGS_FOLDER}/matches.csv",
                                   parse_dates=['date'])
    venue_df        = pd.read_csv(f"{RATINGS_FOLDER}/venue_stats.csv")
    batting_df      = pd.read_csv(f"{RATINGS_FOLDER}/batting_ratings.csv",
                                   parse_dates=['date'])
    bowling_df      = pd.read_csv(f"{RATINGS_FOLDER}/bowling_ratings.csv",
                                   parse_dates=['date'])
    team_ratings_df = pd.read_csv(f"{RATINGS_FOLDER}/team_ratings.csv",
                                   parse_dates=['date'])

    print(f"  {len(deliveries_df):,} deliveries | "
          f"{len(matches_df):,} matches | "
          f"{len(venue_df)} venues")
    return deliveries_df, matches_df, venue_df, batting_df, bowling_df, team_ratings_df


# ─────────────────────────────────────────────
# STEP 2: BUILD BALL-BY-BALL FEATURE MATRIX
# ─────────────────────────────────────────────

def get_phase(over):
    """ODI phase: 0=powerplay (0-9), 1=middle (10-39), 2=death (40-49)"""
    if over <= POWERPLAY_END:   return 0
    elif over <= MIDDLE_END:    return 1
    else:                       return 2


def get_phase_name(over):
    if over <= POWERPLAY_END:   return 'powerplay'
    elif over <= MIDDLE_END:    return 'middle'
    else:                       return 'death'


def get_venue_features(venue, venue_df, min_matches=10):
    """Return venue stats. Falls back to global average if insufficient data."""
    row = venue_df[venue_df['venue'] == venue]
    global_avg = venue_df['avg_1st_innings_score'].mean()

    if len(row) == 0 or row.iloc[0].get('total_matches', 0) < min_matches:
        return {
            'venue_avg_score':         global_avg,
            'venue_chasing_win_rate':  venue_df['chasing_win_rate'].mean(),
            'venue_avg_powerplay':     venue_df.get('avg_powerplay_score',
                                        pd.Series([50])).mean(),
            'venue_avg_middle':        venue_df.get('avg_middle_score',
                                        pd.Series([130])).mean(),
            'venue_avg_death':         venue_df.get('avg_death_score',
                                        pd.Series([70])).mean(),
        }
    r = row.iloc[0]
    return {
        'venue_avg_score':         r['avg_1st_innings_score'],
        'venue_chasing_win_rate':  r['chasing_win_rate'],
        'venue_avg_powerplay':     r.get('avg_powerplay_score', 50),
        'venue_avg_middle':        r.get('avg_middle_score', 130),
        'venue_avg_death':         r.get('avg_death_score', 70),
    }


def get_team_rating_at(team, date, team_ratings_df, default=1000):
    """Latest weighted team rating before date."""
    subset = team_ratings_df[
        (team_ratings_df['team'] == team) &
        (team_ratings_df['date'] < date)
    ]
    if len(subset) == 0:
        return default
    return subset.sort_values('date').iloc[-1]['weighted_rating']


def get_avg_player_batting_rating(team, date, batting_df, default=25):
    """Average batting rating of a team's recent players at a date."""
    subset = batting_df[
        (batting_df['batting_team'] == team) &
        (batting_df['date'] < date) &
        (batting_df['date'] >= date - pd.DateOffset(months=12))
    ]
    if len(subset) == 0:
        return default
    # Take top 7 batters by avg rating (batting order proxy)
    top7 = (subset.groupby('player')['batting_rating']
            .mean()
            .nlargest(7)
            .mean())
    return top7


def get_avg_player_bowling_rating(team, date, bowling_df, default=15):
    """Average bowling rating of a team's recent bowlers at a date."""
    subset = bowling_df[
        (bowling_df['bowling_team'] == team) &
        (bowling_df['date'] < date) &
        (bowling_df['date'] >= date - pd.DateOffset(months=12))
    ]
    if len(subset) == 0:
        return default
    # Take top 5 bowlers by avg rating
    top5 = (subset.groupby('player')['bowling_rating']
            .mean()
            .nlargest(5)
            .mean())
    return top5


def build_innings1_features(deliveries_df, matches_df, venue_df,
                              batting_df, bowling_df, team_ratings_df):
    """
    Build ball-by-ball feature matrix for 1st innings.

    For every over-end (after over 1, 2, 3... 49), compute:
    - Current match state (runs, wickets, balls)
    - Derived features (CRR, run rate ahead/behind par)
    - Phase encoding
    - Venue context
    - Team strength proxies

    Label: actual final 1st innings score for that match

    Why over-end snapshots instead of every ball:
    Every-ball creates 300 rows per match (150,000+ total) which is
    computationally heavy and adds noise. Over-end snapshots (50 per match)
    give clean state representations and match how a real analyst would
    query the model ("after 15 overs, what's the projected score?").
    """
    print("Building 1st innings ball-by-ball features...")

    # Filter to 1st innings only
    inn1 = deliveries_df[deliveries_df['inning'] == 1].copy()

    # Get final scores per match (the label)
    final_scores = (inn1.groupby('match_id')['total_runs']
                    .sum()
                    .reset_index()
                    .rename(columns={'total_runs': 'final_score'}))

    # Get final wickets per match
    final_wickets = (inn1.groupby('match_id')['is_wicket']
                     .sum()
                     .reset_index()
                     .rename(columns={'is_wicket': 'final_wickets'}))

    # Merge match info
    match_info = matches_df[['match_id', 'date', 'team1', 'team2',
                              'venue', 'winner', 'result_type']].copy()

    # Only use matches with a valid result
    valid_matches = match_info[
        match_info['winner'].notna() &
        match_info['result_type'].isin(['normal', '', None])
    ]['match_id'].tolist()

    inn1 = inn1[inn1['match_id'].isin(valid_matches)].copy()

    # Compute cumulative stats at each legal ball
    inn1 = inn1.sort_values(['match_id', 'over', 'ball'])

    # Build cumulative columns per match
    inn1['cum_runs']    = inn1.groupby('match_id')['total_runs'].cumsum()
    inn1['cum_wickets'] = inn1.groupby('match_id')['is_wicket'].cumsum()
    inn1['cum_legal']   = inn1.groupby('match_id')['is_legal'].cumsum()

    # Take snapshot at end of each over (last legal ball in each over)
    over_snapshots = (inn1[inn1['is_legal']]
                      .sort_values(['match_id', 'over', 'ball'])
                      .groupby(['match_id', 'over'])
                      .last()
                      .reset_index())

    # Add final score label
    over_snapshots = over_snapshots.merge(final_scores, on='match_id', how='left')
    over_snapshots = over_snapshots.merge(final_wickets, on='match_id', how='left')
    # Drop columns that would collide with match_info to avoid _x/_y suffixes
    over_snapshots = over_snapshots.drop(columns=[c for c in ['date', 'venue'] if c in over_snapshots.columns])
    over_snapshots = over_snapshots.merge(
        match_info[['match_id', 'date', 'team1', 'team2', 'venue', 'winner']],
        on='match_id', how='left'
    )

    # Drop rows without final score
    over_snapshots = over_snapshots.dropna(subset=['final_score'])

    # ── Feature engineering ──────────────────────────────────────
    rows = []
    match_cache = {}  # cache team ratings per match to avoid repeated lookups

    for _, row in over_snapshots.iterrows():
        match_id    = row['match_id']
        over        = row['over']
        date        = row['date']
        venue       = row['venue']
        batting_tm  = row['batting_team']
        bowling_tm  = row['bowling_team']

        cum_runs    = row['cum_runs']
        cum_wickets = row['cum_wickets']
        cum_legal   = row['cum_legal']
        final_score = row['final_score']

        # Derived
        balls_bowled   = cum_legal
        balls_remaining = max(0, 300 - balls_bowled)
        overs_completed = balls_bowled / 6
        crr = cum_runs / overs_completed if overs_completed > 0 else 0
        wickets_remaining = max(0, 10 - cum_wickets)

        # Phase
        phase = get_phase(over)

        # Venue context (cached per venue)
        if venue not in match_cache.get('venues', {}):
            vf = get_venue_features(venue, venue_df)
            if 'venues' not in match_cache:
                match_cache['venues'] = {}
            match_cache['venues'][venue] = vf
        vf = match_cache['venues'][venue]

        # Par score at this point in the innings
        # Based on venue avg score and overs completed ratio
        par_score = vf['venue_avg_score'] * (balls_bowled / 300)
        ahead_of_par = cum_runs - par_score

        # Phase-specific par
        if phase == 0:
            phase_par = vf['venue_avg_powerplay'] * (balls_bowled / 60)
        elif phase == 1:
            phase_par = vf['venue_avg_powerplay'] + \
                        vf['venue_avg_middle'] * ((balls_bowled - 60) / 180)
        else:
            phase_par = (vf['venue_avg_powerplay'] +
                         vf['venue_avg_middle'] +
                         vf['venue_avg_death'] * ((balls_bowled - 240) / 60))

        # Team ratings (cached per match)
        if match_id not in match_cache:
            match_cache[match_id] = {
                'bat_rating':  get_avg_player_batting_rating(
                                   batting_tm, date, batting_df),
                'bowl_rating': get_avg_player_bowling_rating(
                                   bowling_tm, date, bowling_df),
                'team_rating': get_team_rating_at(batting_tm, date, team_ratings_df),
            }
        mc = match_cache[match_id]

        # Label: did batting team win?
        batting_team_won = int(row['winner'] == batting_tm)

        rows.append({
            'match_id':              match_id,
            'date':                  date,
            'over':                  over,
            'venue':                 venue,
            'batting_team':          batting_tm,
            # ── Core match state features ──
            'cum_runs':              cum_runs,
            'cum_wickets':           cum_wickets,
            'wickets_remaining':     wickets_remaining,
            'balls_bowled':          balls_bowled,
            'balls_remaining':       balls_remaining,
            'crr':                   round(crr, 4),
            'phase':                 phase,
            # ── Contextual features ──
            'ahead_of_par':          round(ahead_of_par, 2),
            'venue_avg_score':       vf['venue_avg_score'],
            'venue_chasing_win_rate':vf['venue_chasing_win_rate'],
            'batting_team_rating':   mc['bat_rating'],
            'bowling_team_rating':   mc['bowl_rating'],
            'team_elo':              mc['team_rating'],
            # ── Labels ──
            'final_score':           final_score,
            'batting_team_won':      batting_team_won,
        })

    features_df = pd.DataFrame(rows)
    print(f"  Built {len(features_df):,} over-snapshots from "
          f"{features_df['match_id'].nunique():,} matches")
    return features_df


# ─────────────────────────────────────────────
# STEP 3: TRAIN SCORE PROJECTION MODEL
# ─────────────────────────────────────────────

SCORE_FEATURES = [
    'cum_runs',
    'cum_wickets',
    'wickets_remaining',
    'balls_bowled',
    'balls_remaining',
    'crr',
    'phase',
    'ahead_of_par',
    'venue_avg_score',
    'venue_chasing_win_rate',
    'batting_team_rating',
    'bowling_team_rating',
    'team_elo',
]


def train_score_model(features_df):
    """
    Train three models:
    1. Point estimate: GradientBoosting predicting final_score
    2. Lower bound:   Quantile regression at 10th percentile
    3. Upper bound:   Quantile regression at 90th percentile

    Together these give: "Projected score: 287 (range: 261–314)"

    Temporal split same as pre-match model for consistency.
    """
    print("\nTraining 1st innings score projection model...")

    df = features_df.dropna(subset=SCORE_FEATURES + ['final_score']).copy()

    train = df[df['date'] <= TRAIN_CUTOFF]
    val   = df[(df['date'] > TRAIN_CUTOFF) & (df['date'] <= VAL_CUTOFF)]
    test  = df[df['date'] > VAL_CUTOFF]

    print(f"  Train: {len(train):,} snapshots ({train['match_id'].nunique()} matches)")
    print(f"  Val:   {len(val):,} snapshots ({val['match_id'].nunique()} matches)")
    print(f"  Test:  {len(test):,} snapshots ({test['match_id'].nunique()} matches)")

    X_train = train[SCORE_FEATURES].values
    y_train = train['final_score'].values
    X_val   = val[SCORE_FEATURES].values
    y_val   = val['final_score'].values
    X_test  = test[SCORE_FEATURES].values
    y_test  = test['final_score'].values

    # ── Point estimate model — GradientBoosting ──────────────────
    # GBR chosen over XGBRegressor here because it has better
    # out-of-box calibration for score prediction without tuning
    gbr = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        min_samples_leaf=10,
        random_state=42,
    )
    gbr.fit(X_train, y_train)

    # ── Quantile models for prediction intervals ─────────────────
    # These give the 10th and 90th percentile of the score distribution
    # "The team will most likely score between X and Y"
    # Using XGBRegressor with quantile objective — faster than sklearn QuantileRegressor
    xgb_low = XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=0.10,
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        verbosity=0,
    )
    xgb_high = XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=0.90,
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        verbosity=0,
    )
    xgb_low.fit(X_train, y_train)
    xgb_high.fit(X_train, y_train)

    # ── Evaluation by over block ─────────────────────────────────
    print("\n  Score prediction MAE by over block (test set):")
    print(f"  {'Over range':<15} {'MAE':>8} {'RMSE':>8} {'Samples':>8}")
    print(f"  {'-'*39}")

    for label, ov_min, ov_max in [
        ('Overs 1–10',  0,  9),
        ('Overs 11–20', 10, 19),
        ('Overs 21–30', 20, 29),
        ('Overs 31–40', 30, 39),
        ('Overs 41–49', 40, 49),
    ]:
        mask = (test['over'] >= ov_min) & (test['over'] <= ov_max)
        if mask.sum() == 0:
            continue
        X_block = test[mask][SCORE_FEATURES].values
        y_block = test[mask]['final_score'].values
        preds   = gbr.predict(X_block)
        mae     = mean_absolute_error(y_block, preds)
        rmse    = np.sqrt(mean_squared_error(y_block, preds))
        print(f"  {label:<15} {mae:>8.1f} {rmse:>8.1f} {mask.sum():>8}")

    # Overall test MAE
    overall_preds = gbr.predict(X_test)
    overall_mae   = mean_absolute_error(y_test, overall_preds)
    overall_rmse  = np.sqrt(mean_squared_error(y_test, overall_preds))
    print(f"\n  Overall test MAE:  {overall_mae:.1f} runs")
    print(f"  Overall test RMSE: {overall_rmse:.1f} runs")
    print(f"  (MAE of ~25-35 runs is expected — early overs have highest uncertainty)")

    # Feature importances
    importances = pd.Series(gbr.feature_importances_, index=SCORE_FEATURES)
    print("\n  Feature importances (GradientBoosting):")
    for feat, imp in importances.sort_values(ascending=False).head(8).items():
        bar = '█' * int(imp * 100)
        print(f"  {feat:<30} {imp:.3f} {bar}")

    return gbr, xgb_low, xgb_high


# ─────────────────────────────────────────────
# STEP 4: WIN PROBABILITY FROM PROJECTED SCORE
# ─────────────────────────────────────────────

def score_to_win_probability(projected_score, venue, venue_df,
                              pre_match_prob=0.5, weight_prematch=0.2):
    """
    Convert a projected 1st innings score into win probability for batting team.

    Logic:
    1. Base probability from venue: how often does a team scoring
       'projected_score' at this venue win?
       P_venue = sigmoid((projected_score - venue_avg) / venue_std * 2)

    2. Blend with pre-match probability as a prior:
       final_P = (1 - weight) * P_venue + weight * pre_match_prob

       The pre-match prior has 20% weight — it matters early in the innings
       when score projection is uncertain, but fades as the innings progresses.

    3. Adjust by venue chasing win rate:
       If this is a chasing-friendly venue (chasing_win_rate > 0.5),
       the batting-first team has a slight disadvantage.

    Returns float 0–1: win probability for batting (1st innings) team.
    """
    vf = get_venue_features(venue, venue_df)
    avg   = vf['venue_avg_score']
    chase = vf['venue_chasing_win_rate']

    # How many runs above/below average is the projected score?
    # Use venue std approximation: std ≈ avg * 0.15 (typical for ODI scores)
    venue_std = max(avg * 0.15, 20)  # minimum std of 20 to avoid division issues

    # Sigmoid of normalised excess: >0 means above average = batting advantage
    z = (projected_score - avg) / venue_std
    p_score_based = 1 / (1 + np.exp(-z))

    # Venue chasing adjustment
    # If chasing_win_rate = 0.6, batting-first win rate ≈ 0.4
    # Scale our probability by this base rate
    batting_first_base_rate = 1 - chase
    p_adjusted = p_score_based * batting_first_base_rate * 2
    p_adjusted = max(0.05, min(0.95, p_adjusted))  # clip to [5%, 95%]

    # Blend with pre-match prior (decays with innings progress)
    final_p = (1 - weight_prematch) * p_adjusted + weight_prematch * pre_match_prob

    return round(final_p, 4)


# ─────────────────────────────────────────────
# STEP 5: PREDICTION FUNCTION
# ─────────────────────────────────────────────

def predict_1st_innings(
    cum_runs, cum_wickets, balls_bowled,
    batting_team, bowling_team, venue, match_date,
    gbr_model, xgb_low, xgb_high,
    venue_df, batting_df, bowling_df, team_ratings_df,
    pre_match_prob=0.5,
):
    """
    Predict projected final score + win probability during 1st innings.

    Args:
        cum_runs      : runs scored so far
        cum_wickets   : wickets fallen so far
        balls_bowled  : legal balls bowled so far
        batting_team  : name of batting team (Cricsheet format)
        bowling_team  : name of bowling team
        venue         : ground name
        match_date    : pd.Timestamp or 'YYYY-MM-DD' string
        gbr_model     : trained GradientBoostingRegressor (point estimate)
        xgb_low       : trained XGBRegressor at 10th percentile
        xgb_high      : trained XGBRegressor at 90th percentile
        venue_df      : venue stats DataFrame
        batting_df    : batting ratings DataFrame
        bowling_df    : bowling ratings DataFrame
        team_ratings_df: team Elo ratings DataFrame
        pre_match_prob: pre-match win probability for batting team (0–1)
                        from predict_prematch() — used as Bayesian prior

    Returns dict:
        projected_score      : point estimate of final score
        score_low            : 10th percentile (pessimistic)
        score_high           : 90th percentile (optimistic)
        win_probability      : batting team win probability (0–100)
        phase                : current phase name
        ahead_of_par         : runs ahead of (+) or behind (-) venue par
        par_score_at_end     : what venue average suggests at innings end
        current_rr           : current run rate
        required_rr_for_par  : run rate needed from here to hit venue par
        summary              : human-readable one-line summary
    """
    if isinstance(match_date, str):
        match_date = pd.Timestamp(match_date)

    # Validate inputs
    cum_wickets   = max(0, min(10, cum_wickets))
    balls_bowled  = max(1, min(299, balls_bowled))
    balls_remaining = max(1, 300 - balls_bowled)
    overs_completed = balls_bowled / 6
    over            = int(balls_bowled // 6)
    wickets_remaining = max(0, 10 - cum_wickets)

    crr = cum_runs / overs_completed if overs_completed > 0 else 0

    phase = get_phase(over)

    # Venue features
    vf = get_venue_features(venue, venue_df)
    par_score_at_end = vf['venue_avg_score']

    # Par score right now (proportional to balls bowled)
    par_now     = par_score_at_end * (balls_bowled / 300)
    ahead_of_par = cum_runs - par_now

    # Runs needed from here to hit par
    runs_to_par = max(0, par_score_at_end - cum_runs)
    rr_for_par  = runs_to_par / (balls_remaining / 6) if balls_remaining > 6 else 0

    # Team ratings
    bat_rating  = get_avg_player_batting_rating(
                      batting_team, match_date, batting_df)
    bowl_rating = get_avg_player_bowling_rating(
                      bowling_team, match_date, bowling_df)
    team_elo    = get_team_rating_at(batting_team, match_date, team_ratings_df)

    # Feature vector — must match SCORE_FEATURES order exactly
    X = np.array([[
        cum_runs,
        cum_wickets,
        wickets_remaining,
        balls_bowled,
        balls_remaining,
        crr,
        phase,
        ahead_of_par,
        vf['venue_avg_score'],
        vf['venue_chasing_win_rate'],
        bat_rating,
        bowl_rating,
        team_elo,
    ]])

    # Predictions
    projected = float(gbr_model.predict(X)[0])
    low       = float(xgb_low.predict(X)[0])
    high      = float(xgb_high.predict(X)[0])

    # Ensure logical ordering and clip
    projected = max(cum_runs, min(500, projected))
    low       = max(cum_runs, min(projected, low))
    high      = max(projected, min(500, high))

    # Win probability: weight of pre-match prior decays as innings progresses
    # At ball 1: pre-match has 40% weight
    # At ball 150: pre-match has 20% weight
    # At ball 280: pre-match has 5% weight
    prematch_weight = max(0.05, 0.40 - (balls_bowled / 300) * 0.35)

    win_prob = score_to_win_probability(
        projected_score=projected,
        venue=venue,
        venue_df=venue_df,
        pre_match_prob=pre_match_prob,
        weight_prematch=prematch_weight,
    )
    win_prob_pct = round(win_prob * 100, 1)

    # Human-readable summary
    phase_name = get_phase_name(over)
    par_status = f"{'ahead of' if ahead_of_par >= 0 else 'behind'} par by {abs(ahead_of_par):.0f}"
    summary = (f"Over {over} | {cum_runs}/{cum_wickets} | "
               f"{par_status} | Projected: {projected:.0f} "
               f"({low:.0f}–{high:.0f}) | Win: {win_prob_pct}%")

    return {
        'over':                 over,
        'phase':                phase_name,
        'cum_runs':             cum_runs,
        'cum_wickets':          cum_wickets,
        'balls_bowled':         balls_bowled,
        'balls_remaining':      balls_remaining,
        'current_rr':           round(crr, 2),
        'wickets_remaining':    wickets_remaining,
        'projected_score':      round(projected),
        'score_low':            round(low),
        'score_high':           round(high),
        'win_probability':      win_prob_pct,
        'par_score_at_end':     round(par_score_at_end),
        'ahead_of_par':         round(ahead_of_par, 1),
        'required_rr_for_par':  round(rr_for_par, 2),
        'pre_match_prob_used':  round(pre_match_prob * 100, 1),
        'prematch_weight':      round(prematch_weight, 2),
        'summary':              summary,
    }


# ─────────────────────────────────────────────
# STEP 6: VALIDATE ON KNOWN MATCH
# ─────────────────────────────────────────────

def validate_on_known_match(gbr, xgb_low, xgb_high,
                             venue_df, batting_df, bowling_df, team_ratings_df):
    """
    Validate on 2023 WC Final — India's 1st innings.
    India scored 240. Validate that projections at over 10, 25, 40
    trend toward the actual final score.

    Known states from that match:
    Over 10: India ~58/0  (Shubman Gill dismissed early in reality but ~60/1)
    Over 25: India ~122/3
    Over 40: India ~193/5
    Final:   India 240 all out
    """
    print("\n--- Validate: 2023 WC Final — India 1st innings ---")
    print("India scored 240. Pre-match win prob: 72.7% (from Week 2 model)\n")
    print(f"  {'Stage':<12} {'Score':<10} {'Projected':<12} "
          f"{'Range':<16} {'Win%':<8} {'Par status'}")
    print(f"  {'-'*68}")

    stages = [
        ("Over 10",  58,  1,  60, "India"),
        ("Over 25",  122, 3,  150, "India"),
        ("Over 40",  193, 5,  240, "India"),
        ("Final",    240, 10, 300, "India"),
    ]

    for label, runs, wkts, balls, team in stages:
        result = predict_1st_innings(
            cum_runs=runs, cum_wickets=wkts, balls_bowled=balls,
            batting_team='India', bowling_team='Australia',
            venue='Narendra Modi Stadium, Ahmedabad',
            match_date='2023-11-19',
            gbr_model=gbr, xgb_low=xgb_low, xgb_high=xgb_high,
            venue_df=venue_df, batting_df=batting_df,
            bowling_df=bowling_df, team_ratings_df=team_ratings_df,
            pre_match_prob=0.727,  # from Week 2 output
        )
        par_str = (f"+{result['ahead_of_par']:.0f}"
                   if result['ahead_of_par'] >= 0
                   else f"{result['ahead_of_par']:.0f}")
        print(f"  {label:<12} {runs}/{wkts:<7} "
              f"{result['projected_score']:<12} "
              f"{result['score_low']}–{result['score_high']:<10} "
              f"{result['win_probability']}%    {par_str}")

    print(f"\n  Actual final score: 240")
    print(f"  Key insight: projections should converge toward 240 as innings progresses")
    print(f"  Win% should decline as India fell below par in the final overs")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_innings1_model():
    print("=" * 60)
    print("ODI Match Intelligence Engine — 1st Innings Model (Week 3)")
    print("=" * 60)

    # Load data
    (deliveries_df, matches_df, venue_df,
     batting_df, bowling_df, team_ratings_df) = load_data()

    # Build features
    features_df = build_innings1_features(
        deliveries_df, matches_df, venue_df,
        batting_df, bowling_df, team_ratings_df
    )
    features_df.to_csv(f"{MODEL_FOLDER}/innings1_features.csv", index=False)
    print(f"  Saved innings1_features.csv")

    # Train models
    gbr, xgb_low, xgb_high = train_score_model(features_df)

    # Save all three models
    with open(f"{MODEL_FOLDER}/innings1_model.pkl", 'wb') as f:
        pickle.dump({
            'gbr':           gbr,
            'xgb_low':       xgb_low,
            'xgb_high':      xgb_high,
            'score_features': SCORE_FEATURES,
            'trained_date':  datetime.now().isoformat(),
            'note': (
                'gbr = point estimate (GradientBoosting), '
                'xgb_low = 10th percentile, '
                'xgb_high = 90th percentile. '
                'Use predict_1st_innings() for predictions.'
            ),
        }, f)
    print(f"\n  Saved innings1_model.pkl")

    # Validate
    validate_on_known_match(
        gbr, xgb_low, xgb_high,
        venue_df, batting_df, bowling_df, team_ratings_df
    )

    print("\n" + "=" * 60)
    print("1ST INNINGS MODEL COMPLETE")
    print("=" * 60)
    print(f"\nOutput files in: {MODEL_FOLDER}/")
    print("  ✓ innings1_features.csv  — ball-by-ball feature matrix")
    print("  ✓ innings1_model.pkl     — 3 models: point + low + high")
    print("\nNext step: Week 4 — 2nd Innings Live Model + Full Integration")

    return gbr, xgb_low, xgb_high, features_df


if __name__ == "__main__":
    run_innings1_model()
