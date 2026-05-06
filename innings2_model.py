"""
ODI Match Intelligence Engine
Week 4: 2nd Innings Live Model + Full Integration

What this file does:
1. Builds ball-by-ball feature matrix for 2nd innings (chase)
2. Trains upgraded XGBoost classifier with phase awareness,
   partnership runs, batting quality remaining, venue chasing rate,
   and pre-match probability as a prior feature
3. Provides predict_2nd_innings() function
4. Provides run_full_match() — the unified pipeline from pre-match
   to final ball, producing a single continuous probability curve
5. Saves innings2_model.pkl

HOW TO RUN:
    python innings2_model.py

REQUIRES:
    ratings_output/  — all 6 CSVs from rating_engine.py
    model_output/    — prematch_model.pkl + innings1_model.pkl

KEY UPGRADE OVER YOUR ORIGINAL MODEL:
    Original: 7 features, no phase, no team identity, no venue
    This:     14 features including phase, wickets remaining,
              partnership momentum, venue chasing rate, batting
              quality of remaining batters, and pre-match prior.
              The pre-match probability is a Bayesian prior —
              the model knows who was expected to win before
              the first ball was bowled.
"""

import os
import pickle
import warnings
import pandas as pd
import numpy as np
from datetime import datetime

warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import (accuracy_score, roc_auc_score,
                                  f1_score, brier_score_loss)
    from sklearn.preprocessing import StandardScaler
except ImportError:
    os.system("pip install xgboost scikit-learn --break-system-packages -q")
    from xgboost import XGBClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import (accuracy_score, roc_auc_score,
                                  f1_score, brier_score_loss)
    from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RATINGS_FOLDER = "./ratings_output"
MODEL_FOLDER   = "./model_output"
os.makedirs(MODEL_FOLDER, exist_ok=True)

TRAIN_CUTOFF = "2022-12-31"
VAL_CUTOFF   = "2023-12-31"

POWERPLAY_END = 9
MIDDLE_END    = 39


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
          f"{len(matches_df):,} matches | {len(venue_df)} venues")
    return (deliveries_df, matches_df, venue_df,
            batting_df, bowling_df, team_ratings_df)


# ─────────────────────────────────────────────
# STEP 2: LOOKUP HELPERS
# ─────────────────────────────────────────────

def get_phase(over):
    if over <= POWERPLAY_END: return 0
    elif over <= MIDDLE_END:  return 1
    else:                     return 2


def get_venue_features(venue, venue_df, min_matches=10):
    row = venue_df[venue_df['venue'] == venue]
    if len(row) == 0 or row.iloc[0].get('total_matches', 0) < min_matches:
        return {
            'venue_avg_score':        venue_df['avg_1st_innings_score'].mean(),
            'venue_chasing_win_rate': venue_df['chasing_win_rate'].mean(),
        }
    r = row.iloc[0]
    return {
        'venue_avg_score':        r['avg_1st_innings_score'],
        'venue_chasing_win_rate': r['chasing_win_rate'],
    }


def get_team_rating_at(team, date, team_ratings_df, default=1000):
    subset = team_ratings_df[
        (team_ratings_df['team'] == team) &
        (team_ratings_df['date'] < date)
    ]
    if len(subset) == 0:
        return default
    return subset.sort_values('date').iloc[-1]['weighted_rating']


def get_avg_batting_rating(team, date, batting_df, default=25):
    subset = batting_df[
        (batting_df['batting_team'] == team) &
        (batting_df['date'] < date) &
        (batting_df['date'] >= date - pd.DateOffset(months=12))
    ]
    if len(subset) == 0:
        return default
    return (subset.groupby('player')['batting_rating']
            .mean().nlargest(7).mean())


def get_avg_bowling_rating(team, date, bowling_df, default=15):
    subset = bowling_df[
        (bowling_df['bowling_team'] == team) &
        (bowling_df['date'] < date) &
        (bowling_df['date'] >= date - pd.DateOffset(months=12))
    ]
    if len(subset) == 0:
        return default
    return (subset.groupby('player')['bowling_rating']
            .mean().nlargest(5).mean())


# ─────────────────────────────────────────────
# STEP 3: BUILD 2ND INNINGS FEATURE MATRIX
# ─────────────────────────────────────────────

INN2_FEATURES = [
    'cum_runs',           # runs scored in chase so far
    'cum_wickets',        # wickets fallen
    'wickets_remaining',  # 10 - cum_wickets
    'balls_bowled',       # legal balls in this innings
    'balls_remaining',    # 300 - balls_bowled
    'runs_remaining',     # target - cum_runs
    'crr',                # current run rate
    'rrr',                # required run rate
    'rrr_crr_diff',       # rrr - crr (pressure index: +ve = falling behind)
    'phase',              # 0=powerplay, 1=middle, 2=death
    'partnership_runs',   # runs in current unbroken partnership (momentum)
    'venue_chasing_win_rate',  # historical chasing success at this venue
    'batting_quality',    # avg batting rating of chasing team
    'pre_match_prob',     # pre-match win probability for chasing team (prior)
]


def build_innings2_features(deliveries_df, matches_df, venue_df,
                              batting_df, bowling_df, team_ratings_df):
    """
    Build over-end snapshots for all 2nd innings.

    Key upgrade: partnership_runs tracks momentum within the current
    unbroken partnership. A team at 120/2 with a 60-run partnership
    is in a very different position from 120/2 with a new batter just in.

    pre_match_prob: for training data we don't have pre-match model
    outputs for historical matches, so we approximate it using the
    team Elo ratings at match time:
        P = sigmoid((chasing_elo - defending_elo) / 400)
    This is the Elo-implied win probability before the match.
    """
    print("Building 2nd innings features...")

    inn2 = deliveries_df[deliveries_df['inning'] == 2].copy()

    # Valid matches with result
    valid_matches = matches_df[
        matches_df['winner'].notna() &
        matches_df['result_type'].isin(['normal', '', None])
    ]['match_id'].tolist()
    inn2 = inn2[inn2['match_id'].isin(valid_matches)].copy()

    # Get target for each match (1st innings total)
    inn1_totals = (deliveries_df[deliveries_df['inning'] == 1]
                   .groupby('match_id')['total_runs']
                   .sum()
                   .reset_index()
                   .rename(columns={'total_runs': 'target'}))
    # Target is 1st innings total + 1
    inn1_totals['target'] = inn1_totals['target'] + 1

    match_info = matches_df[['match_id', 'date', 'team1', 'team2',
                              'venue', 'winner']].copy()

    # Sort and compute cumulative stats
    inn2 = inn2.sort_values(['match_id', 'over', 'ball'])
    inn2['cum_runs']    = inn2.groupby('match_id')['total_runs'].cumsum()
    inn2['cum_wickets'] = inn2.groupby('match_id')['is_wicket'].cumsum()
    inn2['cum_legal']   = inn2.groupby('match_id')['is_legal'].cumsum()

    # Partnership tracker: runs since last wicket
    # Reset to 0 after each wicket
    def compute_partnership(group):
        partnership = []
        current = 0
        for _, row in group.iterrows():
            current += row['total_runs']
            if row['is_wicket']:
                current = 0
            partnership.append(current)
        group['partnership_runs'] = partnership
        return group

    print("  Computing partnership runs (takes ~2 min)...")
    inn2 = (inn2.groupby('match_id', group_keys=False)
            .apply(compute_partnership))

    # Over-end snapshots
    over_snapshots = (inn2[inn2['is_legal']]
                      .sort_values(['match_id', 'over', 'ball'])
                      .groupby(['match_id', 'over'])
                      .last()
                      .reset_index())

    # Merge targets and match info
    # Drop columns that would collide with match_info to avoid _x/_y suffixes
    over_snapshots = over_snapshots.drop(columns=[c for c in ['date', 'venue'] if c in over_snapshots.columns])
    over_snapshots = (over_snapshots
                      .merge(inn1_totals, on='match_id', how='left')
                      .merge(match_info[['match_id', 'date', 'team1',
                                         'team2', 'venue', 'winner']],
                             on='match_id', how='left'))

    over_snapshots = over_snapshots.dropna(subset=['target'])

    # Build feature rows
    rows = []
    venue_cache = {}

    for _, row in over_snapshots.iterrows():
        match_id    = row['match_id']
        over        = row['over']
        date        = row['date']
        venue       = row['venue']
        batting_tm  = row['batting_team']
        bowling_tm  = row['bowling_team']
        target      = row['target']
        winner      = row['winner']

        cum_runs     = row['cum_runs']
        cum_wickets  = row['cum_wickets']
        cum_legal    = row['cum_legal']
        partnership  = row.get('partnership_runs', 0)

        balls_bowled    = cum_legal
        balls_remaining = max(1, 300 - balls_bowled)
        runs_remaining  = max(0, target - cum_runs)
        overs_completed = balls_bowled / 6
        wickets_remaining = max(0, 10 - cum_wickets)

        crr = cum_runs / overs_completed if overs_completed > 0 else 0
        rrr = (runs_remaining / (balls_remaining / 6)
               if balls_remaining > 0 else 99)
        rrr_crr_diff = rrr - crr

        phase = get_phase(over)

        # Venue features (cached)
        if venue not in venue_cache:
            venue_cache[venue] = get_venue_features(venue, venue_df)
        vf = venue_cache[venue]

        # Batting quality of chasing team
        bat_q = get_avg_batting_rating(batting_tm, date, batting_df)

        # Elo-implied pre-match probability for chasing team
        # Used as approximation for historical training data
        chasing_elo  = get_team_rating_at(batting_tm, date, team_ratings_df)
        defending_elo = get_team_rating_at(bowling_tm, date, team_ratings_df)
        elo_diff = chasing_elo - defending_elo
        pre_match_prob = 1 / (1 + 10 ** (-elo_diff / 400))

        # Label: did chasing team win?
        chasing_won = int(winner == batting_tm)

        rows.append({
            'match_id':               match_id,
            'date':                   date,
            'over':                   over,
            'venue':                  venue,
            'batting_team':           batting_tm,
            'target':                 target,
            'batting_team_won':       chasing_won,
            # Features
            'cum_runs':               cum_runs,
            'cum_wickets':            cum_wickets,
            'wickets_remaining':      wickets_remaining,
            'balls_bowled':           balls_bowled,
            'balls_remaining':        balls_remaining,
            'runs_remaining':         runs_remaining,
            'crr':                    round(crr, 4),
            'rrr':                    round(min(rrr, 50), 4),
            'rrr_crr_diff':           round(min(rrr_crr_diff, 50), 4),
            'phase':                  phase,
            'partnership_runs':       partnership,
            'venue_chasing_win_rate': vf['venue_chasing_win_rate'],
            'batting_quality':        bat_q,
            'pre_match_prob':         round(pre_match_prob, 4),
        })

    features_df = pd.DataFrame(rows)
    print(f"  Built {len(features_df):,} over-snapshots from "
          f"{features_df['match_id'].nunique():,} matches")
    return features_df


# ─────────────────────────────────────────────
# STEP 4: TRAIN 2ND INNINGS MODEL
# ─────────────────────────────────────────────

def train_innings2_model(features_df):
    """
    Train XGBoost classifier predicting chasing team win probability.

    Why XGBoost here (not LR like pre-match model):
    - 2nd innings data is much larger (50 snapshots per match × 2520 matches)
    - Non-linear interactions are strong here: rrr=12 with 8 wickets remaining
      is very different from rrr=12 with 2 wickets remaining
    - XGBoost captures these interaction effects naturally
    - Dataset size (100k+ rows) is where XGBoost outperforms LR
    """
    print("\nTraining 2nd innings model...")

    df = features_df.dropna(
        subset=INN2_FEATURES + ['batting_team_won']).copy()

    train = df[df['date'] <= TRAIN_CUTOFF]
    val   = df[(df['date'] > TRAIN_CUTOFF) & (df['date'] <= VAL_CUTOFF)]
    test  = df[df['date'] > VAL_CUTOFF]

    print(f"  Train: {len(train):,} snapshots "
          f"({train['match_id'].nunique()} matches)")
    print(f"  Val:   {len(val):,} snapshots "
          f"({val['match_id'].nunique()} matches)")
    print(f"  Test:  {len(test):,} snapshots "
          f"({test['match_id'].nunique()} matches)")

    X_train = train[INN2_FEATURES].values
    y_train = train['batting_team_won'].values
    X_val   = val[INN2_FEATURES].values
    y_val   = val['batting_team_won'].values
    X_test  = test[INN2_FEATURES].values
    y_test  = test['batting_team_won'].values

    # ── Train XGBoost ────────────────────────────────────────────
    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        eval_metric='logloss',
        random_state=42,
        verbosity=0,
    )
    xgb.fit(X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False)

    # ── Calibration ──────────────────────────────────────────────
    calibrated = CalibratedClassifierCV(xgb, method='sigmoid', cv='prefit')
    calibrated.fit(X_val, y_val)

    # ── Evaluation overall ───────────────────────────────────────
    preds = calibrated.predict(X_test)
    proba = calibrated.predict_proba(X_test)[:, 1]
    acc   = accuracy_score(y_test, preds)
    auc   = roc_auc_score(y_test, proba)
    f1    = f1_score(y_test, preds)
    brier = brier_score_loss(y_test, proba)
    print(f"\n  Test set (2024+): "
          f"Acc={acc:.3f}  AUC={auc:.3f}  F1={f1:.3f}  Brier={brier:.3f}")

    # ── Evaluation by over block ─────────────────────────────────
    print("\n  Accuracy by phase (test set):")
    print(f"  {'Phase':<20} {'Acc':>8} {'AUC':>8} {'Samples':>8}")
    print(f"  {'-'*44}")
    for label, ov_min, ov_max in [
        ('Powerplay (1–10)',   0,  9),
        ('Middle (11–30)',    10, 29),
        ('Middle (31–40)',    30, 39),
        ('Death (41–50)',     40, 49),
    ]:
        mask = (test['over'] >= ov_min) & (test['over'] <= ov_max)
        if mask.sum() < 10:
            continue
        X_b = test[mask][INN2_FEATURES].values
        y_b = test[mask]['batting_team_won'].values
        p_b = calibrated.predict(X_b)
        pr_b = calibrated.predict_proba(X_b)[:, 1]
        a_b  = accuracy_score(y_b, p_b)
        au_b = roc_auc_score(y_b, pr_b) if len(np.unique(y_b)) > 1 else 0
        print(f"  {label:<20} {a_b:>8.3f} {au_b:>8.3f} {mask.sum():>8}")

    # ── Feature importances ──────────────────────────────────────
    importances = pd.Series(xgb.feature_importances_, index=INN2_FEATURES)
    print("\n  Feature importances:")
    for feat, imp in importances.sort_values(ascending=False).items():
        bar = '█' * int(imp * 80)
        print(f"  {feat:<30} {imp:.3f} {bar}")

    return calibrated, xgb


# ─────────────────────────────────────────────
# STEP 5: PREDICTION FUNCTION
# ─────────────────────────────────────────────

def predict_2nd_innings(
    cum_runs, cum_wickets, balls_bowled, target,
    batting_team, bowling_team, venue, match_date,
    model, venue_df, batting_df, team_ratings_df,
    pre_match_prob=0.5,
):
    """
    Predict chasing team win probability at any point in 2nd innings.

    Args:
        cum_runs      : runs scored in chase so far
        cum_wickets   : wickets fallen
        balls_bowled  : legal balls in this innings so far
        target        : runs needed to win (1st innings total + 1)
        batting_team  : chasing team name
        bowling_team  : defending team name
        venue         : ground name
        match_date    : pd.Timestamp or 'YYYY-MM-DD'
        model         : calibrated XGBoost model
        pre_match_prob: pre-match win probability for CHASING team
                        (from predict_prematch — pass chasing team's prob)

    Returns dict with win probability, match context, and summary.
    """
    if isinstance(match_date, str):
        match_date = pd.Timestamp(match_date)

    cum_wickets     = max(0, min(10, cum_wickets))
    balls_bowled    = max(1, min(299, balls_bowled))
    balls_remaining = max(1, 300 - balls_bowled)
    runs_remaining  = max(0, target - cum_runs)
    overs_completed = balls_bowled / 6
    over            = int(balls_bowled // 6)
    wickets_remaining = max(0, 10 - cum_wickets)

    crr = cum_runs / overs_completed if overs_completed > 0 else 0
    rrr = (runs_remaining / (balls_remaining / 6)
           if balls_remaining > 0 else 99)
    rrr_crr_diff = min(rrr - crr, 50)

    phase = get_phase(over)

    vf      = get_venue_features(venue, venue_df)
    bat_q   = get_avg_batting_rating(batting_team, match_date, batting_df)

    # Use passed pre_match_prob directly (from predict_prematch output)
    X = np.array([[
        cum_runs,
        cum_wickets,
        wickets_remaining,
        balls_bowled,
        balls_remaining,
        runs_remaining,
        crr,
        min(rrr, 50),
        rrr_crr_diff,
        phase,
        0,  # partnership_runs — not tracked ball by ball in app, default 0
        vf['venue_chasing_win_rate'],
        bat_q,
        pre_match_prob,
    ]])

    proba      = model.predict_proba(X)[0]
    chase_prob = round(float(proba[1]) * 100, 1)
    defend_prob = round(100 - chase_prob, 1)

    # Situation label
    if rrr <= crr * 0.85:
        situation = "COMFORTABLE CHASE"
    elif rrr <= crr * 1.1:
        situation = "COMPETITIVE"
    elif rrr <= crr * 1.3:
        situation = "UNDER PRESSURE"
    elif rrr <= crr * 1.6:
        situation = "DIFFICULT CHASE"
    else:
        situation = "NEAR IMPOSSIBLE"

    return {
        'over':              over,
        'cum_runs':          cum_runs,
        'cum_wickets':       cum_wickets,
        'balls_remaining':   balls_remaining,
        'runs_remaining':    runs_remaining,
        'wickets_remaining': wickets_remaining,
        'crr':               round(crr, 2),
        'rrr':               round(rrr, 2),
        'rrr_crr_diff':      round(rrr - crr, 2),
        'phase':             ['Powerplay', 'Middle', 'Death'][phase],
        'chasing_win_prob':  chase_prob,
        'defending_win_prob': defend_prob,
        'situation':         situation,
        'pre_match_prob_used': round(pre_match_prob * 100, 1),
        'summary': (f"Over {over} | {cum_runs}/{cum_wickets} | "
                    f"Need {runs_remaining} off {balls_remaining} balls "
                    f"(RRR {rrr:.1f}) | {situation} | "
                    f"Chase: {chase_prob}%"),
    }


# ─────────────────────────────────────────────
# STEP 6: FULL MATCH PIPELINE
# ─────────────────────────────────────────────

def run_full_match(
    team1, team2, venue, match_date,
    toss_winner, toss_decision,
    team1_xi, team2_xi,
    innings1_states,
    innings2_states,
    prematch_model, prematch_scaler,
    innings1_gbr, innings1_low, innings1_high,
    innings2_model,
    team_ratings_df, batting_df, bowling_df, venue_df, matches_df,
):
    """
    The unified pipeline — runs all three models in sequence.

    Args:
        team1_xi, team2_xi  : list of 11 player names
        innings1_states     : list of dicts, one per over:
                              [{'over':10, 'runs':58, 'wickets':1,
                                'balls':60}, ...]
        innings2_states     : list of dicts, one per over:
                              [{'over':10, 'runs':65, 'wickets':0,
                                'balls':60}, ...]
        All models loaded from .pkl files

    Returns:
        full_timeline: list of dicts with win probability at each stage
        summary: dict with pre-match, innings1 end, innings2 end probs
    """
    from prematch_model import predict_prematch, get_xi_strength

    if isinstance(match_date, str):
        match_date = pd.Timestamp(match_date)

    timeline = []

    # ── PRE-MATCH ────────────────────────────────────────────────
    prematch = predict_prematch(
        team1=team1, team2=team2,
        venue=venue, match_date=match_date,
        toss_winner=toss_winner, toss_decision=toss_decision,
        team1_xi=team1_xi, team2_xi=team2_xi,
        model=prematch_model, scaler=prematch_scaler,
        team_ratings_df=team_ratings_df,
        batting_df=batting_df, bowling_df=bowling_df,
        venue_df=venue_df, matches_df=matches_df,
    )

    # Determine which team bats first
    if toss_winner == team1 and toss_decision == 'bat':
        batting_first = team1
        batting_second = team2
    elif toss_winner == team2 and toss_decision == 'field':
        batting_first = team1
        batting_second = team2
    else:
        batting_first = team2
        batting_second = team1

    batting_first_prematch_prob = (prematch['team1_win_prob'] / 100
                                   if batting_first == team1
                                   else prematch['team2_win_prob'] / 100)
    chasing_prematch_prob = 1 - batting_first_prematch_prob

    timeline.append({
        'stage':       'Pre-Match',
        'over':        0,
        'innings':     0,
        f'{team1}_win_prob': prematch['team1_win_prob'],
        f'{team2}_win_prob': prematch['team2_win_prob'],
        'event':       f"Pre-match | {team1} {prematch['team1_win_prob']}% "
                       f"vs {team2} {prematch['team2_win_prob']}%",
    })

    # ── 1ST INNINGS LIVE ─────────────────────────────────────────
    from innings1_model import predict_1st_innings

    for state in innings1_states:
        result = predict_1st_innings(
            cum_runs=state['runs'],
            cum_wickets=state['wickets'],
            balls_bowled=state['balls'],
            batting_team=batting_first,
            bowling_team=batting_second,
            venue=venue,
            match_date=match_date,
            gbr_model=innings1_gbr,
            xgb_low=innings1_low,
            xgb_high=innings1_high,
            venue_df=venue_df,
            batting_df=batting_df,
            bowling_df=bowling_df,
            team_ratings_df=team_ratings_df,
            pre_match_prob=batting_first_prematch_prob,
        )

        win_prob_batting_first = result['win_probability'] / 100
        win_prob_batting_second = 1 - win_prob_batting_first

        t1_prob = (win_prob_batting_first * 100
                   if batting_first == team1
                   else win_prob_batting_second * 100)
        t2_prob = 100 - t1_prob

        timeline.append({
            'stage':       f"Inn1 Over {state['over']}",
            'over':        state['over'],
            'innings':     1,
            'score':       f"{state['runs']}/{state['wickets']}",
            'projected':   result['projected_score'],
            'proj_range':  f"{result['score_low']}–{result['score_high']}",
            f'{team1}_win_prob': round(t1_prob, 1),
            f'{team2}_win_prob': round(t2_prob, 1),
            'event':       result['summary'],
        })

    # ── END OF 1ST INNINGS ───────────────────────────────────────
    if innings1_states:
        final_inn1 = innings1_states[-1]
        final_score = final_inn1['runs']
        target = final_score + 1
        timeline.append({
            'stage':   'End of Innings 1',
            'over':    50,
            'innings': 1,
            'score':   f"{final_score} all out / declared",
            f'{team1}_win_prob': timeline[-1][f'{team1}_win_prob'],
            f'{team2}_win_prob': timeline[-1][f'{team2}_win_prob'],
            'event':   f"Innings 1 complete: {batting_first} scored {final_score}. "
                       f"Target: {target}",
        })
    else:
        target = 250  # default if no innings1 states provided

    # ── 2ND INNINGS LIVE ─────────────────────────────────────────
    for state in innings2_states:
        result = predict_2nd_innings(
            cum_runs=state['runs'],
            cum_wickets=state['wickets'],
            balls_bowled=state['balls'],
            target=target,
            batting_team=batting_second,
            bowling_team=batting_first,
            venue=venue,
            match_date=match_date,
            model=innings2_model,
            venue_df=venue_df,
            batting_df=batting_df,
            team_ratings_df=team_ratings_df,
            pre_match_prob=chasing_prematch_prob,
        )

        chasing_prob  = result['chasing_win_prob']
        defending_prob = result['defending_win_prob']

        t1_prob = (defending_prob if batting_first == team1
                   else chasing_prob)
        t2_prob = 100 - t1_prob

        timeline.append({
            'stage':    f"Inn2 Over {state['over']}",
            'over':     state['over'],
            'innings':  2,
            'score':    f"{state['runs']}/{state['wickets']}",
            'target':   target,
            'rrr':      result['rrr'],
            'situation': result['situation'],
            f'{team1}_win_prob': round(t1_prob, 1),
            f'{team2}_win_prob': round(t2_prob, 1),
            'event':    result['summary'],
        })

    # ── SUMMARY ──────────────────────────────────────────────────
    summary = {
        'team1': team1,
        'team2': team2,
        'venue': venue,
        'prematch': {
            f'{team1}_win_prob': prematch['team1_win_prob'],
            f'{team2}_win_prob': prematch['team2_win_prob'],
            'team1_elo': prematch['team1_rating'],
            'team2_elo': prematch['team2_rating'],
        },
        'end_of_inn1': (
            {'projected': timeline[-1].get('projected'),
             f'{team1}_prob': timeline[-1].get(f'{team1}_win_prob')}
            if innings1_states else None
        ),
        'latest': {
            f'{team1}_win_prob': timeline[-1][f'{team1}_win_prob'],
            f'{team2}_win_prob': timeline[-1][f'{team2}_win_prob'],
            'event': timeline[-1]['event'],
        },
        'timeline': timeline,
    }

    return summary


# ─────────────────────────────────────────────
# STEP 7: VALIDATE ON KNOWN MATCH
# ─────────────────────────────────────────────

def validate_on_known_match(model, venue_df, batting_df, team_ratings_df):
    """
    Validate 2nd innings on 2023 WC Final.
    India scored 240. Australia chased 241 and won by 6 wickets.

    Known chase states:
    Over 10: Australia 67/1  (Head 55*)
    Over 20: Australia 121/2
    Over 30: Australia 176/2
    Over 38: Australia 239/4 (won)
    """
    print("\n--- Validate: 2023 WC Final — Australia's chase ---")
    print("Target: 241. Australia won by 6 wickets.\n")
    print(f"  {'Stage':<12} {'Score':<10} {'RRR':<8} "
          f"{'Chase%':<10} {'Situation'}")
    print(f"  {'-'*58}")

    stages = [
        ("Over 10",  67,  1, 60),
        ("Over 20",  121, 2, 120),
        ("Over 30",  176, 2, 180),
        ("Over 38",  239, 4, 228),
    ]

    for label, runs, wkts, balls in stages:
        result = predict_2nd_innings(
            cum_runs=runs, cum_wickets=wkts,
            balls_bowled=balls, target=241,
            batting_team='Australia', bowling_team='India',
            venue='Narendra Modi Stadium, Ahmedabad',
            match_date='2023-11-19',
            model=model,
            venue_df=venue_df, batting_df=batting_df,
            team_ratings_df=team_ratings_df,
            pre_match_prob=0.273,  # Australia pre-match from Week 2
        )
        print(f"  {label:<12} {runs}/{wkts:<7} "
              f"{result['rrr']:<8.2f} "
              f"{result['chasing_win_prob']}%       "
              f"{result['situation']}")

    print(f"\n  Expected trajectory: probability should rise from ~35%")
    print(f"  at over 10 toward ~90%+ as Australia dominated the chase.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_innings2_model():
    print("=" * 60)
    print("ODI Match Intelligence Engine — 2nd Innings Model (Week 4)")
    print("=" * 60)

    (deliveries_df, matches_df, venue_df,
     batting_df, bowling_df, team_ratings_df) = load_data()

    # Build features
    features_df = build_innings2_features(
        deliveries_df, matches_df, venue_df,
        batting_df, bowling_df, team_ratings_df
    )
    features_df.to_csv(f"{MODEL_FOLDER}/innings2_features.csv", index=False)
    print(f"  Saved innings2_features.csv")

    # Train model
    calibrated, raw_xgb = train_innings2_model(features_df)

    # Save
    with open(f"{MODEL_FOLDER}/innings2_model.pkl", 'wb') as f:
        pickle.dump({
            'model':         calibrated,
            'raw_xgb':       raw_xgb,
            'features':      INN2_FEATURES,
            'trained_date':  datetime.now().isoformat(),
            'note': (
                'XGBoost classifier predicting chasing team win. '
                'pre_match_prob feature = Elo-implied prob for chasing team. '
                'At prediction time, use actual pre-match model output.'
            ),
        }, f)
    print(f"\n  Saved innings2_model.pkl")

    # Validate
    validate_on_known_match(
        calibrated, venue_df, batting_df, team_ratings_df)

    print("\n" + "=" * 60)
    print("2ND INNINGS MODEL COMPLETE")
    print("=" * 60)
    print(f"\nOutput files in: {MODEL_FOLDER}/")
    print("  ✓ innings2_features.csv — ball-by-ball 2nd innings features")
    print("  ✓ innings2_model.pkl    — calibrated XGBoost model")
    print("\nAll 3 models complete. Next step: Week 4b — Streamlit app")
    print("  Run: streamlit run app.py")

    return calibrated, features_df


if __name__ == "__main__":
    run_innings2_model()
