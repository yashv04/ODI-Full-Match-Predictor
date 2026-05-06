"""
ODI Match Intelligence Engine
Week 1: Data Parser + ICC-Style Rating Engine

This file does everything in Week 1:
1. Parses all Cricsheet YAML files into clean DataFrames
2. Builds ICC-style team Elo ratings (recency-weighted, variable K-factor)
3. Builds ICC-style player batting & bowling ratings (opposition-weighted, rolling 10-match)
4. Builds venue intelligence stats
5. Saves all 4 output CSVs ready for the model layers

HOW TO RUN:
1. Download all ODI YAML files from cricsheet.org/downloads -> ODI -> YAML pack
2. Extract the zip — you get a folder with thousands of .yaml files
3. Set YAML_FOLDER below to point to that folder
4. Run: python rating_engine.py
5. Check the 4 output CSV files
"""

import os
import yaml
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURATION — change this path
# ─────────────────────────────────────────────
YAML_FOLDER = "odis_male"          # folder containing all .yaml match files
OUTPUT_FOLDER = "./ratings_output"  # where to save the 4 CSVs

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: PARSE ALL YAML FILES
# ─────────────────────────────────────────────

def parse_single_yaml(filepath):
    """
    Parse one Cricsheet YAML file into:
    - match_info: dict with match-level data
    - deliveries: list of dicts, one per ball

    Handles the exact schema from Cricsheet ODI YAML:
    - info.teams, info.dates, info.outcome, info.toss, info.venue
    - innings[0]['1st innings']['deliveries'] etc.
    - delivery keys are float strings like '0.1', '1.2'
    - wicket nested under delivery key 'wicket'
    - extras nested under delivery key 'extras'
    """
    with open(filepath, 'r') as f:
        data = yaml.safe_load(f)

    info = data.get('info', {})

    # ── Match-level info ──────────────────────────────
    match_id = Path(filepath).stem  # filename without extension = match ID

    dates = info.get('dates', [])
    match_date = dates[0] if dates else None

    teams = info.get('teams', [])
    team1 = teams[0] if len(teams) > 0 else None
    team2 = teams[1] if len(teams) > 1 else None

    toss = info.get('toss', {})
    toss_winner = toss.get('winner', None)
    toss_decision = toss.get('decision', None)

    outcome = info.get('outcome', {})
    winner = outcome.get('winner', None)
    # Handle 'no result' or 'tie'
    result_type = 'normal'
    if 'result' in outcome:
        result_type = outcome['result']  # 'tie', 'no result'

    venue = info.get('venue', None)
    city = info.get('city', None)
    match_type = info.get('match_type', 'ODI')
    match_type_number = info.get('match_type_number', None)

    # Detect match importance for K-factor
    event = info.get('event', {})
    event_name = event.get('name', '') if isinstance(event, dict) else str(event)
    is_tournament = any(word in str(event_name).lower() for word in
                        ['world cup', 'champions trophy', 'world championship', 'icc'])

    players = info.get('players', {})

    match_info = {
        'match_id': match_id,
        'date': match_date,
        'team1': team1,
        'team2': team2,
        'venue': venue,
        'city': city,
        'toss_winner': toss_winner,
        'toss_decision': toss_decision,
        'winner': winner,
        'result_type': result_type,
        'is_tournament': is_tournament,
        'match_type_number': match_type_number,
        'team1_players': players.get(team1, []) if team1 else [],
        'team2_players': players.get(team2, []) if team2 else [],
    }

    # ── Ball-level deliveries ─────────────────────────
    deliveries = []
    innings_data = data.get('innings', [])

    for innings_obj in innings_data:
        # innings_obj is a dict like {'1st innings': {...}} or {'2nd innings': {...}}
        for innings_key, innings_content in innings_obj.items():
            inning_num = 1 if '1st' in innings_key else 2
            batting_team = innings_content.get('team', None)
            bowling_team = team2 if batting_team == team1 else team1

            raw_deliveries = innings_content.get('deliveries', [])

            for delivery_obj in raw_deliveries:
                # delivery_obj is a dict like {0.1: {...ball data...}}
                for ball_id, ball_data in delivery_obj.items():
                    # Parse over and ball from float key e.g. 14.7 → over=14, ball=7
                    ball_str = str(ball_id)
                    parts = ball_str.split('.')
                    over_num = int(parts[0])
                    ball_in_over = int(parts[1]) if len(parts) > 1 else 1

                    # Runs
                    runs = ball_data.get('runs', {})
                    batsman_runs = runs.get('batsman', 0)
                    extra_runs = runs.get('extras', 0)
                    total_runs = runs.get('total', 0)
                    is_boundary = batsman_runs in [4, 6]
                    is_six = batsman_runs == 6
                    is_four = batsman_runs == 4
                    is_dot = total_runs == 0

                    # Extras
                    extras = ball_data.get('extras', {})
                    is_wide = 'wides' in extras
                    is_noball = 'noballs' in extras
                    is_legbye = 'legbyes' in extras
                    is_bye = 'byes' in extras

                    # Legal ball (wides and noballs don't count as legal deliveries)
                    is_legal = not is_wide and not is_noball

                    # Wicket
                    wicket = ball_data.get('wicket', None)
                    is_wicket = wicket is not None
                    wicket_kind = wicket.get('kind', None) if wicket else None
                    player_out = wicket.get('player_out', None) if wicket else None
                    # Exclude run-outs from bowling credit (they're fielding dismissals)
                    bowler_wicket = is_wicket and wicket_kind not in ['run out', 'retired hurt', 'obstructing the field']

                    deliveries.append({
                        'match_id': match_id,
                        'date': match_date,
                        'inning': inning_num,
                        'batting_team': batting_team,
                        'bowling_team': bowling_team,
                        'over': over_num,
                        'ball': ball_in_over,
                        'batsman': ball_data.get('batsman', None),
                        'non_striker': ball_data.get('non_striker', None),
                        'bowler': ball_data.get('bowler', None),
                        'batsman_runs': batsman_runs,
                        'extra_runs': extra_runs,
                        'total_runs': total_runs,
                        'is_boundary': is_boundary,
                        'is_six': is_six,
                        'is_four': is_four,
                        'is_dot': is_dot,
                        'is_wide': is_wide,
                        'is_noball': is_noball,
                        'is_legal': is_legal,
                        'is_wicket': is_wicket,
                        'bowler_wicket': bowler_wicket,
                        'wicket_kind': wicket_kind,
                        'player_out': player_out,
                        'venue': venue,
                        'is_tournament': is_tournament,
                    })

    return match_info, deliveries


def parse_all_yaml_files(folder):
    """Parse every .yaml file in a folder. Returns matches_df and deliveries_df."""
    yaml_files = list(Path(folder).glob("*.yaml"))
    print(f"Found {len(yaml_files)} YAML files")

    all_matches = []
    all_deliveries = []
    errors = []

    for i, filepath in enumerate(yaml_files):
        if i % 500 == 0:
            print(f"  Processing file {i}/{len(yaml_files)}...")
        try:
            match_info, deliveries = parse_single_yaml(filepath)
            # Only include ODI matches
            all_matches.append(match_info)
            all_deliveries.extend(deliveries)
        except Exception as e:
            errors.append((str(filepath), str(e)))

    if errors:
        print(f"  {len(errors)} files had errors (usually incomplete/abandoned matches)")

    matches_df = pd.DataFrame(all_matches)
    deliveries_df = pd.DataFrame(all_deliveries)

    # Parse dates
    matches_df['date'] = pd.to_datetime(matches_df['date'])
    deliveries_df['date'] = pd.to_datetime(deliveries_df['date'])

    # Sort by date — critical for chronological Elo calculation
    matches_df = matches_df.sort_values('date').reset_index(drop=True)

    print(f"\nParsed {len(matches_df)} matches, {len(deliveries_df)} deliveries")
    print(f"Date range: {matches_df['date'].min()} to {matches_df['date'].max()}")

    return matches_df, deliveries_df


# ─────────────────────────────────────────────
# STEP 2: TEAM ELO RATINGS (ICC-Style)
# ─────────────────────────────────────────────

def calculate_team_elo_ratings(matches_df, initial_rating=1000):
    """
    Build ICC-style team Elo ratings.

    Key differences from plain Elo:
    1. Variable K-factor: ICC tournaments use K=50, bilateral series K=40,
       single ODIs K=30. High-stakes matches move ratings more.
    2. Recency weighting: Applied at the end — ratings are calculated from
       all matches but weighted by recency (last 12 months full,
       12-24 months 50%, older excluded).
    3. We store the rating BEFORE each match (so we can use it as a feature
       when predicting that match — no data leakage).

    Returns: team_ratings_df with columns:
        match_id, date, team, rating_before, rating_after
    """

    # Filter to matches with a clear winner (no ties/no-results for rating)
    rated_matches = matches_df[
        matches_df['winner'].notna() &
        matches_df['result_type'].isin(['normal', ''])
    ].copy()

    # Initialise all teams at 1000
    team_ratings = {}  # team -> current rating

    records = []

    for _, match in rated_matches.iterrows():
        team1 = match['team1']
        team2 = match['team2']
        winner = match['winner']
        loser = team2 if winner == team1 else team1

        # Initialise unseen teams
        if team1 not in team_ratings:
            team_ratings[team1] = initial_rating
        if team2 not in team_ratings:
            team_ratings[team2] = initial_rating

        r1 = team_ratings[team1]
        r2 = team_ratings[team2]

        # Expected win probabilities (Elo formula)
        e1 = 1 / (1 + 10 ** ((r2 - r1) / 400))
        e2 = 1 - e1

        # Variable K-factor (ICC principle: bigger events move ratings more)
        if match['is_tournament']:
            K = 50   # ICC World Cup, Champions Trophy
        else:
            K = 32   # Bilateral series (standard)

        # Actual results
        a1 = 1.0 if winner == team1 else 0.0
        a2 = 1.0 - a1

        # Record ratings BEFORE the match (use for features — no leakage)
        records.append({
            'match_id': match['match_id'],
            'date': match['date'],
            'team': team1,
            'opponent': team2,
            'won': a1 == 1.0,
            'rating_before': r1,
            'rating_after': r1 + K * (a1 - e1),
        })
        records.append({
            'match_id': match['match_id'],
            'date': match['date'],
            'team': team2,
            'opponent': team1,
            'won': a2 == 1.0,
            'rating_before': r2,
            'rating_after': r2 + K * (a2 - e2),
        })

        # Update ratings
        team_ratings[team1] = r1 + K * (a1 - e1)
        team_ratings[team2] = r2 + K * (a2 - e2)

    team_ratings_df = pd.DataFrame(records)

    # ── Apply ICC-style recency weighting ────────────────────────
    # For each team, at each date, compute a weighted average of
    # recent rating_after values:
    # - last 12 months: weight 1.0
    # - 12-24 months: weight 0.5
    # - older: excluded
    # This becomes the "effective rating" to use as a feature.

    def compute_weighted_rating(team_df):
        team_df = team_df.sort_values('date').copy()
        weighted_ratings = []

        for i, row in team_df.iterrows():
            cutoff_date = row['date']
            full_weight_cutoff = cutoff_date - pd.DateOffset(months=12)
            half_weight_cutoff = cutoff_date - pd.DateOffset(months=24)

            # Matches before current date
            prior = team_df[team_df['date'] < cutoff_date]
            recent = prior[prior['date'] >= full_weight_cutoff]
            older = prior[(prior['date'] >= half_weight_cutoff) &
                          (prior['date'] < full_weight_cutoff)]

            if len(recent) == 0 and len(older) == 0:
                weighted_ratings.append(1000)  # no history yet
                continue

            total_weight = len(recent) * 1.0 + len(older) * 0.5
            if total_weight == 0:
                weighted_ratings.append(1000)
                continue

            weighted_sum = (recent['rating_after'].sum() * 1.0 +
                            older['rating_after'].sum() * 0.5)
            weighted_ratings.append(weighted_sum / total_weight)

        team_df['weighted_rating'] = weighted_ratings
        return team_df

    print("Computing recency-weighted team ratings...")
    team_ratings_df = (team_ratings_df
                       .groupby('team', group_keys=False)
                       .apply(compute_weighted_rating))

    print(f"Team ratings computed for {team_ratings_df['team'].nunique()} teams")

    # Show top 10 current ratings as sanity check
    latest_ratings = (team_ratings_df
                      .sort_values('date')
                      .groupby('team')
                      .last()
                      .sort_values('weighted_rating', ascending=False)
                      [['weighted_rating', 'rating_after']]
                      .head(10))
    print("\nTop 10 teams by current weighted rating (sanity check):")
    print(latest_ratings.to_string())
    print("\n(If India, Australia, England, NZ, SA are all in top 6 → engine working correctly)")

    return team_ratings_df


# ─────────────────────────────────────────────
# STEP 3: PLAYER RATINGS (ICC-Style)
# ─────────────────────────────────────────────

def calculate_player_ratings(deliveries_df, team_ratings_df):
    """
    Build ICC-style batting and bowling ratings per player per match.

    Batting rating per innings:
        base = runs * (strike_rate / 100)
        opposition_factor = 0.8 + (opponent_bowling_rating / max_bowling_rating) * 0.4
        venue_factor = 300 / venue_avg_score  (clipped 0.8–1.2)
        raw_rating = base * opposition_factor * venue_factor

    Bowling rating per spell:
        base = (bowler_wickets * 25) + (dot_balls * 0.5) + (maidens * 3) - (economy * 3)
        opposition_factor based on opponent batting rating
        raw_rating = base * opposition_factor

    Rolling 10-match weighted average:
        weights [1.0, 0.9, 0.8 ... 0.1] most recent first

    Decay: if player hasn't played in 60+ days, rating * 0.95
    """

    # ── Pre-compute venue average scores ────────────────────────
    # For venue_factor in batting rating
    innings_totals = (deliveries_df.groupby(['match_id', 'inning', 'venue', 'batting_team'])
                      ['total_runs'].sum().reset_index())
    venue_avg = (innings_totals.groupby('venue')['total_runs']
                 .mean().to_dict())
    global_avg = innings_totals['total_runs'].mean()

    def get_venue_factor(venue):
        avg = venue_avg.get(venue, global_avg)
        factor = 300 / max(avg, 100)
        return max(0.8, min(1.2, factor))

    # ── Get latest team ratings before each match ────────────────
    # We need opponent team's batting/bowling strength at match time
    # Use team_ratings_df weighted_rating as a proxy
    latest_team_rating = {}
    for _, row in team_ratings_df.sort_values('date').iterrows():
        latest_team_rating[(row['team'], str(row['date'].date()))] = row['weighted_rating']

    def get_team_rating_at_date(team, date, default=1000):
        date_str = str(date.date()) if hasattr(date, 'date') else str(date)
        # Find most recent rating before this date
        relevant = [(k, v) for k, v in latest_team_rating.items()
                    if k[0] == team and k[1] <= date_str]
        if not relevant:
            return default
        return sorted(relevant, key=lambda x: x[0][1])[-1][1]

    def normalise_to_factor(rating, min_r=900, max_r=1200):
        """Normalise a team rating to a 0.8–1.2 factor."""
        factor = 0.8 + (rating - min_r) / (max_r - min_r) * 0.4
        return max(0.8, min(1.2, factor))

    # ── Batting ratings ──────────────────────────────────────────
    print("Computing batting ratings...")

    # Aggregate per batsman per match
    batting_match = (deliveries_df
                     .groupby(['match_id', 'date', 'inning', 'batsman',
                               'batting_team', 'bowling_team', 'venue'])
                     .agg(
                         runs=('batsman_runs', 'sum'),
                         legal_balls=('is_legal', 'sum'),
                         boundaries=('is_boundary', 'sum'),
                         sixes=('is_six', 'sum'),
                     )
                     .reset_index())

    batting_match = batting_match[batting_match['legal_balls'] > 0].copy()
    batting_match['strike_rate'] = (batting_match['runs'] /
                                     batting_match['legal_balls'] * 100)

    # FIX 1: Log scale base — prevents single big innings dominating rolling avg
    # log(1+runs)*15 means: 50 runs=58pts, 100 runs=69pts, 200 runs=80pts
    # Gap between 50 and 200 is 22pts — not 4x like runs*SR formula
    # SR bonus: positive above 75 SR, negative below — rewards attack, penalises blocking
    batting_match['milestone'] = np.log1p(batting_match['runs']) * 15
    batting_match['sr_bonus']  = (batting_match['strike_rate'] - 75) / 8
    batting_match['base_batting'] = batting_match['milestone'] + batting_match['sr_bonus']

    # Opposition and venue factors (unchanged)
    batting_match['opponent_rating'] = batting_match.apply(
        lambda r: get_team_rating_at_date(r['bowling_team'], r['date']), axis=1)
    batting_match['opposition_factor'] = batting_match['opponent_rating'].apply(
        normalise_to_factor)
    batting_match['venue_factor'] = batting_match['venue'].apply(get_venue_factor)
    batting_match['innings_factor'] = batting_match['inning'].apply(
        lambda x: 1.05 if x == 2 else 1.0)

    batting_match['raw_batting_rating'] = (batting_match['base_batting'] *
                                            batting_match['opposition_factor'] *
                                            batting_match['venue_factor'] *
                                            batting_match['innings_factor'])

    # FIX 2: Hard cap at 100 — no single innings dominates the rolling average
    batting_match['raw_batting_rating'] = batting_match['raw_batting_rating'].clip(
        lower=0, upper=100)

    # FIX 3: Monthly decay baked into rolling average
    # Each past innings is decayed by 3% per month before averaging
    # This means Gayle's 2019 innings in 2025 contributes near-zero
    # Formula: decayed = raw * (0.97 ^ months_since_that_innings)
    DECAY_RATE    = 0.97   # per month
    WINDOW        = 20     # look back up to 20 innings (wider window since decay handles age)

    def rolling_decayed_avg(group_df):
        """
        For each innings, compute weighted average of prior innings where:
        - weight = recency_weight × time_decay
        - recency_weight: most recent = 1.0, oldest in window = 0.1
        - time_decay: 0.97^months_since_that_innings
        """
        group_df = group_df.sort_values('date').copy()
        ratings   = group_df['raw_batting_rating'].values
        dates     = group_df['date'].values
        result    = []

        for i in range(len(ratings)):
            if i == 0:
                result.append(ratings[0])
                continue

            # Window of prior innings
            start      = max(0, i - WINDOW)
            window_r   = ratings[start:i]
            window_d   = dates[start:i]
            n          = len(window_r)

            # Recency weights: most recent = 1.0, oldest = 0.1
            recency_w  = np.linspace(0.1, 1.0, n)

            # Time decay weights
            current_date = pd.Timestamp(dates[i])
            months_ago   = np.array([
                max(0, (current_date - pd.Timestamp(d)).days / 30.44)
                for d in window_d
            ])
            decay_w = DECAY_RATE ** months_ago

            # Combined weight
            combined_w = recency_w * decay_w
            if combined_w.sum() == 0:
                result.append(0)
            else:
                result.append(np.average(window_r, weights=combined_w))

        group_df['batting_rating'] = result
        return group_df

    print("  Applying decayed rolling average to batting (this takes ~2 min)...")
    batting_match = (batting_match
                     .sort_values(['batsman', 'date'])
                     .groupby('batsman', group_keys=False)
                     .apply(rolling_decayed_avg))

    batting_ratings_df = batting_match[[
        'match_id', 'date', 'batsman', 'batting_team', 'bowling_team',
        'runs', 'strike_rate', 'raw_batting_rating', 'batting_rating'
    ]].copy()
    batting_ratings_df = batting_ratings_df.rename(columns={'batsman': 'player'})
    batting_ratings_df['player_type'] = 'batting'

    print(f"  Batting ratings: {len(batting_ratings_df)} innings across "
          f"{batting_ratings_df['player'].nunique()} players")

    # ── Bowling ratings ──────────────────────────────────────────
    print("Computing bowling ratings...")

    bowling_match = (deliveries_df
                     .groupby(['match_id', 'date', 'inning', 'bowler',
                               'bowling_team', 'batting_team', 'venue'])
                     .agg(
                         legal_balls=('is_legal', 'sum'),
                         total_runs_conceded=('total_runs', 'sum'),
                         dot_balls=('is_dot', 'sum'),
                         wickets=('bowler_wicket', 'sum'),
                     )
                     .reset_index())

    bowling_match = bowling_match[bowling_match['legal_balls'] > 0].copy()
    bowling_match['overs_bowled'] = bowling_match['legal_balls'] / 6
    bowling_match['economy']      = (bowling_match['total_runs_conceded'] /
                                      bowling_match['overs_bowled'])

    # FIX 1: New bowling formula rewards economy discipline
    # wicket_pts:   wickets × 18 × opposition_factor (weighted by who you dismissed)
    # economy_pts:  positive when economy < 8.0, scaled by overs bowled
    #               a bowler who bowls 10 overs at economy 4.0 gets 60pts from this alone
    # dot_pts:      dot balls × 0.3 (pressure reward)
    # Hard cap at 80 — no single spell dominates rolling average
    bowling_match['opponent_rating'] = bowling_match.apply(
        lambda r: get_team_rating_at_date(r['batting_team'], r['date']), axis=1)
    bowling_match['opposition_factor'] = bowling_match['opponent_rating'].apply(
        normalise_to_factor)

    bowling_match['wicket_pts']  = (bowling_match['wickets'] * 18 *
                                     bowling_match['opposition_factor'])
    bowling_match['economy_pts'] = (np.maximum(0, 8.0 - bowling_match['economy']) *
                                     bowling_match['overs_bowled'] * 1.5)
    bowling_match['dot_pts']     = bowling_match['dot_balls'] * 0.3

    bowling_match['raw_bowling_rating'] = (bowling_match['wicket_pts'] +
                                            bowling_match['economy_pts'] +
                                            bowling_match['dot_pts'])

    # FIX 2: Hard cap at 80
    bowling_match['raw_bowling_rating'] = bowling_match['raw_bowling_rating'].clip(
        lower=0, upper=80)

    # FIX 3: Same monthly decay rolling average as batting
    def rolling_decayed_avg_bowling(group_df):
        group_df = group_df.sort_values('date').copy()
        ratings  = group_df['raw_bowling_rating'].values
        dates    = group_df['date'].values
        result   = []

        for i in range(len(ratings)):
            if i == 0:
                result.append(ratings[0])
                continue
            start    = max(0, i - WINDOW)
            window_r = ratings[start:i]
            window_d = dates[start:i]
            n        = len(window_r)

            recency_w    = np.linspace(0.1, 1.0, n)
            current_date = pd.Timestamp(dates[i])
            months_ago   = np.array([
                max(0, (current_date - pd.Timestamp(d)).days / 30.44)
                for d in window_d
            ])
            decay_w    = DECAY_RATE ** months_ago
            combined_w = recency_w * decay_w

            if combined_w.sum() == 0:
                result.append(0)
            else:
                result.append(np.average(window_r, weights=combined_w))

        group_df['bowling_rating'] = result
        return group_df

    print("  Applying decayed rolling average to bowling (this takes ~1 min)...")
    bowling_match = (bowling_match
                     .sort_values(['bowler', 'date'])
                     .groupby('bowler', group_keys=False)
                     .apply(rolling_decayed_avg_bowling))

    bowling_ratings_df = bowling_match[[
        'match_id', 'date', 'bowler', 'bowling_team', 'batting_team',
        'wickets', 'economy', 'raw_bowling_rating', 'bowling_rating'
    ]].copy()

    bowling_ratings_df = bowling_ratings_df.rename(columns={'bowler': 'player'})
    bowling_ratings_df['player_type'] = 'bowling'

    print(f"  Bowling ratings: {len(bowling_ratings_df)} spells across {bowling_ratings_df['player'].nunique()} players")

    return batting_ratings_df, bowling_ratings_df


# ─────────────────────────────────────────────
# STEP 4: VENUE INTELLIGENCE
# ─────────────────────────────────────────────

def calculate_venue_stats(deliveries_df, matches_df):
    """
    Build venue intelligence for every ground.

    For each venue, compute:
    - avg_1st_innings_score
    - chasing_win_rate (% of matches won by team batting 2nd)
    - avg_powerplay_score (overs 1-10)
    - avg_middle_overs_score (overs 11-40)
    - avg_death_overs_score (overs 41-50)
    - avg_wickets_per_innings
    - spin_wicket_ratio
    - pace_wicket_ratio
    - toss_bat_win_rate (win rate when toss winner batted first)
    - high_score_frequency (% of 1st innings >= 300)
    """
    print("Computing venue statistics...")

    # ── Phase labels — add BEFORE creating first_innings slice ───
    def phase_label(over):
        if over <= 9:    return 'powerplay'
        elif over <= 39: return 'middle'
        else:            return 'death'

    deliveries_df['phase'] = deliveries_df['over'].apply(phase_label)
    deliveries_df['phase_num'] = deliveries_df['over'].apply(
        lambda o: 0 if o <= 9 else (1 if o <= 39 else 2))

    # ── 1st innings totals — created AFTER phase column exists ───
    first_innings = deliveries_df[deliveries_df['inning'] == 1].copy()

    innings_totals = (first_innings
                      .groupby(['match_id', 'venue'])
                      .agg(total=('total_runs', 'sum'),
                           wickets=('is_wicket', 'sum'))
                      .reset_index())

    phase_scores = (first_innings
                    .groupby(['match_id', 'venue', 'phase'])
                    ['total_runs'].sum()
                    .reset_index()
                    .groupby(['venue', 'phase'])
                    ['total_runs'].mean()
                    .unstack(fill_value=0)
                    .reset_index())

    phase_scores.columns.name = None

    # ── Wicket type ratios ───────────────────────────────────────
    # Rough proxy: spin bowlers identified by bowling > 4 overs in middle phase
    # Better: use player name heuristics or a separate spinner list
    # Here we use a simplified approach — any bowler with avg economy < 5.5 = spin
    bowler_economy = (deliveries_df
                      .groupby('bowler')
                      .agg(balls=('is_legal', 'sum'),
                           runs=('total_runs', 'sum'))
                      .assign(economy=lambda x: x['runs'] / (x['balls'] / 6))
                      .reset_index())
    # Heuristic: spinners tend to have economy < 5.5 and bowl lots of balls in middle overs
    probable_spinners = set(bowler_economy[bowler_economy['economy'] < 5.5]['bowler'])

    wickets_df = deliveries_df[deliveries_df['bowler_wicket']].copy()
    wickets_df['is_spin'] = wickets_df['bowler'].isin(probable_spinners)

    venue_wicket_types = (wickets_df
                          .groupby('venue')
                          .agg(total_wickets=('bowler_wicket', 'sum'),
                               spin_wickets=('is_spin', 'sum'))
                          .reset_index())
    venue_wicket_types['spin_wicket_ratio'] = (venue_wicket_types['spin_wickets'] /
                                                venue_wicket_types['total_wickets'].replace(0, 1))
    venue_wicket_types['pace_wicket_ratio'] = 1 - venue_wicket_types['spin_wicket_ratio']

    # ── Chasing win rate ─────────────────────────────────────────
    matched = matches_df[matches_df['winner'].notna()].copy()
    matched = matched.merge(
        deliveries_df[['match_id', 'venue']].drop_duplicates(),
        on='match_id', how='left'
    )

    # Team batting second
    def get_chasing_team(row):
        if row['toss_winner'] == row['team1']:
            return row['team2'] if row['toss_decision'] == 'bat' else row['team1']
        else:
            return row['team1'] if row['toss_decision'] == 'bat' else row['team2']

    matched['chasing_team'] = matched.apply(get_chasing_team, axis=1)
    matched['chasing_won'] = matched['chasing_team'] == matched['winner']

    chasing_stats = (matched
                     .groupby('venue_y')  # venue from deliveries
                     .agg(matches=('match_id', 'count'),
                          chasing_wins=('chasing_won', 'sum'))
                     .reset_index()
                     .rename(columns={'venue_y': 'venue'}))
    chasing_stats['chasing_win_rate'] = chasing_stats['chasing_wins'] / chasing_stats['matches']

    # ── Toss bat win rate ────────────────────────────────────────
    matched['toss_winner_batted'] = matched.apply(
        lambda r: (r['toss_winner'] == r['team1'] and r['toss_decision'] == 'bat') or
                  (r['toss_winner'] == r['team2'] and r['toss_decision'] == 'bat'), axis=1)
    matched['toss_winner_won'] = matched['toss_winner'] == matched['winner']
    matched['toss_bat_won'] = matched['toss_winner_batted'] & matched['toss_winner_won']

    toss_bat_matches = matched[matched['toss_winner_batted']]
    toss_bat_stats = (toss_bat_matches
                      .groupby('venue_y')
                      .agg(toss_bat_matches=('match_id', 'count'),
                           toss_bat_wins=('toss_bat_won', 'sum'))
                      .reset_index()
                      .rename(columns={'venue_y': 'venue'}))
    toss_bat_stats['toss_bat_win_rate'] = (toss_bat_stats['toss_bat_wins'] /
                                            toss_bat_stats['toss_bat_matches'].replace(0, 1))

    # ── High score frequency ─────────────────────────────────────
    innings_totals['is_300_plus'] = innings_totals['total'] >= 300
    high_score = (innings_totals
                  .groupby('venue')
                  .agg(total_innings=('match_id', 'count'),
                       high_scores=('is_300_plus', 'sum'))
                  .reset_index())
    high_score['high_score_frequency'] = high_score['high_scores'] / high_score['total_innings']

    # ── Merge everything ─────────────────────────────────────────
    venue_base = (innings_totals
                  .groupby('venue')
                  .agg(avg_1st_innings_score=('total', 'mean'),
                       avg_wickets_per_innings=('wickets', 'mean'),
                       total_matches=('match_id', 'count'))
                  .reset_index())

    venue_stats = venue_base.copy()

    # Add phase scores (powerplay / middle / death)
    for phase in ['powerplay', 'middle', 'death']:
        if phase in phase_scores.columns:
            venue_stats = venue_stats.merge(
                phase_scores[['venue', phase]].rename(columns={phase: f'avg_{phase}_score'}),
                on='venue', how='left'
            )

    venue_stats = (venue_stats
                   .merge(venue_wicket_types[['venue', 'spin_wicket_ratio', 'pace_wicket_ratio']],
                          on='venue', how='left')
                   .merge(chasing_stats[['venue', 'chasing_win_rate']],
                          on='venue', how='left')
                   .merge(toss_bat_stats[['venue', 'toss_bat_win_rate']],
                          on='venue', how='left')
                   .merge(high_score[['venue', 'high_score_frequency']],
                          on='venue', how='left'))

    # Fill any NaN with sensible defaults
    venue_stats['chasing_win_rate'] = venue_stats['chasing_win_rate'].fillna(0.5)
    venue_stats['toss_bat_win_rate'] = venue_stats['toss_bat_win_rate'].fillna(0.5)
    venue_stats['spin_wicket_ratio'] = venue_stats['spin_wicket_ratio'].fillna(0.4)
    venue_stats['pace_wicket_ratio'] = venue_stats['pace_wicket_ratio'].fillna(0.6)
    venue_stats['high_score_frequency'] = venue_stats['high_score_frequency'].fillna(0.1)

    # Filter to venues with enough data
    venue_stats = venue_stats[venue_stats['total_matches'] >= 3].copy()

    print(f"  Venue stats computed for {len(venue_stats)} venues")

    # Sanity check
    print("\nVenue sanity check (top 5 batting venues by avg 1st innings score):")
    print(venue_stats.nlargest(5, 'avg_1st_innings_score')[
        ['venue', 'avg_1st_innings_score', 'chasing_win_rate', 'spin_wicket_ratio']
    ].to_string())

    return venue_stats


# ─────────────────────────────────────────────
# LOOKUP FUNCTIONS — used by model layers
# ─────────────────────────────────────────────

def get_player_batting_rating_at_date(player, date, batting_ratings_df,
                                       default=20, decay_days=60):
    """
    Get a player's batting rating as of a given date.
    Applies 5% decay if player hasn't played in 60+ days.
    Returns default if player not found.
    """
    player_data = batting_ratings_df[
        (batting_ratings_df['player'] == player) &
        (batting_ratings_df['date'] < date)
    ]
    if len(player_data) == 0:
        return default

    player_data = player_data.sort_values('date')
    latest = player_data.iloc[-1]

    # Apply decay
    days_since = (date - latest['date']).days
    rating = latest['batting_rating']
    if days_since > decay_days:
        rating *= 0.95

    return max(0, rating)


def get_player_bowling_rating_at_date(player, date, bowling_ratings_df,
                                       default=10, decay_days=60):
    """
    Get a player's bowling rating as of a given date.
    Applies 5% decay if player hasn't played in 60+ days.
    Returns default if player not found.
    """
    player_data = bowling_ratings_df[
        (bowling_ratings_df['player'] == player) &
        (bowling_ratings_df['date'] < date)
    ]
    if len(player_data) == 0:
        return default

    player_data = player_data.sort_values('date')
    latest = player_data.iloc[-1]

    days_since = (date - latest['date']).days
    rating = latest['bowling_rating']
    if days_since > decay_days:
        rating *= 0.95

    return max(0, rating)


def get_team_rating_at_date(team, date, team_ratings_df, default=1000):
    """Get team's most recent weighted_rating before a given date."""
    team_data = team_ratings_df[
        (team_ratings_df['team'] == team) &
        (team_ratings_df['date'] < date)
    ]
    if len(team_data) == 0:
        return default
    return team_data.sort_values('date').iloc[-1]['weighted_rating']


def get_xi_strength(xi_players, date, batting_ratings_df, bowling_ratings_df):
    """
    Given a list of 11 player names and a date, compute team batting and bowling strength.
    Returns dict with avg_batting, avg_bowling, top6_batting, top4_bowling.
    """
    bat_ratings = [
        get_player_batting_rating_at_date(p, date, batting_ratings_df)
        for p in xi_players
    ]
    bowl_ratings = [
        get_player_bowling_rating_at_date(p, date, bowling_ratings_df)
        for p in xi_players
    ]

    return {
        'avg_batting': np.mean(bat_ratings),
        'avg_bowling': np.mean(bowl_ratings),
        'top6_batting': np.mean(sorted(bat_ratings, reverse=True)[:6]),
        'top4_bowling': np.mean(sorted(bowl_ratings, reverse=True)[:4]),
        'player_batting': dict(zip(xi_players, bat_ratings)),
        'player_bowling': dict(zip(xi_players, bowl_ratings)),
    }


# ─────────────────────────────────────────────
# MAIN: RUN EVERYTHING
# ─────────────────────────────────────────────

def run_rating_engine(yaml_folder=YAML_FOLDER, output_folder=OUTPUT_FOLDER):
    print("=" * 60)
    print("ODI Match Intelligence Engine — Rating Engine")
    print("=" * 60)

    # Step 1: Parse all YAML files
    print("\n[1/4] Parsing YAML files...")
    matches_df, deliveries_df = parse_all_yaml_files(yaml_folder)
    matches_df.to_csv(f"{output_folder}/matches.csv", index=False)
    deliveries_df.to_csv(f"{output_folder}/deliveries.csv", index=False)
    print(f"  Saved matches.csv and deliveries.csv")

    # Step 2: Team Elo ratings
    print("\n[2/4] Building team Elo ratings...")
    team_ratings_df = calculate_team_elo_ratings(matches_df)
    team_ratings_df.to_csv(f"{output_folder}/team_ratings.csv", index=False)
    print(f"  Saved team_ratings.csv ({len(team_ratings_df)} rows)")

    # Step 3: Player ratings
    print("\n[3/4] Building player ratings...")
    batting_ratings_df, bowling_ratings_df = calculate_player_ratings(
        deliveries_df, team_ratings_df)
    batting_ratings_df.to_csv(f"{output_folder}/batting_ratings.csv", index=False)
    bowling_ratings_df.to_csv(f"{output_folder}/bowling_ratings.csv", index=False)
    print(f"  Saved batting_ratings.csv and bowling_ratings.csv")

    # Step 4: Venue stats
    print("\n[4/4] Building venue intelligence...")
    venue_stats_df = calculate_venue_stats(deliveries_df, matches_df)
    venue_stats_df.to_csv(f"{output_folder}/venue_stats.csv", index=False)
    print(f"  Saved venue_stats.csv ({len(venue_stats_df)} venues)")

    print("\n" + "=" * 60)
    print("RATING ENGINE COMPLETE")
    print("=" * 60)
    print(f"\nOutput files in: {output_folder}/")
    print("  ✓ matches.csv          — match-level info")
    print("  ✓ deliveries.csv       — ball-by-ball data")
    print("  ✓ team_ratings.csv     — ICC-style Elo ratings per team per match")
    print("  ✓ batting_ratings.csv  — player batting ratings (rolling 10-match)")
    print("  ✓ bowling_ratings.csv  — player bowling ratings (rolling 10-match)")
    print("  ✓ venue_stats.csv      — 10-feature venue intelligence")
    print("\nNext step: Week 2 — Pre-Match Model using these 6 files as inputs")

    return matches_df, deliveries_df, team_ratings_df, batting_ratings_df, bowling_ratings_df, venue_stats_df


# ─────────────────────────────────────────────
# QUICK TEST — run on a single file
# ─────────────────────────────────────────────

def test_single_file(yaml_path):
    """
    Test the parser on one file.
    Run this first before processing thousands of files.
    """
    print(f"Testing parser on: {yaml_path}")
    match_info, deliveries = parse_single_yaml(yaml_path)

    print(f"\nMatch: {match_info['team1']} vs {match_info['team2']}")
    print(f"Date:  {match_info['date']}")
    print(f"Venue: {match_info['venue']}")
    print(f"Winner: {match_info['winner']}")
    print(f"Toss: {match_info['toss_winner']} won, chose to {match_info['toss_decision']}")
    print(f"Total deliveries parsed: {len(deliveries)}")
    print(f"\nFirst 3 deliveries:")
    for d in deliveries[:3]:
        print(f"  Over {d['over']}.{d['ball']}: {d['batsman']} vs {d['bowler']} → {d['total_runs']} runs")
    print(f"\nWickets in match: {sum(1 for d in deliveries if d['is_wicket'])}")
    print(f"Team 1 players: {match_info['team1_players']}")

    return match_info, deliveries


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        # Test mode: python rating_engine.py test path/to/single.yaml
        test_path = sys.argv[2] if len(sys.argv) > 2 else "64814.yaml"
        test_single_file(test_path)
    else:
        # Full run: python rating_engine.py
        run_rating_engine()