# ODI Full Match Predictor

A live ODI cricket match win-probability engine. Three models work together to predict outcomes from before the toss right through to the final ball.

## Models

| Stage | Model | Test Accuracy |
|---|---|---|
| Pre-match | Calibrated Logistic Regression (13 features) | 57.7% |
| 1st innings score projection | Gradient Boosting (point + 10/90 quantile bands) | MAE 32.4 runs overall, 13.1 in death overs |
| 2nd innings chase | Calibrated XGBoost | 79.5% (91% in death overs) |

## How it works

1. **`rating_engine.py`** parses Cricsheet ODI YAML files, builds ICC-style team Elo ratings (variable K-factor, recency weighting), per-player batting/bowling ratings (rolling 10-match weighted), and venue intelligence stats.
2. **`prematch_model.py`** trains a calibrated classifier on 13 pre-match features (Elo diff, batting/bowling rating diff, H2H, toss, venue, home advantage, form).
3. **`innings1_model.py`** trains a regressor that projects the final 1st-innings score from any over-end snapshot.
4. **`innings2_model.py`** trains a classifier that predicts chase success from live state (RRR, wickets remaining, target).
5. **`app.py`** is the Streamlit interface that drives all three end-to-end.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain from scratch

The repo ships with pre-trained `.pkl` models and small ratings CSVs. To rebuild from raw data:

1. Download the ODI YAML pack from https://cricsheet.org/downloads
2. Extract into a folder and update `YAML_FOLDER` in `rating_engine.py`
3. Run in order:
   ```bash
   python rating_engine.py     # produces ratings_output/
   python prematch_model.py    # produces prematch_model.pkl
   python innings1_model.py    # produces innings1_model.pkl
   python innings2_model.py    # produces innings2_model.pkl
   ```

Note: `ratings_output/deliveries.csv` (~230 MB) is needed by the training scripts but not by the app, so it is gitignored.

## Data source

Match data from [Cricsheet](https://cricsheet.org) — 2,520 ODI matches spanning 2002 onward.
