import json
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

from ml_features import build_match_features


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

SCHEDULE_PATH = os.path.join(DATA_DIR, "match_schedule.json")
RESULTS_PATH = os.path.join(DATA_DIR, "results.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "model_xgb.pkl")      # XGBoost = best model
ELO_CSV_PATH = os.path.join(MODELS_DIR, "elo_latest.csv")   # optional


# ============================================================
# 1) Charger le modèle ML
# ============================================================
def load_ml_model():
    print("📥 Loading ML model...")
    model = joblib.load(MODEL_PATH)
    print("✔️ Model loaded: XGBoost")
    return model


# ============================================================
# 2) Charger le calendrier
# ============================================================
def load_schedule():
    with open(SCHEDULE_PATH, "r", encoding="utf-8") as f:
        schedule = json.load(f)
    return schedule


# ============================================================
# 3) Prédiction d’un match (ML)
# ============================================================
def predict_match_ml(team1, team2, results_df, model):
    """
    Retourne :
    - proba victoire équipe 1
    - proba match nul
    - proba victoire équipe 2
    """

    X = build_match_features(results_df, team1, team2)
    proba = model.predict_proba(X)[0]

    return {
        "home_win": float(proba[0]),
        "draw": float(proba[1]),
        "away_win": float(proba[2])
    }


# ============================================================
# 4) Calculer le classement d’un groupe
# ============================================================
def compute_group_table(matches_pred):
    """
    matches_pred : liste de dicts contenant :
    - home_team, away_team
    - proba win/draw/loss
    """

    teams = list(
        set([m["home_team"] for m in matches_pred] +
            [m["away_team"] for m in matches_pred])
    )

    table = {t: {"pts": 0, "gf": 0, "ga": 0} for t in teams}

    for m in matches_pred:
        h = m["home_team"]
        a = m["away_team"]

        # Points
        if m["home_win"] > m["away_win"]:
            table[h]["pts"] += 3
        elif m["away_win"] > m["home_win"]:
            table[a]["pts"] += 3
        else:
            table[h]["pts"] += 1
            table[a]["pts"] += 1

        # Buts simulés par espérance :
        # expected goals ≈ proba*(2.2) for winner, 1.3 for loser (approximation)
        table[h]["gf"] += m["home_win"] * 2.2 + m["draw"] * 1.0
        table[a]["gf"] += m["away_win"] * 2.2 + m["draw"] * 1.0

        table[h]["ga"] += m["away_win"] * 2.2 + m["draw"] * 1.0
        table[a]["ga"] += m["home_win"] * 2.2 + m["draw"] * 1.0

    df = []
    for t, stats in table.items():
        df.append({
            "team": t,
            "pts": stats["pts"],
            "gf": stats["gf"],
            "ga": stats["ga"],
            "gd": stats["gf"] - stats["ga"]
        })

    df = pd.DataFrame(df)
    df = df.sort_values(["pts", "gd", "gf"], ascending=False).reset_index(drop=True)
    return df


# ============================================================
# 5) Générer les classements de tous les groupes
# ============================================================
def predict_group_stage(schedule, results_df, model):
    group_predictions = {}
    tables = {}

    for m in schedule["group_stage"]:
        group = m["group"]

        if group not in group_predictions:
            group_predictions[group] = []

        pred = predict_match_ml(
            m["home_team"],
            m["away_team"],
            results_df,
            model
        )

        match_info = {
            **m,
            **pred
        }
        group_predictions[group].append(match_info)

    # Classements
    for g, matches in group_predictions.items():
        tables[g] = compute_group_table(matches)

    return group_predictions, tables


# ============================================================
# 6) Calcul des meilleurs troisièmes
# ============================================================
def best_third_teams(tables):
    thirds = []
    for g, table in tables.items():
        third = table.iloc[2]
        thirds.append({"team": third["team"], "pts": third["pts"], "group": g})

    df = pd.DataFrame(thirds)
    df = df.sort_values(["pts"], ascending=False).reset_index(drop=True)
    return df.iloc[:4]     # top 4 third places


# ============================================================
# 7) Construire les affiches des huitièmes selon CAF
# ============================================================
def build_round_of_16(tables, third_best, schedule):
    round_of_16 = []

    for m in schedule["round_of_16"]:
        parts = m["match"].split(" vs ")

        left = parts[0].strip()   # e.g. "1st D"
        right = parts[1].strip()  # e.g. "3rd B/E/F"

        def resolve(selector):
            if selector.startswith("1st"):
                group = selector[-1]
                return tables[group].iloc[0]["team"]
            if selector.startswith("2nd"):
                group = selector[-1]
                return tables[group].iloc[1]["team"]
            if selector.startswith("3rd"):
                options = selector[4:].split("/")
                options = [o for o in options if o]  # clean
                for o in options:
                    row = third_best[third_best["group"] == o]
                    if len(row) > 0:
                        return row.iloc[0]["team"]
            return None

        home = resolve(left)
        away = resolve(right)

        round_of_16.append({
            "date": m["date"],
            "stadium": m["stadium"],
            "home_team": home,
            "away_team": away
        })

    return round_of_16


# ============================================================
# 8) Prédire les matchs KO
# ============================================================
def predict_knockout(matches, results_df, model):
    predictions = []
    for m in matches:
        pred = predict_match_ml(
            m["home_team"],
            m["away_team"],
            results_df,
            model
        )
        predictions.append({**m, **pred})
    return predictions


# ============================================================
# 9) Pipeline complète match par match
# ============================================================
def run_match_predictions():
    print("🔮 Predicting AFCON 2025 match-by-match with ML...\n")

    model = load_ml_model()
    schedule = load_schedule()
    results_df = pd.read_csv(RESULTS_PATH)
    results_df["date"] = pd.to_datetime(results_df["date"])

    # PHASE DE GROUPES
    print("📌 Predicting group stage...")
    group_preds, tables = predict_group_stage(schedule, results_df, model)

    # Meilleurs troisièmes
    print("📌 Computing best third-placed teams...")
    third_best = best_third_teams(tables)

    # HUITIÈMES
    print("📌 Building Round of 16 fixtures...")
    r16 = build_round_of_16(tables, third_best, schedule)

    print("📌 Predicting Round of 16 matches...")
    r16_pred = predict_knockout(r16, results_df, model)

    # TODO: Repeat for QF → SF → Final
    # (Je peux générer ça si tu veux la partie complète)

    print("\n🎉 MATCH-BY-MATCH ML PREDICTION COMPLETE!")

    return {
        "groups": group_preds,
        "tables": tables,
        "best_third": third_best,
        "round_of_16": r16_pred
    }


if __name__ == "__main__":
    results = run_match_predictions()
    print("\n✅ DONE.")
