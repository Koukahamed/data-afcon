import json
import numpy as np
import pandas as pd

from src.elo_weighted import compute_weighted_elo, expected_score


# ============================================================
# 1. Charger les données complètes
# ============================================================

def load_full_data(path="../data/results.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ============================================================
# 2. Charger la liste des qualifiés
# ============================================================

def load_qualified_teams(path="../src/qualified_teams_next_can.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["qualified_teams"]


# ============================================================
# 3. Elo pondéré filtré sur les qualifiés
# ============================================================

def compute_elo_for_qualified(df, qualified_teams):
    elo_history, final_elo = compute_weighted_elo(df)

    filtered_elo = {
        team: final_elo.get(team, 1500)
        for team in qualified_teams
    }

    return filtered_elo, elo_history


# ============================================================
# 4. Softmax pour probabilités initiales
# ============================================================

def convert_elo_to_probabilities(elo_dict):
    teams = list(elo_dict.keys())
    ratings = np.array([elo_dict[t] for t in teams], dtype=float)

    exp_ratings = np.exp(ratings / 200)
    probabilities = exp_ratings / exp_ratings.sum()

    df = pd.DataFrame({
        "team": teams,
        "elo": ratings,
        "probability_initial_estimate": probabilities
    })

    return df.sort_values("probability_initial_estimate", ascending=False)


# ============================================================
# 5. Probabilité de victoire Elo simple — match A vs B
# ============================================================

def match_probability(team_A, team_B, elo_dict):
    return expected_score(elo_dict[team_A], elo_dict[team_B])


# ============================================================
# 6. Fonction principale : calcul complet (compatible Poisson)
# ============================================================

def predict_next_can(
    qualified_path="../src/qualified_teams_next_can.json",
    results_path="../data/results.csv",
    elo_override=None
):
    """
    Version compatible V1 + Poisson (V3)
    -----------------------------------
    - elo_override : si dict fourni → on utilise ce Elo
      utile pour intégrer Elo V2 ou Elo modifié.
    """

    # Charger les données
    df = load_full_data(results_path)

    # Charger les qualifiés
    qualified = load_qualified_teams(qualified_path)

    # Elo pondéré
    if elo_override is None:
        final_elo, history = compute_elo_for_qualified(df, qualified)
    else:
        # On prend l’override (Elo V1 ou V2), mais on filtre aux qualifiés
        history = None
        final_elo = {team: elo_override.get(team, 1500) for team in qualified}

    # Softmax
    preds = convert_elo_to_probabilities(final_elo)

    return preds, final_elo, history
