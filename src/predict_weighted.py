import json

import numpy as np
import pandas as pd

from src.elo_weighted import compute_weighted_elo, expected_score


# ============================================================
# 1. Charger les données AFCON ET toutes compétitions
# ============================================================
def load_full_data(path="../data/results.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ============================================================
# 2. Charger la liste des équipes qualifiées (JSON)
# ============================================================
def load_qualified_teams(path="../src/qualified_teams_next_can.json"):
    with open(path, "r") as f:
        data = json.load(f)
    return data["qualified_teams"]


# ============================================================
# 3. Construire un classement Elo pondéré filtré sur les qualifiés
# ============================================================
def compute_elo_for_qualified(df, qualified_teams):
    elo_history, final_elo = compute_weighted_elo(df)

    # On filtre les Elo uniquement pour les qualifiés
    filtered_elo = {
        team: final_elo[team] for team in final_elo if team in qualified_teams
    }

    return filtered_elo, elo_history


# ============================================================
# 4. Probabilité de victoire d’une équipe sur l’ensemble du tournoi
# ============================================================
def convert_elo_to_probabilities(elo_dict):
    """
    Transforme les Elo en probabilité brute via softmax.
    """
    teams = list(elo_dict.keys())
    ratings = np.array([elo_dict[t] for t in teams], dtype=float)

    # Softmax pour convertir en probabilités
    exp_ratings = np.exp(
        ratings / 200
    )  # 200 = scaling pour limiter les écarts trop grands
    probabilities = exp_ratings / exp_ratings.sum()

    df = pd.DataFrame(
        {"team": teams, "elo": ratings, "probability_initial_estimate": probabilities}
    )

    return df.sort_values("probability_initial_estimate", ascending=False)


# ============================================================
# 5. Probabilité qu’une équipe A batte l’équipe B (match simple)
# ============================================================
def match_probability(team_A, team_B, elo_dict):
    return expected_score(elo_dict[team_A], elo_dict[team_B])


# ============================================================
# 6. Fonction principale : calcul complet des probabilités initiales
# ============================================================
def predict_next_can(
    qualified_path="../src/qualified_teams_next_can.json",
    results_path="../data/results.csv",
):

    # Charger les données
    df = load_full_data(results_path)

    # Charger les qualifiés
    qualified = load_qualified_teams(qualified_path)

    # Elo pondéré
    final_elo, history = compute_elo_for_qualified(df, qualified)

    # Probabilités initiales (avant simulation Monte Carlo)
    preds = convert_elo_to_probabilities(final_elo)

    return preds, final_elo, history
