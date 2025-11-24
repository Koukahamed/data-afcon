import numpy as np
import pandas as pd

from src.elo import compute_elo, expected_score


def load_afcon_data(path="../data/afcon_results.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def predict_next_can_winner(afcon_df, n_simulations=10000):
    """
    Prédit les probabilités de victoire à la prochaine CAN
    en utilisant le Elo final des équipes.

    n_simulations : nombre de simulations Monte-Carlo.
    """
    # 1. Calcul Elo
    _, final_ratings = compute_elo(afcon_df)

    teams = list(final_ratings.keys())
    ratings = np.array([final_ratings[t] for t in teams])

    # 2. Convertir les Elo en probabilités brutes
    #    (méthode softmax)
    exp_ratings = np.exp(ratings / 200)  # réduction du scale
    probabilities = exp_ratings / exp_ratings.sum()

    prediction_df = pd.DataFrame(
        {"team": teams, "elo": ratings, "probability_next_can": probabilities}
    ).sort_values("probability_next_can", ascending=False)

    return prediction_df


def predict_match(elo_A, elo_B):
    """
    Donne la probabilité que l'équipe A batte l'équipe B.
    """
    return expected_score(elo_A, elo_B)
