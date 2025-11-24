import numpy as np
import pandas as pd


def expected_score(rating_a, rating_b):
    """
    Score attendu pour l'équipe A selon Elo.
    """
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def update_elo(rating_a, rating_b, score_a, k=30):
    """
    Met à jour le Elo de A et B après un match.
    score_a = 1 (victoire), 0.5 (nul), 0 (défaite)
    """
    expected_a = expected_score(rating_a, rating_b)
    new_a = rating_a + k * (score_a - expected_a)

    expected_b = expected_score(rating_b, rating_a)
    score_b = 1 - score_a
    new_b = rating_b + k * (score_b - expected_b)

    return new_a, new_b


def compute_elo(df, initial_rating=1500, k=30):
    """
    Calcule l'Elo pour toutes les équipes à partir d'un DataFrame AFCON.
    Retourne un DataFrame avec l'Elo au fil du temps.
    """

    df = df.sort_values("date").copy()

    ratings = {}
    records = []

    for _, row in df.iterrows():
        team_a = row["home_team"]
        team_b = row["away_team"]
        score_a = row["home_score"]
        score_b = row["away_score"]

        # initialise si équipe nouvelle
        if team_a not in ratings:
            ratings[team_a] = initial_rating
        if team_b not in ratings:
            ratings[team_b] = initial_rating

        # déterminer score logique pour Elo
        if score_a > score_b:
            result_a = 1
        elif score_a == score_b:
            result_a = 0.5
        else:
            result_a = 0

        new_a, new_b = update_elo(ratings[team_a], ratings[team_b], result_a, k=k)

        ratings[team_a] = new_a
        ratings[team_b] = new_b

        records.append(
            {
                "date": row["date"],
                "home_team": team_a,
                "away_team": team_b,
                "home_elo": new_a,
                "away_elo": new_b,
            }
        )

    return pd.DataFrame(records), ratings
