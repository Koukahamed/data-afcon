import numpy as np
import pandas as pd

from src.elo import compute_elo, expected_score


def load_afcon_data(path="../data/afcon_results.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def simulate_match(team_A, team_B, ratings):
    """
    Simule un match entre A et B en utilisant les Elo.
    Retourne le gagnant.
    """
    elo_A = ratings[team_A]
    elo_B = ratings[team_B]

    # Probabilité que A gagne
    p_A = expected_score(elo_A, elo_B)

    # Tirage aléatoire
    if np.random.rand() < p_A:
        return team_A
    else:
        return team_B


def simulate_can(ratings):
    """
    Simule une CAN entière. Gère les cas où le nombre d'équipes est impair
    en donnant un 'bye' (qualification automatique) à la dernière équipe.
    """
    teams = list(ratings.keys())
    np.random.shuffle(teams)

    current_round = teams.copy()

    while len(current_round) > 1:
        next_round = []
        i = 0

        while i < len(current_round):
            # Si paire, match A vs B
            if i + 1 < len(current_round):
                team_A = current_round[i]
                team_B = current_round[i + 1]
                winner = simulate_match(team_A, team_B, ratings)
                next_round.append(winner)
                i += 2
            else:
                # Si impair, team_A passe automatiquement
                next_round.append(current_round[i])
                i += 1

        current_round = next_round

    return current_round[0]


def simulate_many_cans(afcon_df, n_simulations=10000):
    """
    Effectue un grand nombre de simulations de CAN.
    Retourne les probabilités estimées de victoire.
    """
    _, ratings = compute_elo(afcon_df)

    winners = []

    for _ in range(n_simulations):
        winner = simulate_can(ratings)
        winners.append(winner)

    winners = pd.Series(winners)

    prediction = winners.value_counts(normalize=True).sort_values(ascending=False)

    return prediction
