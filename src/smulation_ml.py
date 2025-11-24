import numpy as np
import pandas as pd
import json

from src.predict_ml import predict_match_ml


# ============================================================
# 1) Charger les équipes qualifiées
# ============================================================

def load_qualified_teams(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["qualified_teams"]


# ============================================================
# 2) Simuler un match via ML
# ============================================================

def simulate_ml_match(teamA, teamB, models_dir="../models", results_path="../data/results.csv"):
    """
    Retourne le gagnant du match A vs B selon ML.
    """

    p = predict_match_ml(teamA, teamB, models_dir=models_dir, results_path=results_path)

    r = np.random.rand()

    if r < p["home_win"]:
        return teamA
    elif r < p["home_win"] + p["draw"]:
        # Draw → tirage au sort (comme une séance de tirs au but)
        return np.random.choice([teamA, teamB])
    else:
        return teamB


# ============================================================
# 3) Simulation Monte Carlo complète de la CAN (ML)
# ============================================================

def monte_carlo_ml(
    n_sims=1000,
    qualified_path="../src/qualified_teams_next_can.json",
    models_dir="../models",
    results_path="../data/results.csv"
):
    """
    Simule toute la CAN via un modèle ML.
    Retourne un tableau (Series) : équipes et probas de gagner le tournoi.
    """

    teams = load_qualified_teams(qualified_path)
    winners = []

    for _ in range(n_sims):
        remaining = teams.copy()
        np.random.shuffle(remaining)

        # Tournoi à élimination directe simplifié
        while len(remaining) > 1:

            # Patch impair (donne un bye)
            next_round = []
            if len(remaining) % 2 == 1:
                next_round.append(remaining[-1])
                remaining = remaining[:-1]

            # Matches 1v1
            for i in range(0, len(remaining), 2):
                A = remaining[i]
                B = remaining[i + 1]

                winner = simulate_ml_match(A, B, models_dir=models_dir, results_path=results_path)
                next_round.append(winner)

            remaining = next_round

        winners.append(remaining[0])

    winners = pd.Series(winners)
    return winners.value_counts(normalize=True).sort_values(ascending=False)


# ============================================================
# 4) Test local
# ============================================================

if __name__ == "__main__":
    preds = monte_carlo_ml(n_sims=200)
    print(preds)
