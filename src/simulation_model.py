import json
import numpy as np
import pandas as pd


# ============================================================
# Charger équipes qualifiées
# ============================================================

def load_qualified_teams(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["qualified_teams"]


# ============================================================
# Probabilité match Elo simple
# ============================================================

def match_probability(team_A, team_B, elo_dict):
    rating_A = elo_dict.get(team_A, 1500)
    rating_B = elo_dict.get(team_B, 1500)
    return 1 / (1 + 10 ** ((rating_B - rating_A) / 400))


# ============================================================
# Simulation Monte Carlo simple — V1
# Patch : accepte elo_override
# ============================================================

def monte_carlo_simulation(
    n_sims,
    results_path,
    qualified_path,
    elo_override=None    # ← 🔥 ajouté pour compatibilité V3
):
    """
    Version V1 (Elo simple), mais maintenant compatible
    avec le pipeline Poisson grâce à l'argument optionnel
    `elo_override`.
    """

    # --------------------------------------------------------
    # Chargement des qualifiés
    # --------------------------------------------------------
    teams = load_qualified_teams(qualified_path)

    # --------------------------------------------------------
    # Choix des Elo : override ou recomputation
    # --------------------------------------------------------
    if elo_override is None:
        # Elo V1 doit être recomputé
        from elo_weighted import compute_weighted_elo

        df = pd.read_csv(results_path)
        df["date"] = pd.to_datetime(df["date"])
        _, elo = compute_weighted_elo(df)
    else:
        # Elo fourni par le main
        elo = elo_override

    # --------------------------------------------------------
    # Monte Carlo
    # --------------------------------------------------------
    winners = []

    for _ in range(n_sims):
        remaining = teams.copy()
        np.random.shuffle(remaining)

        # Tournoi éliminatoire classique
        while len(remaining) > 1:
            next_round = []

            # Patch impair (comme Poisson) pour comportement cohérent
            if len(remaining) % 2 == 1:
                next_round.append(remaining[-1])
                remaining = remaining[:-1]

            for i in range(0, len(remaining), 2):
                A = remaining[i]
                B = remaining[i + 1]

                pA = match_probability(A, B, elo)
                winner = A if np.random.rand() < pA else B
                next_round.append(winner)

            remaining = next_round

        winners.append(remaining[0])

    winners = pd.Series(winners)
    return winners.value_counts(normalize=True).sort_values(ascending=False)
