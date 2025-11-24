import numpy as np
import pandas as pd
import json
from scipy.stats import poisson


# ============================================================
#         1) Chargement des équipes qualifiées
# ============================================================

def load_qualified_teams(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["qualified_teams"]


# ============================================================
#         2) ESTIMATION xG (basé sur ELO V2)
# ============================================================

def estimate_xg(elo_attack_A, elo_defense_B):
    """
    Estime les expected goals (xG) d’une équipe A contre B.
    Formule simple → améliorable plus tard.
    """
    base_rate = 1.25  # moyenne CAF
    attack_factor = (elo_attack_A - 1500) / 400
    defense_factor = (1500 - elo_defense_B) / 400

    xg = base_rate * (1 + attack_factor) * (1 + defense_factor)
    return max(0.05, xg)  # jamais xG = 0


# ============================================================
#         3) MATRICE DE SCORES POISSON
# ============================================================

def poisson_score_matrix(xg_A, xg_B, max_goals=6):
    """
    Retourne la matrice des probabilités de score :
    P(A marque i ET B marque j)
    """
    matrix = np.zeros((max_goals + 1, max_goals + 1))

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            matrix[i, j] = poisson.pmf(i, xg_A) * poisson.pmf(j, xg_B)

    return matrix


# ============================================================
#         4) Probabilités W/D/L via Poisson
# ============================================================

def match_probabilities_poisson(xg_A, xg_B):
    matrix = poisson_score_matrix(xg_A, xg_B)

    p_home = np.tril(matrix, -1).sum()
    p_draw = np.trace(matrix)
    p_away = np.triu(matrix, 1).sum()

    return p_home, p_draw, p_away


# ============================================================
#         5) Simulation d’un match (temps réglementaire)
# ============================================================

def simulate_match_poisson(xg_A, xg_B):
    goals_A = poisson.rvs(xg_A)
    goals_B = poisson.rvs(xg_B)
    return goals_A, goals_B


# ============================================================
#         6) Simulation d’un match éliminatoire
# ============================================================

def simulate_elimination_game(elo_attack, elo_defense, team_A, team_B):
    # xG initiaux
    xg_A = estimate_xg(elo_attack[team_A], elo_defense[team_B])
    xg_B = estimate_xg(elo_attack[team_B], elo_defense[team_A])

    # Score 90 min
    gA, gB = simulate_match_poisson(xg_A, xg_B)

    if gA != gB:
        return team_A if gA > gB else team_B

    # Prolongations → x0.5 xG
    gA_et, gB_et = simulate_match_poisson(xg_A * 0.5, xg_B * 0.5)
    gA += gA_et
    gB += gB_et

    if gA != gB:
        return team_A if gA > gB else team_B

    # Penalties → pile ou face légèrement favorisé par Elo
    pA = 1 / (1 + 10 ** ((elo_defense[team_A] - elo_defense[team_B]) / 600))
    return team_A if np.random.rand() < pA else team_B


# ============================================================
#         7) Monte Carlo complet (Simulation Poisson)
# ============================================================

def monte_carlo_poisson(
    n_sims,
    qualified_path,
    elo_attack,
    elo_defense
):
    teams = load_qualified_teams(qualified_path)
    winners = []

    for _ in range(n_sims):
        remaining = teams.copy()
        np.random.shuffle(remaining)

        while len(remaining) > 1:
            next_round = []

            # S'il y a un nombre impair d'équipes → bye automatique
            if len(remaining) % 2 == 1:
                bye_team = remaining[-1]
                next_round.append(bye_team)
                remaining = remaining[:-1]  # On enlève l'équipe bye du tour courant

            # Simulation des matchs pairés
            for i in range(0, len(remaining), 2):
                A = remaining[i]
                B = remaining[i + 1]
                winner = simulate_elimination_game(elo_attack, elo_defense, A, B)
                next_round.append(winner)

            remaining = next_round

        winners.append(remaining[0])

    winners = pd.Series(winners)
    return winners.value_counts(normalize=True).sort_values(ascending=False)
