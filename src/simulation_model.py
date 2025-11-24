import json

import numpy as np
import pandas as pd

from src.elo_weighted import compute_weighted_elo
from src.predict_weighted import load_qualified_teams, match_probability


# ============================================================
# 1. Charger Elo pondéré uniquement pour les qualifiés
# ============================================================
def load_elo_for_simulation(
    results_path="../data/results.csv",
    qualified_path="../src/qualified_teams_next_can.json",
):

    df = pd.read_csv(results_path)
    df["date"] = pd.to_datetime(df["date"])

    qualified = load_qualified_teams(qualified_path)

    _, final_elo = compute_weighted_elo(df)

    # filtrer sur les qualifiés
    final_elo = {team: elo for team, elo in final_elo.items() if team in qualified}

    return final_elo, qualified


# ============================================================
# 2. Simuler les matchs de groupe
# ============================================================
def simulate_group_match(teamA, teamB, elos):
    """
    Retourne le gagnant ou nul avec probabilités réalistes :
    - P(A gagne) = elo prob
    - P(B gagne)
    - P(Nul) = 25% ajusté (standard Elo football)
    """
    pA = match_probability(teamA, teamB, elos)
    pB = 1 - pA

    # probabilité de nul (classique football) = 25 %
    pDraw = 0.25

    # réajustement pour que pA + pB + pDraw = 1
    pA = pA * (1 - pDraw)
    pB = pB * (1 - pDraw)

    probs = [pA, pDraw, pB]
    outcome = np.random.choice(["A", "D", "B"], p=probs)

    if outcome == "A":
        return 3, 0  # 3 points
    elif outcome == "B":
        return 0, 3
    else:
        return 1, 1  # nul


# ============================================================
# 3. Simuler un groupe de 4 équipes (A,B,C,D)
# ============================================================
def simulate_group(teams, elos):
    """
    Retourne un classement groupe avec points, diff Elo, etc.
    """
    results = {team: {"points": 0, "elo": elos[team]} for team in teams}

    matchups = [
        (teams[0], teams[1]),
        (teams[0], teams[2]),
        (teams[0], teams[3]),
        (teams[1], teams[2]),
        (teams[1], teams[3]),
        (teams[2], teams[3]),
    ]

    for A, B in matchups:
        pA, pB = simulate_group_match(A, B, elos)
        results[A]["points"] += pA
        results[B]["points"] += pB

    df = pd.DataFrame(
        [
            {"team": t, "points": results[t]["points"], "elo": results[t]["elo"]}
            for t in teams
        ]
    )

    df = df.sort_values(["points", "elo"], ascending=False).reset_index(drop=True)

    return df


# ============================================================
# 4. Regrouper 24 équipes en 6 groupes
# ============================================================
def assign_groups(teams):
    np.random.shuffle(teams)
    groups = {chr(65 + i): teams[i * 4 : (i + 1) * 4] for i in range(6)}  # A-F
    return groups


# ============================================================
# 5. Simuler un match élimination directe
# ============================================================
def simulate_knockout(teamA, teamB, elos):
    """
    Match à élimination directe :
    Pas de nul → tirs au but si nécessaire
    """
    pA = match_probability(teamA, teamB, elos)

    # pas de nul, objectif = passer
    winner = teamA if np.random.rand() < pA else teamB
    return winner


# ============================================================
# 6. Construire les 8es de finale selon les règles CAN
# ============================================================
def build_round_of_16(group_rankings):
    """
    group_rankings = dict:
    {
        "A": DataFrame classement groupe A,
        "B": DataFrame classement groupe B,
        ...
    }
    """

    # 1ers & 2es directs
    firsts = [group_rankings[g].iloc[0]["team"] for g in group_rankings]
    seconds = [group_rankings[g].iloc[1]["team"] for g in group_rankings]

    # récupérer les 4 meilleurs troisièmes
    thirds = []
    for g in group_rankings:
        thirds.append(
            {
                "team": group_rankings[g].iloc[2]["team"],
                "points": group_rankings[g].iloc[2]["points"],
            }
        )

    thirds = pd.DataFrame(thirds).sort_values("points", ascending=False).head(4)
    thirds = list(thirds["team"])

    # Création du bracket générique (tirage) :
    np.random.shuffle(firsts)
    np.random.shuffle(seconds)
    np.random.shuffle(thirds)

    # On remplit simplement : 16 équipes → 8 matchs
    round_of_16 = firsts + seconds + thirds

    np.random.shuffle(round_of_16)

    return round_of_16


# ============================================================
# 7. Simuler un tournoi complet (poules + knockouts)
# ============================================================
def simulate_tournament(elos, qualified):
    # 1. Assignation des groupes
    groups = assign_groups(qualified.copy())

    # 2. Simulation de chaque groupe
    group_rankings = {}
    for group_name, teams in groups.items():
        group_rankings[group_name] = simulate_group(teams, elos)

    # 3. Construire les 16 équipes qualifiées
    r16 = build_round_of_16(group_rankings)

    # Knockout
    np.random.shuffle(r16)

    # Round of 16
    qf = []
    for i in range(0, 16, 2):
        winner = simulate_knockout(r16[i], r16[i + 1], elos)
        qf.append(winner)

    # Quarter-finals
    sf = []
    for i in range(0, 8, 2):
        winner = simulate_knockout(qf[i], qf[i + 1], elos)
        sf.append(winner)

    # Semi-finals
    finalists = []
    for i in range(0, 4, 2):
        winner = simulate_knockout(sf[i], sf[i + 1], elos)
        finalists.append(winner)

    # Final
    champion = simulate_knockout(finalists[0], finalists[1], elos)

    return champion


# ============================================================
# 8. Simulation Monte Carlo
# ============================================================
def monte_carlo_simulation(
    n_sims=10000,
    results_path="../data/results.csv",
    qualified_path="../src/qualified_teams_next_can.json",
):

    elos, qualified = load_elo_for_simulation(results_path, qualified_path)

    winners = []
    for _ in range(n_sims):
        winners.append(simulate_tournament(elos, qualified))

    winners = pd.Series(winners)

    prediction = winners.value_counts(normalize=True).sort_values(ascending=False)

    return prediction
