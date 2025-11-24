
import numpy as np
import pandas as pd
from scipy.stats import norm

def simulate_match(team1_rating, team2_rating):
    """Simule un match entre deux équipes."""
    prob1 = 1 / (1 + 10 ** ((team2_rating - team1_rating) / 400))
    return np.random.choice(["Win", "Loss", "Draw"], p=[prob1, 1 - prob1, 0.1])  # 10% de match nul

def simulate_tournament(teams, ratings, n_simulations=1000):
    """Simule un tournoi (ex: CAN 2025)."""
    results = {team: 0 for team in teams}

    for _ in range(n_simulations):
        # Phase de groupes (simplifiée)
        groups = np.array_split(teams, 4)
        winners = []
        for group in groups:
            group_results = {team: 0 for team in group}
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    team1, team2 = group[i], group[j]
                    result = simulate_match(ratings[team1], ratings[team2])
                    if result == "Win":
                        group_results[team1] += 3
                    elif result == "Draw":
                        group_results[team1] += 1
                        group_results[team2] += 1
                    else:
                        group_results[team2] += 3
            winners.extend(sorted(group_results, key=group_results.get, reverse=True)[:2])

        # Phase à élimination directe
        while len(winners) > 1:
            next_round = []
            for i in range(0, len(winners), 2):
                team1, team2 = winners[i], winners[i + 1]
                result = simulate_match(ratings[team1], ratings[team2])
                next_round.append(team1 if result == "Win" else team2)
            winners = next_round

        results[winners[0]] += 1

    # Probabilités de victoire
    probabilities = {team: count / n_simulations for team, count in results.items()}
    return probabilities
