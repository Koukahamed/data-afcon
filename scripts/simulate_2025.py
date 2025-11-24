import pandas as pd
import numpy as np
import random
from elo_model import calculate_elo, get_latest_ratings, initialize_elo_ratings

# Charger le calendrier 2025
def load_schedule():
    df = pd.read_csv("data/afcon_2025_schedule_en.csv", parse_dates=["date"], dayfirst=True)
    return df

# Simuler un match
def simulate_match(team1, team2, ratings):
    rating1 = ratings.get(team1, 1500)
    rating2 = ratings.get(team2, 1500)
    prob1 = 1 / (1 + 10 ** ((rating2 - rating1) / 400))

    # Simuler un score réaliste
    if np.random.random() < prob1:
        return team1, np.random.choice([1, 2, 2, 3]), np.random.choice([0, 1, 1, 2])
    elif np.random.random() < 0.3:  # 30% de match nul
        score = np.random.choice([0, 1, 2])
        return None, score, score
    else:
        return team2, np.random.choice([0, 1]), np.random.choice([1, 2, 2, 3])

# Simuler la phase de groupes
def simulate_group_stage(schedule, ratings):
    # Organiser les équipes par groupe
    groups = {}
    for _, row in schedule[schedule["stage"] == "Group Stage"].iterrows():
        group = row["group"]
        if group not in groups:
            groups[group] = set()
        groups[group].add(row["home_team"])
        groups[group].add(row["away_team"])
    groups = {k: list(v) for k, v in groups.items()}

    # Initialiser les classements
    standings = {group: {team: {"points": 0, "gd": 0, "gs": 0, "ga": 0}
                        for team in teams}
                for group, teams in groups.items()}

    # Simuler les matchs
    results = []
    for _, row in schedule[schedule["stage"] == "Group Stage"].iterrows():
        winner, score1, score2 = simulate_match(row["home_team"], row["away_team"], ratings)
        results.append({
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "score1": score1,
            "score2": score2,
            "group": row["group"],
            "winner": winner
        })

        # Mettre à jour les classements
        for team in [row["home_team"], row["away_team"]]:
            if team == row["home_team"]:
                gs, ga = score1, score2
            else:
                gs, ga = score2, score1
            standings[row["group"]][team]["gs"] += gs
            standings[row["group"]][team]["ga"] += ga
            standings[row["group"]][team]["gd"] += gs - ga

        # Attribuer les points
        if score1 > score2:
            standings[row["group"]][row["home_team"]]["points"] += 3
        elif score1 < score2:
            standings[row["group"]][row["away_team"]]["points"] += 3
        else:
            standings[row["group"]][row["home_team"]]["points"] += 1
            standings[row["group"]][row["away_team"]]["points"] += 1

    return standings, results

# Sélectionner les qualifiés (1er, 2ème et 4 meilleurs 3èmes)
def get_qualified_teams(standings):
    qualified = []
    third_places = []

    for group, teams in standings.items():
        sorted_teams = sorted(
            teams.items(),
            key=lambda x: (x[1]["points"], x[1]["gd"], x[1]["gs"]),
            reverse=True
        )
        qualified.extend([team for team, _ in sorted_teams[:2]])
        third_places.append((group, sorted_teams[2][0], sorted_teams[2][1]))

    # Trier les 3èmes par points puis différence de buts
    third_places.sort(key=lambda x: (x[2]["points"], x[2]["gd"]), reverse=True)
    qualified.extend([team for _, team, _ in third_places[:4]])

    return qualified

# Simuler la phase finale
def simulate_knockout_stage(qualified, ratings):
    # Mélanger les équipes qualifiées
    random.shuffle(qualified)

    # Huitièmes de finale
    winners = []
    for i in range(0, len(qualified), 2):
        team1, team2 = qualified[i], qualified[i+1]
        winner, _, _ = simulate_match(team1, team2, ratings)
        winners.append(winner)

    # Quarts de finale
    semi_finalists = []
    for i in range(0, len(winners), 2):
        team1, team2 = winners[i], winners[i+1]
        winner, _, _ = simulate_match(team1, team2, ratings)
        semi_finalists.append(winner)

    # Demi-finales
    finalists = []
    for i in range(0, len(semi_finalists), 2):
        team1, team2 = semi_finalists[i], semi_finalists[i+1]
        winner, _, _ = simulate_match(team1, team2, ratings)
        finalists.append(winner)

    # Finale et petite finale
    champion = finalists[0] if np.random.random() < 0.5 else finalists[1]
    third = semi_finalists[0] if semi_finalists[0] not in finalists else semi_finalists[1]

    return champion, third

# Exécuter la simulation complète
def run_simulation(n_simulations=1000):
    ratings = initialize_elo_ratings(pd.DataFrame())
    schedule = load_schedule()
    champions = {}
    third_places = {}

    for _ in range(n_simulations):
        standings, _ = simulate_group_stage(schedule, ratings)
        qualified = get_qualified_teams(standings)
        champion, third = simulate_knockout_stage(qualified, ratings)

        champions[champion] = champions.get(champion, 0) + 1
        third_places[third] = third_places.get(third, 0) + 1

    # Probabilités
    total = n_simulations
    champions_prob = {k: v / total for k, v in champions.items()}
    third_prob = {k: v / total for k, v in third_places.items()}

    return champions_prob, third_prob, standings

if __name__ == "__main__":
    champions, third, standings = run_simulation()
    print("Probabilités de victoire :")
    for team, prob in sorted(champions.items(), key=lambda x: -x[1]):
        print(f"{team}: {prob:.1%}")

    print("\nProbabilités pour la 3ème place :")
    for team, prob in sorted(third.items(), key=lambda x: -x[1]):
        print(f"{team}: {prob:.1%}")

    print("\nExemple de classement (Groupe A) :")
    for team, stats in standings["A"].items():
        print(f"{team}: {stats['points']} pts (GD: {stats['gd']})")
