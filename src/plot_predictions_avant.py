import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.simulation_model import monte_carlo_simulation


# ============================================================
# 1. Plot simple : probabilités de gagner la CAN
# ============================================================
def plot_win_probabilities(prediction, save_path="../dashboards/prob_win.png"):
    """
    prediction = Series :
    index = team names
    values = probabilities (0–1)
    """

    plt.figure(figsize=(10, 8))
    sns.barplot(
        x=prediction.values * 100, y=prediction.index, orient="h", palette="viridis"
    )

    plt.xlabel("Probabilité de victoire (%)")
    plt.ylabel("Équipe")
    plt.title("Probabilités de gagner la prochaine CAN (Simulation Monte Carlo)")

    for i, v in enumerate(prediction.values * 100):
        plt.text(v + 0.5, i, f"{v:.1f}%", va="center")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ============================================================
# 2. Plot distribution brute des champions
# ============================================================
def plot_champion_distribution(
    prediction, save_path="../dashboards/champion_distribution.png"
):
    """
    Same prediction Series
    """

    plt.figure(figsize=(12, 6))
    sns.barplot(x=prediction.index, y=prediction.values * 100, palette="rocket")

    plt.ylabel("Probabilité (%)")
    plt.xlabel("Équipe")
    plt.title("Distribution des champions – Monte Carlo")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ============================================================
# 3. Courbe cumulative des chances
# ============================================================
def plot_cumulative_probabilities(
    prediction, save_path="../dashboards/cumulative_prob.png"
):
    """
    Classement cumulé : exemple :
    1er : 22%
    1er + 2e : 40%
    1er + 2e + 3e : 55%
    etc.
    """

    df = prediction.copy()
    df = df.sort_values(ascending=False)
    cum = df.cumsum() * 100

    plt.figure(figsize=(10, 6))
    plt.plot(cum.values, marker="o")
    plt.title("Probabilités cumulées – à quel niveau se trouve un favori ?")
    plt.xlabel("Rang dans le classement")
    plt.ylabel("Probabilité cumulée (%)")
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ============================================================
# 4. Fonction full-plot : génère tous les graphiques d'un coup
# ============================================================
def generate_all_plots(
    n_sims=10000,
    results_path="../data/results.csv",
    qualified_path="../src/qualified_teams_next_can.json",
):

    # lancer la simulation Monte Carlo
    prediction = monte_carlo_simulation(n_sims, results_path, qualified_path)

    # 1. probabilité de victoire
    plot_win_probabilities(prediction)

    # 2. distribution brute des champions
    plot_champion_distribution(prediction)

    # 3. cumul
    plot_cumulative_probabilities(prediction)

    print("🎉 Graphiques générés dans /dashboards/")
    return prediction
