import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from simulation_model import monte_carlo_simulation

# ==========================================
# PATHS & SETUP
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # dossier src/
DASHBOARD_DIR = os.path.join(BASE_DIR, "..", "dashboards")

os.makedirs(DASHBOARD_DIR, exist_ok=True)


# ==========================================
# 1. Plot : Probabilités de victoire
# ==========================================
def plot_win_probabilities(prediction):
    """
    prediction : Pandas Series
    index = teams
    values = probability from 0 to 1
    """
    plt.figure(figsize=(10, 8))

    sns.barplot(
        x=prediction.values * 100,
        y=prediction.index,
        hue=prediction.index,       # correction warning Seaborn
        palette="viridis",
        dodge=False,
        legend=False
    )

    plt.xlabel("Probabilité de victoire (%)")
    plt.ylabel("Équipe")
    plt.title("Probabilités de gagner la prochaine CAN (Monte Carlo)")

    for i, v in enumerate(prediction.values * 100):
        plt.text(v + 0.5, i, f"{v:.1f}%", va="center")

    plt.tight_layout()

    # Save file
    output_file = os.path.join(DASHBOARD_DIR, "prob_win.png")
    plt.savefig(output_file)
    plt.close()


# ==========================================
# 2. Plot : Distribution brute des champions
# ==========================================
def plot_champion_distribution(prediction):
    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=prediction.index,
        y=prediction.values * 100,
        hue=prediction.index,
        palette="rocket",
        dodge=False,
        legend=False
    )

    plt.ylabel("Probabilité (%)")
    plt.xlabel("Équipe")
    plt.title("Distribution des champions – Simulation Monte Carlo")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_file = os.path.join(DASHBOARD_DIR, "champion_distribution.png")
    plt.savefig(output_file)
    plt.close()


# ==========================================
# 3. Plot : Probabilités cumulées
# ==========================================
def plot_cumulative_probabilities(prediction):
    df = prediction.sort_values(ascending=False)
    cum = df.cumsum() * 100

    plt.figure(figsize=(10, 6))
    plt.plot(cum.values, marker="o")

    plt.title("Probabilités cumulées – Concentration de la compétition")
    plt.xlabel("Rang des équipes")
    plt.ylabel("Probabilité cumulée (%)")
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()

    output_file = os.path.join(DASHBOARD_DIR, "cumulative_prob.png")
    plt.savefig(output_file)
    plt.close()


# ==========================================
# 4. Fonction globale : Générer tous les plots
# ==========================================
def generate_all_plots(n_sims=10000,
                       results_path="../data/results.csv",
                       qualified_path="../src/qualified_teams_next_can.json"):

    print("🎯 Lancement des simulations Monte Carlo pour les graphiques...")
    prediction = monte_carlo_simulation(
        n_sims=n_sims,
        results_path=results_path,
        qualified_path=qualified_path
    )

    print("📊 Génération des graphiques...")

    plot_win_probabilities(prediction)
    plot_champion_distribution(prediction)
    plot_cumulative_probabilities(prediction)

    print("🎉 Graphiques générés dans /dashboards/")

    return prediction
