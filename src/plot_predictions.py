import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from simulation_model import monte_carlo_simulation
from simulation_poisson import monte_carlo_poisson


# =====================================================================
#   Fonction principale : génération des 3 graphiques
# =====================================================================

def generate_all_plots(
    n_sims,
    results_path,
    qualified_path,
    elo_override=None,
    use_poisson=False,
    output_dir="../dashboards"
):
    """
    Version compatible V1 (Elo) + V3 (Poisson)
    --------------------------------------------------
    - si use_poisson=True -> simulation Poisson
    - sinon -> simulation Elo simple
    - elo_override accepté même s'il n'est pas utilisé (clean API)
    """

    os.makedirs(output_dir, exist_ok=True)

    # ===============================================================
    # 1. Exécuter la simulation Monte Carlo (Elo OU Poisson)
    # ===============================================================
    if use_poisson:
        # Fake attack/defense if Elo V1
        elo_attack = {t: elo_override[t] + 30 for t in elo_override}
        elo_defense = {t: elo_override[t] - 30 for t in elo_override}

        mc_pred = monte_carlo_poisson(
            n_sims=n_sims,
            qualified_path=qualified_path,
            elo_attack=elo_attack,
            elo_defense=elo_defense
        )
    else:
        mc_pred = monte_carlo_simulation(
            n_sims=n_sims,
            results_path=results_path,
            qualified_path=qualified_path,
            elo_override=elo_override
        )

    # ===============================================================
    # 2. Graphique : Probabilités de victoire
    # ===============================================================
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x=mc_pred.index,
        y=mc_pred.values * 100
    )
    plt.xticks(rotation=45)
    plt.ylabel("Probabilité de victoire (%)")
    plt.title("Probabilité de gagner la CAN (Monte Carlo)")

    plt.tight_layout()
    plot_path_1 = os.path.join(output_dir, "prob_win.png")
    plt.savefig(plot_path_1)
    plt.close()

    # ===============================================================
    # 3. Graphique : Top 5 équipes
    # ===============================================================
    top5 = mc_pred.head(5)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        x=top5.index,
        y=top5.values * 100
    )
    plt.xticks(rotation=45)
    plt.ylabel("Probabilité (%)")
    plt.title("Top 5 — Favoris CAN")

    plt.tight_layout()
    plot_path_2 = os.path.join(output_dir, "top5.png")
    plt.savefig(plot_path_2)
    plt.close()

    # ===============================================================
    # 4. Graphique : Distribution complète
    # ===============================================================
    plt.figure(figsize=(10, 6))
    sns.histplot(mc_pred.values * 100)
    plt.xlabel("Probabilité (%)")
    plt.title("Distribution des probabilités de victoire")

    plt.tight_layout()
    plot_path_3 = os.path.join(output_dir, "distribution.png")
    plt.savefig(plot_path_3)
    plt.close()

    print(f"🎉 Graphiques générés dans {output_dir}/")
