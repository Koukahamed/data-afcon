import os
import pandas as pd
from datetime import datetime
import json

from elo_weighted import compute_weighted_elo
from predict_weighted import predict_next_can
from simulation_model import monte_carlo_simulation
from simulation_poisson import (
    estimate_xg,
    poisson_score_matrix,
    match_probabilities_poisson,
    monte_carlo_poisson
)


# ============================================================
#         GENERATION DU RAPPORT MARKDOWN COMPLET
# ============================================================

def generate_markdown_report(
    output_path: str,
    results_path: str,
    qualified_path: str,
    elo_override=None,
    n_sims: int = 3000,
    use_poisson: bool = False
):
    """
    Génère un rapport Markdown complet :
    - Elo V1
    - Probabilités initiales
    - Simulation Monte Carlo (Elo ou Poisson)
    - Section avancée Poisson (xG + matrices)
    """

    # --------------------------------------------------------
    # 1) Chargement qualifiés
    # --------------------------------------------------------
    with open(qualified_path, "r", encoding="utf-8") as f:
        qualified_teams = json.load(f)["qualified_teams"]

    # --------------------------------------------------------
    # 2) Elo override ou recalcul Elo V1
    # --------------------------------------------------------
    if elo_override is None:
        df = pd.read_csv(results_path)
        df["date"] = pd.to_datetime(df["date"])
        _, elo = compute_weighted_elo(df)
    else:
        elo = elo_override

    # --------------------------------------------------------
    # 3) Softmax initial
    # --------------------------------------------------------
    softmax_pred, _, df = predict_next_can(
        qualified_path=qualified_path,
        results_path=results_path,
        elo_override=elo
    )
    softmax_pred = softmax_pred.sort_values(by="probability_initial_estimate", ascending=False)

    # --------------------------------------------------------
    # 4) Simulation Poisson OU Elo simple
    # --------------------------------------------------------
    if use_poisson:
        # derive fake attack/defense ratings from Elo V1
        elo_attack = {t: e + 30 for t, e in elo.items()}
        elo_defense = {t: e - 30 for t, e in elo.items()}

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
            elo_override=elo
        )


    # ============================================================
    #        ÉCRITURE DU RAPPORT MARKDOWN
    # ============================================================

    with open(output_path, "w", encoding="utf-8") as f:

        # HEADER
        f.write("# 🏆 Rapport de Prédiction CAN — Version Poisson + Elo\n")
        f.write(f"**Généré le :** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write("\n---\n\n")

        # QUALIFIED
        f.write("## 🌍 Équipes qualifiées\n")
        for team in qualified_teams:
            f.write(f"- {team}\n")
        f.write("\n---\n\n")

        # ELO SECTION
        f.write("## 📊 Classement Elo (Version 1)\n")
        df_elo = pd.DataFrame({
            "Team": list(elo.keys()),
            "Elo": list(elo.values())
        }).sort_values("Elo", ascending=False)

        f.write(df_elo.to_markdown(index=False))
        f.write("\n\n---\n")

        # SOFTMAX SECTION
        f.write("## 🔥 Probabilités initiales (Softmax Elo)\n")
        df_softmax = pd.DataFrame({
            "Team": softmax_pred["team"],
            "Probability (%)": (softmax_pred["probability_initial_estimate"] * 100).round(2)
        })

        f.write(df_softmax.to_markdown(index=False))
        f.write("\n\n---\n")

        # MONTE CARLO SECTION
        f.write(f"## 🎯 Monte Carlo ({'Poisson' if use_poisson else 'Elo simple'}) — {n_sims} simulations\n")

        df_mc = pd.DataFrame({
            "Team": mc_pred.index,
            "Win Probability (%)": (mc_pred.values * 100).round(2)
        })
        f.write(df_mc.to_markdown(index=False))
        f.write("\n\n---\n")

        # ============================================================
        #          SECTION AVANCÉE POISSON (si activé)
        # ============================================================
        if use_poisson:
            f.write("## ⚽ Analyse Poisson avancée\n")
            f.write("Cette section présente :\n")
            f.write("- les xG estimés\n")
            f.write("- les matrices de scores\n")
            f.write("- les probabilités de Win/Draw/Loss\n\n")

            # Sélection du top 2 pour l'analyse détaillée
            top_teams = df_mc["Team"].values[:2]
            A, B = top_teams[0], top_teams[1]

            f.write(f"### 🔍 Match clé analysé : **{A} vs {B}**\n")

            # Fake attack/defense (car Elo V1)
            elo_attack = {t: e + 30 for t, e in elo.items()}
            elo_defense = {t: e - 30 for t, e in elo.items()}

            xg_A = estimate_xg(elo_attack[A], elo_defense[B])
            xg_B = estimate_xg(elo_attack[B], elo_defense[A])

            f.write(f"- xG {A} : **{xg_A:.2f}**\n")
            f.write(f"- xG {B} : **{xg_B:.2f}**\n\n")

            # Matrix
            matrix = poisson_score_matrix(xg_A, xg_B)
            df_matrix = pd.DataFrame(
                matrix,
                index=[f"{i} buts" for i in range(matrix.shape[0])],
                columns=[f"{j} buts" for j in range(matrix.shape[1])]
            )
            f.write("#### 🧮 Matrice de scores probables (Poisson)\n")
            f.write(df_matrix.to_markdown())
            f.write("\n\n")

            # Win/Draw/Loss
            pA, pD, pB = match_probabilities_poisson(xg_A, xg_B)

            f.write("#### 📈 Probabilités issues de Poisson\n")
            f.write(f"- Victoire {A} : **{pA*100:.2f}%**\n")
            f.write(f"- Match nul   : **{pD*100:.2f}%**\n")
            f.write(f"- Victoire {B} : **{pB*100:.2f}%**\n\n")

            f.write("---\n\n")

        # END REPORT
        f.write("### 🧠 Conclusion globale\n")
        if use_poisson:
            f.write("- Le modèle Poisson fournit une simulation basée sur des scores réalistes.\n")
            f.write("- Les xG permettent une analyse plus fine que Elo simple.\n")
        else:
            f.write("- Simulation basée uniquement sur Elo classique.\n")

    print(f"📄 Rapport généré : {output_path}")
