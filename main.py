import sys
import os
import pandas as pd

# =====================================================
# AUTO-ADD src/ TO PATH
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
DATA_DIR = os.path.join(BASE_DIR, "data")
REPORT_DIR = os.path.join(BASE_DIR, "report")
DASH_DIR = os.path.join(BASE_DIR, "dashboards")

sys.path.append(SRC_DIR)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(DASH_DIR, exist_ok=True)

# =====================================================
# IMPORTS
# =====================================================

from src.elo_weighted import compute_weighted_elo          # V1 Elo simple
from src.predict_weighted import predict_next_can
from src.simulation_model import monte_carlo_simulation    # V1 Monte Carlo
from src.simulation_poisson import monte_carlo_poisson     # V3 feature Poisson
from src.plot_predictions import generate_all_plots
from src.generate_report import generate_markdown_report


# =====================================================
# CONFIG
# =====================================================

USE_POISSON = True            # 🔥 Active la simulation Poisson
N_SIMULATIONS = 3000

RESULTS_FILE = "results.csv"
QUALIFIED_FILE = "qualified_teams_next_can.json"


# =====================================================
# PIPELINE
# =====================================================

def run_pipeline():

    print("🚀 Pipeline AFCON Prediction — Version 3.0.0 (Poisson)\n")

    results_path = os.path.join(DATA_DIR, RESULTS_FILE)
    qualified_path = os.path.join(SRC_DIR, QUALIFIED_FILE)

    # --------------------------------------------------------
    # 1. Elo pondéré (V1)
    # --------------------------------------------------------
    print("📌 Étape 1/5 : Calcul Elo (V1)...")
    df = pd.read_csv(results_path)
    df["date"] = pd.to_datetime(df["date"])

    history, elo = compute_weighted_elo(df)
    print("✔️ Elo V1 calculé.")

    # --------------------------------------------------------
    # 2. Softmax initial
    # --------------------------------------------------------
    print("\n📌 Étape 2/5 : Probabilités initiales (Softmax Elo)...")
    preds_softmax, _, _ = predict_next_can(
        qualified_path=qualified_path,
        results_path=results_path,
        elo_override=elo
    )
    print("✔️ Softmax :")
    print(preds_softmax.head())

    # --------------------------------------------------------
    # 3. Monte Carlo
    # --------------------------------------------------------
    print("\n📌 Étape 3/5 : Simulation Monte Carlo...")

    if USE_POISSON:
        print("➡️ MODE : Simulation Poisson (scores réalistes)")
        # Elo V1 does not have attack/defense so we derive them
        elo_attack = {t: e + 30 for t, e in elo.items()}
        elo_defense = {t: e - 30 for t, e in elo.items()}

        mc_pred = monte_carlo_poisson(
            n_sims=N_SIMULATIONS,
            qualified_path=qualified_path,
            elo_attack=elo_attack,
            elo_defense=elo_defense
        )

    else:
        print("➡️ MODE : Simulation Elo simple")
        mc_pred = monte_carlo_simulation(
            n_sims=N_SIMULATIONS,
            results_path=results_path,
            qualified_path=qualified_path,
            elo_override=elo
        )

    print("✔️ Simulation MC terminée :")
    print(mc_pred.head())

    # --------------------------------------------------------
    # 4. Graphiques
    # --------------------------------------------------------
    print("\n📌 Étape 4/5 : Graphiques...")
    generate_all_plots(
        n_sims=N_SIMULATIONS,
        results_path=results_path,
        qualified_path=qualified_path,
        elo_override=elo
    )
    print("✔️ Dashboards générés.")

    # --------------------------------------------------------
    # 5. Rapport
    # --------------------------------------------------------
    print("\n📌 Étape 5/5 : Rapport Markdown...")
    report_path = os.path.join(REPORT_DIR, "can_prediction_report_poisson.md")
    generate_markdown_report(
        output_path=report_path,
        results_path=results_path,
        qualified_path=qualified_path,
        elo_override=elo,
        n_sims=N_SIMULATIONS,
        use_poisson=USE_POISSON
    )

    print(f"✔️ Rapport généré : {report_path}")

    print("\n🎉 Pipeline 3.0.0 (Poisson) terminée avec succès !")


if __name__ == "__main__":
    run_pipeline()
