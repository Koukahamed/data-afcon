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
from elo_weighted import compute_weighted_elo
from predict_weighted import predict_next_can
from simulation_model import monte_carlo_simulation
from plot_predictions import generate_all_plots
from generate_report import generate_markdown_report


def run_pipeline():
    print("🚀 Démarrage de la pipeline AFCON Prediction...\n")

    results_path = os.path.join(DATA_DIR, "results.csv")
    qualified_path = os.path.join(SRC_DIR, "qualified_teams_next_can.json")

    # -------------------------------
    # 1. Recalcul Elo pondéré
    # -------------------------------
    print("📌 Étape 1/5 : Calcul Elo pondéré...")
    df = pd.read_csv(results_path)
    df["date"] = pd.to_datetime(df["date"])
    history, elo = compute_weighted_elo(df)
    print("✔️ Elo pondéré recalculé.")

    # -------------------------------
    # 2. Probabilités initiales
    # -------------------------------
    print("\n📌 Étape 2/5 : Calcul des probabilités...")
    preds, final_elo, _ = predict_next_can(
        qualified_path=qualified_path,
        results_path=results_path
    )
    print(preds.head())

    # -------------------------------
    # 3. Simulation Monte Carlo
    # -------------------------------
    print("\n📌 Étape 3/5 : Simulation Monte Carlo...")
    mc = monte_carlo_simulation(
        n_sims=5000,
        results_path=results_path,
        qualified_path=qualified_path
    )
    print(mc.head())

    # -------------------------------
    # 4. Graphiques
    # -------------------------------
    print("\n📌 Étape 4/5 : Génération des graphiques...")
    generate_all_plots(
        n_sims=3000,
        results_path=results_path,
        qualified_path=qualified_path
    )
    print("✔️ Graphiques générés dans /dashboards/.")

    # -------------------------------
    # 5. Rapport complet
    # -------------------------------
    print("\n📌 Étape 5/5 : Rapport Markdown...")
    report_path = os.path.join(REPORT_DIR, "can_prediction_report.md")
    generate_markdown_report(
        output_path=report_path,
        results_path=results_path,
        qualified_path=qualified_path,
        n_sims=3000
    )
    print(f"✔️ Rapport généré : {report_path}")

    print("\n🎉 Pipeline terminée avec succès !")


if __name__ == "__main__":
    run_pipeline()
