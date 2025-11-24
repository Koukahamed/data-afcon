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
# IMPORTS – Version v1.0.0
# =====================================================
from elo_weighted import compute_weighted_elo
from predict_weighted import predict_next_can
from simulation_model import monte_carlo_simulation
from plot_predictions import generate_all_plots
from generate_report import generate_markdown_report

# =====================================================
# Nouveaux imports optionnels → Poisson et ML
# Ils sont chargés seulement si nécessaire (IMPORT SÛR)
# =====================================================
try:
    from simulation_poisson import monte_carlo_poisson
except:
    monte_carlo_poisson = None

try:
    from simulation_ml import monte_carlo_ml
except:
    monte_carlo_ml = None


# =====================================================
# CONFIGURATION DU PIPELINE
# =====================================================

USE_ELO = False           # Mode Elo classique
USE_POISSON = False      # Mode Poisson (scores simulés)
USE_ML = True           # Mode Machine Learning (XGBoost / RF / LogReg)
N_SIMULATIONS = 5000     # Monte Carlo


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
    print("✔️ Elo pondéré recalculé.\n")

    # -------------------------------
    # 2. Probabilités initiales
    # -------------------------------
    print("📌 Étape 2/5 : Probabilités initiales (Softmax Elo)...")
    preds, final_elo, _ = predict_next_can(
        qualified_path=qualified_path,
        results_path=results_path
    )
    print(preds.head(), "\n")

    # -------------------------------
    # 3. Simulation Monte Carlo
    # -------------------------------
    print("📌 Étape 3/5 : Simulation Monte Carlo...")

    if USE_ML and monte_carlo_ml is not None:
        print("➡️ Mode ML activé (XGBoost / RF / LogReg)")
        mc = monte_carlo_ml(
            n_sims=N_SIMULATIONS,
            qualified_path=qualified_path,
            results_path=results_path
        )

    elif USE_POISSON and monte_carlo_poisson is not None:
        print("➡️ Mode Poisson activé (simulation de scores)")
        elo_attack = {t: final_elo.get(t, 1500) + 30 for t in final_elo}
        elo_defense = {t: final_elo.get(t, 1500) - 30 for t in final_elo}
        mc = monte_carlo_poisson(
            n_sims=N_SIMULATIONS,
            qualified_path=qualified_path,
            elo_attack=elo_attack,
            elo_defense=elo_defense
        )

    else:
        print("➡️ Mode Elo classique")
        mc = monte_carlo_simulation(
            n_sims=N_SIMULATIONS,
            results_path=results_path,
            qualified_path=qualified_path,
        )

    print(mc.head(), "\n")

    # -------------------------------
    # 4. Graphiques
    # -------------------------------
    print("📌 Étape 4/5 : Graphiques...")
    generate_all_plots(
        n_sims=3000,
        results_path=results_path,
        qualified_path=qualified_path,
    )
    print("✔️ Graphiques générés dans /dashboards/.\n")

    # -------------------------------
    # 5. Rapport complet
    # -------------------------------
    print("📌 Étape 5/5 : Rapport Markdown...")

    report_path = os.path.join(REPORT_DIR, "can_prediction_report.md")
    generate_markdown_report(
        output_path=report_path,
        results_path=results_path,
        qualified_path=qualified_path,
        n_sims=3000,
        preds_softmax=preds,
        preds_mc=mc,
        elo_full=elo,
        elo_filtered=final_elo,
        use_poisson=USE_POISSON,
        use_ml=USE_ML,
    )

    print(f"✔️ Rapport généré : {report_path}")
    print("\n🎉 Pipeline terminée avec succès !")


if __name__ == "__main__":
    run_pipeline()
