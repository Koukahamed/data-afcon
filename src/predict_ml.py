import joblib
import numpy as np
import pandas as pd

from src.ml_features import build_ml_dataset, encode_tournament, compute_pre_match_elo, compute_team_form


# =======================================================
#  Charger les modèles (XGBoost > RF > LogReg)
# =======================================================

def load_best_model(models_dir="../models"):
    """Charge le meilleur modèle disponible : XGB > RF > LogReg."""

    try:
        model = joblib.load(f"{models_dir}/model_xgb.pkl")
        print("🔥 Modèle chargé : XGBoost")
        return model
    except:
        pass

    try:
        model = joblib.load(f"{models_dir}/model_rf.pkl")
        print("🟢 Modèle chargé : Random Forest")
        return model
    except:
        pass

    try:
        model = joblib.load(f"{models_dir}/model_logreg.pkl")
        print("🔵 Modèle chargé : Logistic Regression")
        return model
    except:
        pass

    raise FileNotFoundError("❌ Aucun modèle ML trouvé dans /models/")


# =======================================================
#  Recalculer les features pré-match pour une paire d’équipes
# =======================================================

def build_single_match_features(teamA, teamB, results_path="../data/results.csv"):
    """Construit les features du modèle pour prédire A vs B."""

    df = pd.read_csv(results_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # Recalcul Elo + forme sur tout l’historique
    df = compute_pre_match_elo(df)
    df = compute_team_form(df)

    # Dernière ligne = dernier état connu des équipes
    last = df.iloc[-1]

    # Récup Elo
    eloA = df[df["home_team"] == teamA]["elo_home"].iloc[-1] if teamA in df["home_team"].values else 1500
    eloB = df[df["home_team"] == teamB]["elo_home"].iloc[-1] if teamB in df["home_team"].values else 1500

    # Forme (moyenne des 5 derniers matchs)
    formA = df[df["home_team"] == teamA]["form_home"].iloc[-1] if teamA in df["home_team"].values else 1.0
    formB = df[df["home_team"] == teamB]["form_home"].iloc[-1] if teamB in df["home_team"].values else 1.0

    # Buts marqués / encaissés
    gfA = df[df["home_team"] == teamA]["goals_home_5"].iloc[-1] if teamA in df["home_team"].values else 1.0
    gfB = df[df["home_team"] == teamB]["goals_home_5"].iloc[-1] if teamB in df["home_team"].values else 1.0

    gaA = df[df["home_team"] == teamA]["concede_home_5"].iloc[-1] if teamA in df["home_team"].values else 1.0
    gaB = df[df["home_team"] == teamB]["concede_home_5"].iloc[-1] if teamB in df["home_team"].values else 1.0

    # Pas d’avantage domicile en CAN
    home_adv = 0

    # Type de tournoi (on simule CAN)
    tournament_code = encode_tournament("African Cup of Nations")

    features = pd.DataFrame([{
        "elo_home": eloA,
        "elo_away": eloB,
        "elo_diff": eloA - eloB,
        "form_home": formA,
        "form_away": formB,
        "goals_home_5": gfA,
        "goals_away_5": gfB,
        "concede_home_5": gaA,
        "concede_away_5": gaB,
        "home_advantage": home_adv,
        "tournament_code": tournament_code
    }])

    return features


# =======================================================
#  Fonction finale : prédire un match avec ML
# =======================================================

def predict_match_ml(teamA, teamB, models_dir="../models", results_path="../data/results.csv"):
    """Retourne les probas home/draw/away avec le modèle ML."""

    model = load_best_model(models_dir)
    features = build_single_match_features(teamA, teamB, results_path)

    probs = model.predict_proba(features)[0]

    return {
        "home_team": teamA,
        "away_team": teamB,
        "home_win": float(probs[0]),
        "draw": float(probs[1]),
        "away_win": float(probs[2])
    }


# =======================================================
#  Test en local
# =======================================================

if __name__ == "__main__":
    print(
        predict_match_ml("Senegal", "Morocco")
    )
