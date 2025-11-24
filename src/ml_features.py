import pandas as pd
import numpy as np
from tqdm import tqdm


# ===============================================================
# 1) Encodage du type de compétition (plus il est élevé, plus c’est compétitif)
# ===============================================================

def encode_tournament(tournament):
    t = tournament.lower()

    if "world cup" in t and "qualification" not in t:
        return 5  # Coupe du Monde
    if "african cup of nations" in t and "qualification" not in t:
        return 4  # CAN (phase finale)
    if "qualification" in t:
        return 3  # Eliminatoires
    if "confederations cup" in t:
        return 3
    if "friendly" in t:
        return 1  # Amical
    return 2  # Autres tournois régionaux


# ===============================================================
# 2) Construire l’Elo pré-match pour chaque match
# ===============================================================

def compute_pre_match_elo(df, base_elo=1500):
    elo_ratings = {}

    pre_elo_A = []
    pre_elo_B = []

    for _, row in df.iterrows():
        A = row["home_team"]
        B = row["away_team"]

        elo_A = elo_ratings.get(A, base_elo)
        elo_B = elo_ratings.get(B, base_elo)

        pre_elo_A.append(elo_A)
        pre_elo_B.append(elo_B)

        # Mise à jour Elo après match
        score_A = row["home_score"]
        score_B = row["away_score"]

        if score_A > score_B:
            Sa = 1
        elif score_A == score_B:
            Sa = 0.5
        else:
            Sa = 0

        Sb = 1 - Sa

        k = 30  # K factor simple
        Ea = 1 / (1 + 10 ** ((elo_B - elo_A) / 400))
        Eb = 1 - Ea

        new_A = elo_A + k * (Sa - Ea)
        new_B = elo_B + k * (Sb - Eb)

        elo_ratings[A] = new_A
        elo_ratings[B] = new_B

    df["elo_home"] = pre_elo_A
    df["elo_away"] = pre_elo_B
    df["elo_diff"] = df["elo_home"] - df["elo_away"]

    return df


# ===============================================================
# 3) Calcul de la forme sur 5 matchs glissants
# ===============================================================

def compute_team_form(df):
    df_form = df.copy()

    # Historique des matchs par équipe
    form_data = {}

    forms_A, forms_B = [], []
    goalsA_5, goalsB_5 = [], []
    concedeA_5, concedeB_5 = [], []

    for _, row in df_form.iterrows():
        A = row["home_team"]
        B = row["away_team"]

        # Init historiques si inconnus
        if A not in form_data:
            form_data[A] = {"goals_for": [], "goals_against": [], "points": []}
        if B not in form_data:
            form_data[B] = {"goals_for": [], "goals_against": [], "points": []}

        # Forme glissante
        formA = np.mean(form_data[A]["points"][-5:]) if len(form_data[A]["points"]) > 0 else 1.0
        formB = np.mean(form_data[B]["points"][-5:]) if len(form_data[B]["points"]) > 0 else 1.0

        # Buts sur 5 matchs
        goalsA = np.mean(form_data[A]["goals_for"][-5:]) if len(form_data[A]["goals_for"]) > 0 else 1.0
        goalsB = np.mean(form_data[B]["goals_for"][-5:]) if len(form_data[B]["goals_for"]) > 0 else 1.0

        concedeA = np.mean(form_data[A]["goals_against"][-5:]) if len(form_data[A]["goals_against"]) > 0 else 1.0
        concedeB = np.mean(form_data[B]["goals_against"][-5:]) if len(form_data[B]["goals_against"]) > 0 else 1.0

        forms_A.append(formA)
        forms_B.append(formB)
        goalsA_5.append(goalsA)
        goalsB_5.append(goalsB)
        concedeA_5.append(concedeA)
        concedeB_5.append(concedeB)

        # Mettre à jour après match
        scoreA = row["home_score"]
        scoreB = row["away_score"]

        if scoreA > scoreB:
            pA = 3
            pB = 0
        elif scoreA == scoreB:
            pA = pB = 1
        else:
            pA = 0
            pB = 3

        form_data[A]["points"].append(pA)
        form_data[B]["points"].append(pB)

        form_data[A]["goals_for"].append(scoreA)
        form_data[A]["goals_against"].append(scoreB)

        form_data[B]["goals_for"].append(scoreB)
        form_data[B]["goals_against"].append(scoreA)

    df_form["form_home"] = forms_A
    df_form["form_away"] = forms_B
    df_form["goals_home_5"] = goalsA_5
    df_form["goals_away_5"] = goalsB_5
    df_form["concede_home_5"] = concedeA_5
    df_form["concede_away_5"] = concedeB_5

    return df_form


# ===============================================================
# 4) Construire le dataset ML final
# ===============================================================

def build_ml_dataset(path="../data/results.csv"):
    print("📊 Chargement du dataset...")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    print("⚙️ Calcul Elo pré-match...")
    df = compute_pre_match_elo(df)

    print("🔥 Calcul forme (5 derniers matchs)...")
    df = compute_team_form(df)

    print("🏟️ Encodage home advantage...")
    df["home_advantage"] = (~df["neutral"]).astype(int)

    print("🏆 Encodage type de tournoi...")
    df["tournament_code"] = df["tournament"].apply(encode_tournament)

    print("🎯 Construction label ML...")
    df["label"] = df.apply(
        lambda r: 0 if r["home_score"] > r["away_score"] else
                  1 if r["home_score"] == r["away_score"] else
                  2,
        axis=1
    )

    print("📦 Sélection features ML...")
    features = [
        "elo_home", "elo_away", "elo_diff",
        "form_home", "form_away",
        "goals_home_5", "goals_away_5",
        "concede_home_5", "concede_away_5",
        "home_advantage",
        "tournament_code"
    ]

    X = df[features]
    y = df["label"]

    print("✅ Dataset ML prêt :", X.shape, "features")

    return X, y, df
