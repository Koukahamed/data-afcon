import numpy as np
import pandas as pd


# ============================================================
# 1. Déterminer le K-factor selon le type de match
# ============================================================
def match_k_factor(tournament):
    tournament = tournament.lower()

    # ======================================================
    # EXCLUSIONS COMPLÈTES — NE DOIVENT PAS COMPTER DU TOUT
    # ======================================================

    # CHAN (African Nations Championship)
    if "african nations championship" in tournament:
        return 0

    # COSAFA, WAFU, CECAFA, etc. → exclure complètement
    if "cosa" in tournament or "wafu" in tournament or "cecafa" in tournament:
        return 0

    # ======================================================
    # COMPÉTITIONS MAJEURES
    # ======================================================

    # Coupe du Monde — phase finale
    if "world cup" in tournament and "qualification" not in tournament:
        return 50

    # CAN — phase finale
    if "african cup of nations" in tournament and "qualification" not in tournament:
        return 40

    # Qualifications CAN & Mondial
    if "qualification" in tournament:
        return 25

    # Match amical
    if "friendly" in tournament:
        return 10

    # ======================================================
    # Autres compétitions (rare)
    # ======================================================
    return 15  # par défaut, impact léger


# ============================================================
# 2. Poids temporel – Exponential decay
# ============================================================
def time_weight(date, current_year=None):
    if current_year is None:
        current_year = pd.Timestamp.today().year

    year = pd.to_datetime(date).year
    age = current_year - year

    # fonction exponentielle : match vieux = moins important
    return np.exp(-age / 8)  # 8 ans = bon compromis football moderne


# ============================================================
# 3. Expected score (formule Elo classique)
# ============================================================
def expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


# ============================================================
# 4. Mise à jour Elo pondérée
# ============================================================
def update_elo_weighted(rating_a, rating_b, score_a, k_factor, time_factor):
    expected_a = expected_score(rating_a, rating_b)

    # poids final = K-factor * récence
    K = k_factor * time_factor

    new_a = rating_a + K * (score_a - expected_a)
    new_b = rating_b + K * ((1 - score_a) - (1 - expected_a))

    return new_a, new_b


# ============================================================
# 5. Calcul Elo pondéré
# ============================================================
def compute_weighted_elo(df, start_date="2015-01-01"):
    """
    Calcule un Elo pondéré sur :
    - type de match (K-factor)
    - récence (time-decay)
    - uniquement les matchs depuis la CAN 2015
    """

    df = df.copy()

    # On garde uniquement les matchs récents
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= pd.to_datetime(start_date)]

    df = df.sort_values("date")

    ratings = {}
    history = []

    for _, row in df.iterrows():
        team_a = row["home_team"]
        team_b = row["away_team"]
        score_a = row["home_score"]
        score_b = row["away_score"]

        # initialise avec Elo standard de base
        ratings.setdefault(team_a, 1500)
        ratings.setdefault(team_b, 1500)

        # déterminer résultat
        if score_a > score_b:
            result_a = 1
        elif score_a == score_b:
            result_a = 0.5
        else:
            result_a = 0

        # Type de match
        k_factor = match_k_factor(row["tournament"])

        # Poids temporel
        t_factor = time_weight(row["date"])

        # Mise à jour pondérée
        new_a, new_b = update_elo_weighted(
            ratings[team_a], ratings[team_b], result_a, k_factor, t_factor
        )

        ratings[team_a] = new_a
        ratings[team_b] = new_b

        # Historique
        history.append(
            {
                "date": row["date"],
                "home_team": team_a,
                "away_team": team_b,
                "home_elo": new_a,
                "away_elo": new_b,
                "k_factor": k_factor,
                "time_factor": round(float(t_factor), 4),
            }
        )

    return pd.DataFrame(history), ratings
