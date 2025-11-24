import pandas as pd
import numpy as np
from tqdm import tqdm

# Constantes pour le modèle Elo
K_FACTOR = 30  # Facteur d'ajustement
HOME_ADVANTAGE = 100  # Avantage à domicile

# Ratings Elo initiaux
INITIAL_RATINGS = {
    "Senegal": 1717.71,
    "Morocco": 1716.28,
    "Algeria": 1669.29,
    "Ivory Coast": 1665.45,
    "Egypt": 1664.28,
    "Nigeria": 1650.42,
    "Tunisia": 1635.72,
    "DR Congo": 1629.40,
    "South Africa": 1615.00,
    "Mali": 1611.68,
    "Burkina Faso": 1610.55,
    "Cameroon": 1593.81,
    "Angola": 1551.88,
    "Uganda": 1529.66,
    "Mozambique": 1508.57,
    "Comoros": 1485.79,
    "Zambia": 1475.50,
    "Benin": 1410.00,
    "Botswana": 1400.00,
    "Sudan": 1390.00,
    "Equatorial Guinea": 1380.00,
    "Tanzania": 1420.00,
    "Gabon": 1450.00
}

def initialize_elo_ratings(df=None, initial_rating=1500):
    """Initialise les ratings Elo pour chaque équipe."""
    if df is not None and not df.empty:
        teams = pd.concat([df["home_team"], df["away_team"]]).unique()
    else:
        teams = INITIAL_RATINGS.keys()  # Utiliser les équipes définies dans INITIAL_RATINGS

    ratings = {}
    for team in teams:
        ratings[team] = INITIAL_RATINGS.get(team, initial_rating)
    return ratings


def calculate_elo(df, initial_rating=1500):
    """
    Calcule les ratings Elo pour chaque équipe après chaque match.
    Retourne :
    - elo_history : DataFrame avec l'historique des ratings.
    - ratings : Dictionnaire des derniers ratings.
    """
    ratings = initialize_elo_ratings(df)
    elo_history = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        home, away = row["home_team"], row["away_team"]
        home_score, away_score = row["home_score"], row["away_score"]

        # Ratings avant le match
        home_rating = ratings.get(home, initial_rating)
        away_rating = ratings.get(away, initial_rating)

        # Probabilités de victoire
        expected_home = 1 / (1 + 10 ** ((away_rating - home_rating) / 400))
        expected_away = 1 - expected_home

        # Mise à jour des ratings
        if home_score > away_score:  # Victoire à domicile
            ratings[home] = home_rating + K_FACTOR * (1 - expected_home)
            ratings[away] = away_rating + K_FACTOR * (0 - expected_away)
        elif home_score < away_score:  # Victoire à l'extérieur
            ratings[home] = home_rating + K_FACTOR * (0 - expected_home)
            ratings[away] = away_rating + K_FACTOR * (1 - expected_away)
        else:  # Match nul
            ratings[home] = home_rating + K_FACTOR * (0.5 - expected_home)
            ratings[away] = away_rating + K_FACTOR * (0.5 - expected_away)

        # Sauvegarder l'historique
        elo_history.append({
            "date": row["date"],
            "home_team": home,
            "away_team": away,
            "home_rating_before": home_rating,
            "away_rating_before": away_rating,
            "home_rating_after": ratings[home],
            "away_rating_after": ratings[away]
        })

    return pd.DataFrame(elo_history), ratings

def get_latest_ratings(elo_df):
    """
    Retourne les derniers ratings Elo pour chaque équipe sous forme de Series.
    """
    home_ratings = elo_df[["home_team", "home_rating_after"]].rename(
        columns={"home_team": "team", "home_rating_after": "rating"}
    )
    away_ratings = elo_df[["away_team", "away_rating_after"]].rename(
        columns={"away_team": "team", "away_rating_after": "rating"}
    )
    all_ratings = pd.concat([home_ratings, away_ratings])
    latest_ratings = all_ratings.sort_values("date").groupby("team").last()
    return latest_ratings["rating"]

# Test unitaire
if __name__ == "__main__":
    test_data = pd.DataFrame({
        "date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
        "home_team": ["Morocco", "Egypt"],
        "away_team": ["Egypt", "Morocco"],
        "home_score": [2, 1],
        "away_score": [1, 0]
    })
    elo_df, ratings = calculate_elo(test_data)
    print("Historique des ratings :")
    print(elo_df)
    print("\nDerniers ratings :")
    print(get_latest_ratings(elo_df))
