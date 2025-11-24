import pandas as pd


def filter_afcon(df):
    """
    Retourne uniquement les matchs de la CAN.
    df : DataFrame results.csv après nettoyage
    """
    return df[
        df["tournament"].str.contains("African Cup of Nations", case=False, na=False)
    ].copy()


def filter_team(df, team):
    """
    Filtre tous les matchs d'une équipe (home ou away).
    """
    return df[(df["home_team"] == team) | (df["away_team"] == team)].copy()


def filter_period(df, start_year=None, end_year=None):
    """
    Filtre entre deux années.
    Exemple : filter_period(df, 2000, 2020)
    """
    df = df.copy()
    df["year"] = df["date"].dt.year

    if start_year:
        df = df[df["year"] >= start_year]
    if end_year:
        df = df[df["year"] <= end_year]

    return df


def filter_decade(df, decade):
    """
    Filtre une décennie (ex : 1990 → années 1990 à 1999).
    """
    df = df.copy()
    df["year"] = df["date"].dt.year
    return df[(df["year"] >= decade) & (df["year"] < decade + 10)]


def filter_goals_afcon(goals_df, afcon_df):
    """
    Retourne uniquement les buteurs des matchs CAN
    (intersection dates + équipes).
    """
    return goals_df.merge(
        afcon_df[["date", "home_team", "away_team"]],
        on=["date", "home_team", "away_team"],
        how="inner",
    )
