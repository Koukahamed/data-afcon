# Import des bibliothèques nécessaires
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Configuration des graphiques
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# 1. Chargement des données
def load_data(results_path, goalscorers_path=None):
    """Charge et nettoie les datasets."""
    df_results = pd.read_csv(results_path, parse_dates=["date"])
    df_results["neutral"] = df_results["neutral"].fillna(False)
    df_results["year"] = df_results["date"].dt.year

    # Filtrer uniquement les matchs de la CAN (exclure les qualifications si besoin)
    df_afcon = df_results[df_results["tournament"].str.contains("African Cup of Nations", na=False)].copy()

    if goalscorers_path:
        df_goals = pd.read_csv(goalscorers_path, parse_dates=["date"])
        return df_afcon, df_goals
    return df_afcon

# 2. Fonctions de filtrage et préparation
def filter_team_matches(df, team_name):
    """Filtre les matchs d'une équipe spécifique."""
    return df[(df["home_team"] == team_name) | (df["away_team"] == team_name)].copy()

def add_result_columns(df, team_name):
    """Ajoute des colonnes pour la différence de score et le résultat."""
    df = df.copy()
    df["score_diff"] = np.where(df["home_team"] == team_name,
                               df["home_score"] - df["away_score"],
                               df["away_score"] - df["home_score"])
    df["result"] = np.where(df["score_diff"] > 0, "Win",
                           np.where(df["score_diff"] < 0, "Loss", "Draw"))
    df["venue"] = np.where(df["home_team"] == team_name, "Home",
                          np.where(df["away_team"] == team_name, "Away", "Neutral"))
    df["opponent"] = np.where(df["home_team"] == team_name, df["away_team"], df["home_team"])
    return df

# 3. Visualisations
def plot_score_difference_over_time(df, team_name):
    """Trace l'évolution de la différence de score dans le temps."""
    plt.figure(figsize=(14, 7))
    sns.lineplot(data=df, x="date", y="score_diff", marker="o", color="blue")
    plt.axhline(0, color="red", linestyle="--", linewidth=0.7)
    plt.title(f"Différence de score pour {team_name} en CAN (1957–présent)")
    plt.xlabel("Année")
    plt.ylabel("Différence de score (positif = victoire)")
    plt.grid(True)
    plt.show()

def plot_winrate_by_decade(df, team_name):
    """Trace le taux de victoire par décennie."""
    df["decade"] = (df["year"] // 10) * 10
    winrate = df.groupby("decade")["result"].value_counts(normalize=True).unstack().fillna(0) * 100

    plt.figure(figsize=(14, 7))
    winrate[["Win", "Draw", "Loss"]].plot(kind="bar", stacked=True, color=["green", "gray", "red"])
    plt.title(f"Taux de victoire/défaite/nul pour {team_name} par décennie")
    plt.ylabel("Pourcentage (%)")
    plt.xlabel("Décennie")
    plt.xticks(rotation=45)
    plt.legend(title="Résultat")
    plt.show()

def plot_result_distribution(df, team_name):
    """Trace la répartition des résultats (victoires/défaites/nuls)."""
    plt.figure(figsize=(8, 8))
    df["result"].value_counts().plot.pie(autopct="%1.1f%%", colors=["green", "gray", "red"])
    plt.title(f"Répartition des résultats pour {team_name} en CAN")
    plt.ylabel("")
    plt.show()

def plot_home_away_performance(df, team_name):
    """Trace la performance selon le lieu (domicile/extérieur/neutre)."""
    venue_stats = df.groupby("venue")["result"].value_counts(normalize=True).unstack() * 100

    plt.figure(figsize=(12, 6))
    venue_stats.plot(kind="bar", stacked=True, color=["green", "gray", "red"])
    plt.title(f"Performance de {team_name} selon le lieu du match")
    plt.ylabel("Pourcentage (%)")
    plt.xlabel("Lieu")
    plt.xticks(rotation=0)
    plt.legend(title="Résultat")
    plt.show()

def get_top_opponents(df, team_name, result_type="Loss"):
    """Affiche les adversaires les plus fréquents pour un type de résultat."""
    top_opponents = df[df["result"] == result_type]["opponent"].value_counts().head(5)
    print(f"Top 5 adversaires avec le plus de {result_type}s pour {team_name} :\n{top_opponents}")

# 4. Analyse des buteurs (si le dataset est disponible)
def analyze_top_scorers(df_goals, df_team_matches, team_name):
    """Analyse les buteurs pour une équipe."""
    # Filtrer les buts marqués par l'équipe
    team_goals = df_goals[
        ((df_goals["home_team"] == team_name) | (df_goals["away_team"] == team_name)) &
        (df_goals["scorer"].notna())
    ].copy()

    # Fusionner avec les matchs de l'équipe pour s'assurer que ce sont des matchs CAN
    team_goals = team_goals.merge(
        df_team_matches[["date", "home_team", "away_team"]],
        on=["date", "home_team", "away_team"],
        how="inner"
    )

    top_scorers = team_goals["scorer"].value_counts().head(10)
    print(f"Top 10 buteurs pour {team_name} en CAN :\n{top_scorers}")

    # Tracer les top buteurs
    plt.figure(figsize=(12, 6))
    top_scorers.plot(kind="bar", color="skyblue")
    plt.title(f"Top 10 buteurs pour {team_name} en CAN")
    plt.ylabel("Nombre de buts")
    plt.xlabel("Joueur")
    plt.xticks(rotation=45)
    plt.show()

# 5. Exécution de l'analyse
if __name__ == "__main__":
    # Chemins vers les fichiers (à adapter)
    RESULTS_PATH = "data/afcon_results.csv"

    GOALSCORERS_PATH = "data/afcon_goalscorers.csv"  # Optionnel

    # Charger les données
    df_afcon, df_goals = load_data(RESULTS_PATH, GOALSCORERS_PATH)

    # Paramètres
    TEAM_NAME = "Ivory Coast"  # Remplace par l'équipe de ton choix

    # Filtrer et préparer les données
    team_matches = filter_team_matches(df_afcon, TEAM_NAME)
    team_matches = add_result_columns(team_matches, TEAM_NAME)

    # Afficher des infos de base
    print(f"Nombre total de matchs de {TEAM_NAME} en CAN : {len(team_matches)}")
    print("\nRépartition des résultats :")
    print(team_matches["result"].value_counts())

    # Générer les visualisations
    plot_score_difference_over_time(team_matches, TEAM_NAME)
    plot_winrate_by_decade(team_matches, TEAM_NAME)
    plot_result_distribution(team_matches, TEAM_NAME)
    plot_home_away_performance(team_matches, TEAM_NAME)
    get_top_opponents(team_matches, TEAM_NAME, "Loss")
    get_top_opponents(team_matches, TEAM_NAME, "Win")

    # Analyse des buteurs (si le dataset est disponible)
    if GOALSCORERS_PATH:
        analyze_top_scorers(df_goals, team_matches, TEAM_NAME)


# Ajoute cette fonction à analysis.py
def plot_goals_by_minute(df_goals, team_name):
    """Trace la répartition des buts par minute."""
    team_goals = df_goals[
        ((df_goals["home_team"] == team_name) | (df_goals["away_team"] == team_name)) &
        (df_goals["minute"].notna())
    ]

    plt.figure(figsize=(12, 6))
    sns.histplot(data=team_goals, x="minute", bins=20, kde=True, color="orange")
    plt.title(f"Répartition des buts par minute pour {team_name}")
    plt.xlabel("Minute")
    plt.ylabel("Nombre de buts")
    plt.show()

# Appelle cette fonction dans __main__ si le dataset le permet
if "minute" in df_goals.columns:
    plot_goals_by_minute(df_goals, TEAM_NAME)
