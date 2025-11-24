import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_team_performance(df, team):
    """
    Plot the evolution of performance (score difference) of a team over time.
    df : DataFrame filtered for AFCON matches
    team : string, e.g. "Côte d'Ivoire"
    """

    df = df.copy()
    df = df[(df["home_team"] == team) | (df["away_team"] == team)]
    df = df.sort_values("date")

    # Compute score difference
    score_diff = []
    for _, row in df.iterrows():
        if row["home_team"] == team:
            diff = row["home_score"] - row["away_score"]
        else:
            diff = row["away_score"] - row["home_score"]
        score_diff.append(diff)

    df["score_diff"] = score_diff

    # Plot
    plt.figure(figsize=(15, 6))
    plt.plot(df["date"], df["score_diff"], marker="o", linestyle="-", alpha=0.8)

    plt.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.7)

    plt.title(f"Évolution des performances – {team} (CAN)", fontsize=16)
    plt.xlabel("Date")
    plt.ylabel("Différence de score")

    # Cleaner x-axis
    plt.xticks(df["date"][:: max(len(df) // 12, 1)], rotation=45, ha="right")

    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()


def winrate_by_decade(df, team):
    """
    Plot the win rate of a given team per decade in AFCON.
    """

    df = df.copy()
    df = df[(df["home_team"] == team) | (df["away_team"] == team)]
    df = df.sort_values("date")

    # Compute score difference
    score_diff = []
    for _, row in df.iterrows():
        if row["home_team"] == team:
            diff = row["home_score"] - row["away_score"]
        else:
            diff = row["away_score"] - row["home_score"]
        score_diff.append(diff)

    df["score_diff"] = score_diff

    # Compute decades
    df["decade"] = (df["date"].dt.year // 10) * 10

    decade_stats = df.groupby("decade")["score_diff"].apply(lambda s: (s > 0).mean())

    # Plot
    plt.figure(figsize=(12, 5))
    sns.barplot(x=decade_stats.index, y=decade_stats.values)

    plt.title(f"Winrate par décennie – {team}", fontsize=16)
    plt.xlabel("Décennie")
    plt.ylabel("Taux de victoire")
    plt.ylim(0, 1)
    plt.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.show()
