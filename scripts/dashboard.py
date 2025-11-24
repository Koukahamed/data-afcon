import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from elo_model import calculate_elo, get_latest_ratings

# Configuration de la page
st.set_page_config(layout="wide")
sns.set_style("whitegrid")
st.title("📊 Dashboard d'Analyse de la CAN")

# Charger les données
@st.cache_data
def load_data():
    df_results = pd.read_csv("data/afcon_results.csv", parse_dates=["date"])
    return df_results

# Charger les données
try:
    df_results = load_data()
    st.sidebar.success("Données chargées avec succès !")
except Exception as e:
    st.sidebar.error(f"Erreur de chargement : {e}")
    st.stop()

# Filtres
year_range = st.sidebar.slider(
    "Période",
    min_value=int(df_results["date"].dt.year.min()),
    max_value=int(df_results["date"].dt.year.max()),
    value=(2000, 2023)
)
team_filter = st.sidebar.multiselect(
    "Filtrer par équipe(s)",
    options=sorted(df_results["home_team"].unique()),
    default=["Maroc", "Égypte", "Sénégal"]
)

# Filtrer les données
df_filtered = df_results[
    (df_results["date"].dt.year >= year_range[0]) &
    (df_results["date"].dt.year <= year_range[1]) &
    ((df_results["home_team"].isin(team_filter)) | (df_results["away_team"].isin(team_filter)))
]

# 1. Calcul des ratings Elo
st.header("🏆 Ratings Elo des Équipes")
elo_df, ratings = calculate_elo(df_filtered)
latest_ratings = get_latest_ratings(elo_df)

# Afficher les tops équipes
st.subheader("Top 10 des Équipes (Ratings Elo)")
fig, ax = plt.subplots(figsize=(10, 6))
latest_ratings.sort_values(ascending=False).head(10).plot(
    kind="bar", ax=ax, color=sns.color_palette("viridis", 10)
)
ax.set_ylabel("Rating Elo")
ax.set_xlabel("Équipe")
st.pyplot(fig)

# 2. Évolution des ratings pour une équipe
st.header("📈 Évolution des Ratings")
selected_team = st.selectbox("Sélectionner une équipe", latest_ratings.index)
team_history = elo_df[
    (elo_df["home_team"] == selected_team) | (elo_df["away_team"] == selected_team)
].copy()
team_history["team"] = np.where(
    team_history["home_team"] == selected_team,
    "home",
    "away"
)
team_history["rating"] = team_history.apply(
    lambda x: x["home_rating_after"] if x["team"] == "home" else x["away_rating_after"],
    axis=1
)

fig, ax = plt.subplots(figsize=(12, 6))
sns.lineplot(
    data=team_history,
    x="date",
    y="rating",
    hue="team",
    ax=ax,
    palette={"home": "blue", "away": "red"}
)
ax.set_title(f"Évolution du rating Elo pour {selected_team}")
ax.set_ylabel("Rating Elo")
ax.set_xlabel("Date")
st.pyplot(fig)

# 3. Statistiques des matchs
st.header("📊 Statistiques des Matchs")
st.dataframe(
    df_filtered[
        ["date", "home_team", "away_team", "home_score", "away_score"]
    ].sort_values("date", ascending=False).head(10),
    hide_index=True
)

# 4. Répartition des résultats
st.header("🎯 Répartition des Résultats")
df_filtered["result"] = np.where(
    df_filtered["home_score"] > df_filtered["away_score"], "Victoire à domicile",
    np.where(
        df_filtered["home_score"] < df_filtered["away_score"], "Victoire à l'extérieur",
        "Match nul"
    )
)
fig, ax = plt.subplots(figsize=(8, 5))
df_filtered["result"].value_counts().plot(
    kind="pie", ax=ax, autopct="%1.1f%%", colors=["green", "red", "gray"]
)
ax.set_ylabel("")
st.pyplot(fig)

# 5. Afficher les données brutes
if st.checkbox("Afficher les données brutes"):
    st.subheader("Données Brutes")
    st.dataframe(df_filtered)
    st.subheader("Historique des Ratings Elo")
    st.dataframe(elo_df.sort_values("date", ascending=False).head(20))
