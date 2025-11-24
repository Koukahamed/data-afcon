import os
from datetime import datetime
import pandas as pd

# ============================================================
# FONCTION DE GENERATION DU RAPPORT ML/ELO/POISSON
# ============================================================

def generate_markdown_report(
    output_path="../report/can_prediction_report.md",
    results_path="../data/results.csv",
    qualified_path="../src/qualified_teams_next_can.json",
    preds_softmax=None,
    preds_mc=None,
    elo_full=None,
    elo_filtered=None,
    n_sims=10000,
    use_poisson=False,
    use_ml=False
):
    """
    Génère un rapport Markdown complet :
    - Elo pondéré
    - Softmax Elo
    - Monte Carlo (Elo ou Poisson ou ML)
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:

        # ---------------------------------------------------------------
        # HEADER
        # ---------------------------------------------------------------
        f.write(f"# 🔮 Rapport Prédictif CAN – Version 3.0.0\n")
        f.write(f"**Date :** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")

        # ---------------------------------------------------------------
        # METHODOLOGIE
        # ---------------------------------------------------------------
        f.write("## 🧠 Méthodologie\n")
        f.write(
            """
Ce modèle combine **3 approches prédictives** :

### 1️⃣ Elo pondéré  
Utilisé pour mesurer la force globale des équipes en tenant compte :
- récence des matchs  
- importance de la compétition  
- marge de victoire  

### 2️⃣ Simulation Monte Carlo  
- Simulation de **10 000 tournois**
- Knockout complet (huitièmes, quarts, demies, finale)
- Modélisation des aléas du football

### 3️⃣ (Optionnel) Modèle Machine Learning  
- XGBoost (meilleur modèle)
- Random Forest
- Logistic Regression (baseline)
- Features utilisées :
  - Elo pré-match
  - Forme (5 derniers matchs)
  - Buts marqués / encaissés glissants
  - Type de tournoi
  - Avantage domicile
  - Différence d’Elo

---
"""
        )

        # ---------------------------------------------------------------
        # SECTION 1 : ELO PONDÉRÉ (TABLEAU)
        # ---------------------------------------------------------------
        f.write("## 📈 Classement Elo pondéré (équipes qualifiées)\n")

        df_elo = pd.DataFrame({
            "team": list(elo_filtered.keys()),
            "elo": [elo_filtered[t] for t in elo_filtered]
        }).sort_values("elo", ascending=False)

        f.write(df_elo.to_markdown(index=False))
        f.write("\n\n")

        # ---------------------------------------------------------------
        # SECTION 2 : Probabilités initiales via Softmax Elo
        # ---------------------------------------------------------------
        f.write("## 🎯 Probabilités initiales via Softmax Elo\n")
        f.write(preds_softmax.to_markdown(index=False))
        f.write("\n\n")

        # ---------------------------------------------------------------
        # SECTION 3 : Simulation Monte Carlo finale
        # ---------------------------------------------------------------
        if use_ml:
            f.write("## 🤖 Simulation Monte Carlo – Modèle Machine Learning\n")
        elif use_poisson:
            f.write("## ⚽ Simulation Monte Carlo – Modèle Poisson (scores réalistes)\n")
        else:
            f.write("## 🎲 Simulation Monte Carlo – Elo pondéré\n")

        df_mc = pd.DataFrame({
            "team": preds_mc.index,
            "probability": preds_mc.values
        })

        f.write(df_mc.to_markdown(index=False))
        f.write("\n\n")

        # ---------------------------------------------------------------
        # SECTION 4 : Interprétation automatique
        # ---------------------------------------------------------------
        best = df_mc.iloc[0]
        f.write("## 🧐 Interprétation automatique\n")
        f.write(
            f"""
Selon les simulations réalisées (**{n_sims:,} itérations**),  
➡️ **{best['team']}** ressort comme **favori à {best['probability']*100:.2f}%**.

Les autres équipes très performantes :
- {df_mc.iloc[1]['team']}
- {df_mc.iloc[2]['team']}
- {df_mc.iloc[3]['team']}

---
"""
        )

        # ---------------------------------------------------------------
        # SECTION 5 : VISUALISATIONS
        # ---------------------------------------------------------------
        f.write("## 📊 Visualisations\n")
        f.write(
            """
### 1. Probabilité de victoire du tournoi
![](../dashboards/prob_win.png)

### 2. Distribution des vainqueurs simulés
![](../dashboards/distribution.png)

### 3. Top 5 favoris
![](../dashboards/top5.png)

---
"""
        )

        # ---------------------------------------------------------------
        # SECTION 6 : Conclusion
        # ---------------------------------------------------------------
        f.write("## 🏁 Conclusion\n")
        f.write(
            """
- L’Elo pondéré fournit une mesure fiable de la force réelle des équipes  
- Le Monte Carlo capture l’incertitude inhérente au football  
- Le modèle ML (si activé) permet une prédiction plus fine match par match  
- Ce rapport donne une estimation robuste et réaliste du prochain vainqueur  

"""
        )

    print(f"📄 Rapport généré : {output_path}")
    return output_path
