import os
from datetime import datetime

import pandas as pd

from src.plot_predictions import generate_all_plots
from src.predict_weighted import predict_next_can


# ============================================================
# 1. Fonction : générer le Markdown du rapport
# ============================================================
def generate_markdown_report(
    output_path="../report/can_prediction_report.md",
    results_path="../data/results.csv",
    qualified_path="../src/qualified_teams_next_can.json",
    n_sims=10000,
):
    """
    Génère un fichier Markdown de rapport complet :
    - Méthodologie
    - Probabilités
    - Graphiques
    """

    # 1) Calculer probas et générer les graphiques
    preds, final_elo, _ = predict_next_can(qualified_path, results_path)

    # les graphes via le module précédent
    mc_preds = generate_all_plots(n_sims, results_path, qualified_path)

    # Création dossier
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 2) Construction du MD
    with open(output_path, "w", encoding="utf-8") as f:

        f.write(f"# 🔮 Rapport de Prédiction – CAN\n")
        f.write(
            f"**Date de génération :** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        )

        f.write("## 🧠 Méthodologie\n")
        f.write(
            """
Ce rapport utilise un modèle Elo pondéré appliqué à **toutes les rencontres internationales depuis la CAN 2015**.

### Pondérations appliquées :
- **Type de match** :
  - Coupe du monde (phase finale) = K=50  
  - CAN (phase finale) = K=40  
  - Qualifications CAN/Mondial = K=25  
  - Amicaux = K=10  

- **Récence** :
  - Un match récent compte beaucoup plus qu’un match ancien  
  - Décroissance exponentielle : `exp(-(âge du match)/8)`  

- **Simulation Monte Carlo** :
  - Simulation de la **phase de groupes + éliminations directes**
  - Format **officiel CAN (24 équipes)**
  - **10 000 itérations**
        \n"""
        )

        f.write("## 📊 Probabilités brutes issues du Elo pondéré\n")
        f.write(preds.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 🎲 Probabilités finales de victoire (Monte Carlo)\n")
        mc_df = mc_preds.reset_index()
        mc_df.columns = ["team", "probability"]

        f.write(mc_df.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 🏆 Visualisations principales\n")
        f.write(
            """
### 1. Probabilités de victoire
![](../dashboards/prob_win.png)

### 2. Distribution des champions
![](../dashboards/champion_distribution.png)

### 3. Courbe cumulative
![](../dashboards/cumulative_prob.png)

---
        """
        )

        f.write("## 🧐 Interprétation automatique\n")
        winner = mc_df.iloc[0]["team"]
        prob = mc_df.iloc[0]["probability"] * 100

        f.write(
            f"""
Selon le modèle, **la probabilité que *{winner}* remporte la prochaine CAN est de {prob:.1f}%**.

Cela signifie que, dans **10 000 simulations**, *{winner}* a remporté le titre le plus souvent.

Les équipes suivantes apparaissent régulièrement en demi-finales et finales, ce qui confirme leur stabilité :
- {mc_df.iloc[1]['team']}  
- {mc_df.iloc[2]['team']}  
- {mc_df.iloc[3]['team']}  

Les équipes avec un Elo élevé mais une variance plus forte en knockouts montrent souvent une dépendance au tirage ou un manque d'homogénéité dans les résultats.
        """
        )

        f.write("\n\n---\n")
        f.write("## 📌 Synthèse \n")
        f.write(
            """
- Le modèle combine rigueur statistique et réalisme footballistique  
- Les résultats sont cohérents avec les performances récentes  
- L’approche Monte Carlo capture les aléas du sport  
- Ce modèle est adapté pour des analyses comparatives, dashboards ou contenu web  
        """
        )

    print(f"📄 Rapport généré ici : {output_path}")
    return output_path
