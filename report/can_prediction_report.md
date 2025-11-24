# 🔮 Rapport de Prédiction – CAN
**Date de génération :** 2025-11-24 17:53

## 🧠 Méthodologie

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
        
## 📊 Probabilités brutes issues du Elo pondéré
| team          |     elo |   probability_initial_estimate |
|:--------------|--------:|-------------------------------:|
| Senegal       | 1717.71 |                      0.0785508 |
| Morocco       | 1716.28 |                      0.0779921 |
| Algeria       | 1669.29 |                      0.0616601 |
| Ivory Coast   | 1665.45 |                      0.060489  |
| Egypt         | 1664.28 |                      0.0601344 |
| Nigeria       | 1650.42 |                      0.0561077 |
| Tunisia       | 1635.72 |                      0.0521337 |
| DR Congo      | 1629.4  |                      0.0505102 |
| South Africa  | 1615    |                      0.047003  |
| Mali          | 1611.68 |                      0.0462292 |
| Burkina Faso  | 1610.55 |                      0.045968  |
| Cape Verde    | 1601.31 |                      0.0438931 |
| Cameroon      | 1593.81 |                      0.0422771 |
| Angola        | 1551.88 |                      0.0342815 |
| Uganda        | 1529.66 |                      0.0306759 |
| Guinea        | 1528.4  |                      0.0304832 |
| Mozambique    | 1508.57 |                      0.0276065 |
| Gambia        | 1496.38 |                      0.0259741 |
| Libya         | 1487.92 |                      0.024898  |
| Comoros       | 1485.79 |                      0.0246347 |
| Zambia        | 1475.5  |                      0.023399  |
| Mauritania    | 1433.37 |                      0.0189547 |
| Guinea-Bissau | 1426.03 |                      0.0182716 |
| Tanzania      | 1421.61 |                      0.0178726 |

## 🎲 Probabilités finales de victoire (Monte Carlo)
| team          |   probability |
|:--------------|--------------:|
| Morocco       |    0.150333   |
| Senegal       |    0.145333   |
| Algeria       |    0.0896667  |
| Ivory Coast   |    0.0843333  |
| Egypt         |    0.0823333  |
| Nigeria       |    0.064      |
| Tunisia       |    0.0586667  |
| DR Congo      |    0.058      |
| South Africa  |    0.044      |
| Mali          |    0.044      |
| Burkina Faso  |    0.0403333  |
| Cameroon      |    0.034      |
| Cape Verde    |    0.029      |
| Angola        |    0.018      |
| Guinea        |    0.0143333  |
| Uganda        |    0.01       |
| Libya         |    0.009      |
| Mozambique    |    0.007      |
| Gambia        |    0.00633333 |
| Zambia        |    0.00433333 |
| Comoros       |    0.00333333 |
| Tanzania      |    0.00166667 |
| Mauritania    |    0.001      |
| Guinea-Bissau |    0.001      |

## 🏆 Visualisations principales

### 1. Probabilités de victoire
![](../dashboards/prob_win.png)

### 2. Distribution des champions
![](../dashboards/champion_distribution.png)

### 3. Courbe cumulative
![](../dashboards/cumulative_prob.png)

---
        ## 🧐 Interprétation automatique

Selon le modèle, **la probabilité que *Morocco* remporte la prochaine CAN est de 15.0%**.

Cela signifie que, dans **10 000 simulations**, *Morocco* a remporté le titre le plus souvent.

Les équipes suivantes apparaissent régulièrement en demi-finales et finales, ce qui confirme leur stabilité :
- Senegal  
- Algeria  
- Ivory Coast  

Les équipes avec un Elo élevé mais une variance plus forte en knockouts montrent souvent une dépendance au tirage ou un manque d'homogénéité dans les résultats.
        

---
## 📌 Synthèse 

- Le modèle combine rigueur statistique et réalisme footballistique  
- Les résultats sont cohérents avec les performances récentes  
- L’approche Monte Carlo capture les aléas du sport  
- Ce modèle est adapté pour des analyses comparatives, dashboards ou contenu web  
        