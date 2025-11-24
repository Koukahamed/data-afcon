# 🔮 Rapport Prédictif CAN – Version 3.0.0
**Date :** 2025-11-24 21:22

## 🧠 Méthodologie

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
## 📈 Classement Elo pondéré (équipes qualifiées)
| team          |     elo |
|:--------------|--------:|
| Senegal       | 1717.71 |
| Morocco       | 1716.28 |
| Algeria       | 1669.29 |
| Ivory Coast   | 1665.45 |
| Egypt         | 1664.28 |
| Nigeria       | 1650.42 |
| Tunisia       | 1635.72 |
| DR Congo      | 1629.4  |
| South Africa  | 1615    |
| Mali          | 1611.68 |
| Burkina Faso  | 1610.55 |
| Cape Verde    | 1601.31 |
| Cameroon      | 1593.81 |
| Angola        | 1551.88 |
| Uganda        | 1529.66 |
| Guinea        | 1528.4  |
| Mozambique    | 1508.57 |
| Gambia        | 1496.38 |
| Libya         | 1487.92 |
| Comoros       | 1485.79 |
| Zambia        | 1475.5  |
| Mauritania    | 1433.37 |
| Guinea-Bissau | 1426.03 |
| Tanzania      | 1421.61 |

## 🎯 Probabilités initiales via Softmax Elo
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

## 🤖 Simulation Monte Carlo – Modèle Machine Learning
| team          |   probability |
|:--------------|--------------:|
| Senegal       |        0.149  |
| Morocco       |        0.1436 |
| Algeria       |        0.0884 |
| Ivory Coast   |        0.0862 |
| Egypt         |        0.0708 |
| Nigeria       |        0.066  |
| Tunisia       |        0.0572 |
| DR Congo      |        0.0546 |
| Burkina Faso  |        0.0444 |
| South Africa  |        0.044  |
| Mali          |        0.0422 |
| Cape Verde    |        0.037  |
| Cameroon      |        0.0308 |
| Angola        |        0.0208 |
| Uganda        |        0.0132 |
| Guinea        |        0.0128 |
| Libya         |        0.0092 |
| Mozambique    |        0.0088 |
| Gambia        |        0.0058 |
| Comoros       |        0.0048 |
| Zambia        |        0.0046 |
| Mauritania    |        0.0022 |
| Guinea-Bissau |        0.002  |
| Tanzania      |        0.0016 |

## 🧐 Interprétation automatique

Selon les simulations réalisées (**3,000 itérations**),  
➡️ **Senegal** ressort comme **favori à 14.90%**.

Les autres équipes très performantes :
- Morocco
- Algeria
- Ivory Coast

---
## 📊 Visualisations

### 1. Probabilité de victoire du tournoi
![](../dashboards/prob_win.png)

### 2. Distribution des vainqueurs simulés
![](../dashboards/distribution.png)

### 3. Top 5 favoris
![](../dashboards/top5.png)

---
## 🏁 Conclusion

- L’Elo pondéré fournit une mesure fiable de la force réelle des équipes  
- Le Monte Carlo capture l’incertitude inhérente au football  
- Le modèle ML (si activé) permet une prédiction plus fine match par match  
- Ce rapport donne une estimation robuste et réaliste du prochain vainqueur  

