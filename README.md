# Bank Customer Churn & Risk Analytics — Projet Portfolio

Mini-projet Data / IA construit de A à Z, script par script,
Données **synthétiques** (6 000 clients) générées pour reproduire
des corrélations bancaires plausibles — aucune donnée réelle utilisée.

Le projet suit le canevas de pipeline data classique :

```
Sources de données → Ingestion → ETL/ELT → Data Quality → Stockage
→ Data Processing → Analytics → Power BI → Machine Learning → Interface interactive
```

## Pipeline (à exécuter dans l'ordre, dans PROJECT/)

```
python 01_generate_data.py           # génère data/raw_customers.csv, data/raw_transactions_monthly.csv
python 02_load_sqlite.py             # charge les CSV bruts dans data/bank_churn.db (SQLite)
python 03_sql_queries.py             # pratique SQL sur la base : JOIN, GROUP BY, CTE, sous-requête, window function
python 04_clean_feature_engineering.py  # nettoyage, feature engineering -> features_customers*.csv
python 05_eda.py                     # exploration visuelle -> figures/*.png
python 06_modelisation.py            # régression logistique + Random Forest -> data/customer_risk_scores.csv, data/model_metrics.json, models/churn_model.pkl, models/feature_cols.json
streamlit run 07_streamlit_app.py    # lance l'interface interactive (KPIs, filtres, graphiques, table, prédiction en direct)
```

## Correspondance avec le canevas

| Étape du canevas       | Script(s)                              | Ce qui a été fait |
|-------------------------|-----------------------------------------|--------------------|
| Sources de données      | `01_generate_data.py`                  | Pas de vraie base bancaire disponible → génération synthétique assumée comme substitut (seed fixe, distributions réalistes par variable) |
| Ingestion                | `01_generate_data.py`                  | Sauvegarde des CSV bruts (`raw_customers.csv`, `raw_transactions_monthly.csv`) |
| ETL / ELT                 | `02_load_sqlite.py` puis `04_clean_feature_engineering.py` | **ELT** : chargement brut dans SQLite d'abord (Extract + Load), transformation après coup en pandas (Transform) — pas un ETL classique |
| Data Quality              | `04_clean_feature_engineering.py` (+ vérifications ponctuelles pendant l'EDA) | Dédoublonnage, imputation documentée des valeurs manquantes, détection d'un bug de binning (`tranche_anciennete`, 1077 valeurs manquantes corrigées) |
| Stockage                  | `02_load_sqlite.py`                    | `data/bank_churn.db` (SQLite) comme mini Data Warehouse ; CSV bruts comme mini zone brute |
| Data Processing           | `03_sql_queries.py` (SQL) / `04_clean_feature_engineering.py` (Python/pandas) | SELECT/WHERE/GROUP BY, sous-requête, CTE, window function (`RANK() OVER PARTITION BY`), JOIN ; groupby/merge/cut/get_dummies côté pandas. Pas de Spark (non nécessaire à 6000 lignes) |
| Analytics                 | `05_eda.py`                            | Distributions, comparaisons de taux de churn par variable, heatmap de corrélation |
| Power BI / tableaux de bord | `dashboard_churn.pbix`               | Mesures DAX, colonne calculée, segment interactif, table "clients à surveiller" reliée par une relation de modèle de données |
| Machine Learning / IA     | `06_modelisation.py`                   | Régression logistique (retenue) vs Random Forest, validation croisée 5-fold, détection et quantification d'une fuite de données, scoring de risque final |
| Interface interactive (bonus) | `07_streamlit_app.py`              | Application Python (Streamlit) : cartes KPI en HTML/CSS personnalisé, filtres dynamiques (ville, activité, score), 4 graphiques de churn par variable, contrôle de calibration du modèle, table filtrable exportable, formulaire de prédiction du risque en direct sur un modèle persisté (`joblib`) |

## Résultats clés

- Taux de churn global : **25%**
- Variables à fort effet : activité du client (inactif ≈ 41% de churn vs actif ≈ 18%), nombre de réclamations (20% → 72% de 0 à 3+ réclamations), solde du compte, ancienneté
- Variable sans effet réel : géographie (toutes les villes ≈ 24-26%)
- Modèle retenu : régression logistique — ROC-AUC 0,751 en validation croisée (5 plis), meilleur que Random Forest (0,712) sur toutes les métriques
- Coefficients cohérents avec la formule de génération des données (`is_active_member` et `nb_reclamations` dominants, `age`/`gender`/`geography` proches de zéro)
- Fuite de données détectée et quantifiée : la variable `transactions_moy_mensuelle` faisait grimper artificiellement le ROC-AUC à 0,994 — exclue du modèle final
- 58 clients identifiés en risque "Critique" (score ≥ 0,75) sur les 6000
- Interface Streamlit validée en direct : faire basculer un profil simulé d'actif/peu de réclamations à inactif/3+ réclamations fait passer le risque prédit de 43,9% à 93,5% — cohérent avec les deux variables dominantes identifiées par le modèle

## Structure du projet

```
PROJECT/
├── 01_generate_data.py
├── 02_load_sqlite.py
├── 03_sql_queries.py
├── 04_clean_feature_engineering.py
├── 05_eda.py
├── 06_modelisation.py
├── 07_streamlit_app.py
├── dashboard_churn.pbix
├── data/
│   ├── raw_customers.csv, raw_transactions_monthly.csv   (couche brute)
│   ├── bank_churn.db                                      (SQLite)
│   ├── features_customers.csv, features_customers_model_ready.csv  (couche curated)
│   ├── customer_risk_scores.csv                           (scores de risque par client)
│   └── model_metrics.json                                 (résumé des métriques des modèles)
├── models/
│   ├── churn_model.pkl                                    (pipeline StandardScaler + régression logistique, persisté)
│   └── feature_cols.json                                  (ordre exact des colonnes attendues par le modèle)
└── figures/  (graphiques générés par 05_eda.py et 06_modelisation.py)
```

## Documents associés

- `Portfolio_Bank_Churn_Risk_Analytics.docx` — présentation complète du projet 
