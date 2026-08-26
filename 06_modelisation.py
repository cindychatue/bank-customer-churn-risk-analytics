"""
06_modelisation.py — régression logistique (baseline) + Random Forest (modèle principal)
"""
# %%
import pandas as pd
import joblib

df = pd.read_csv("data/features_customers_model_ready.csv")
print(df.shape)
print(df.dtypes)

# séparer les variables explicatives de la cible, puis diviser en jeu d'entraînement et jeu de test.
# %%
from sklearn.model_selection import train_test_split

drop_cols = ["customer_id", "churned", "tranche_age", "tranche_anciennete", "transactions_moy_mensuelle"]
feature_cols = [c for c in df.columns if c not in drop_cols]
print(feature_cols)

X = df[feature_cols]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print("Train:", X_train.shape, "Test:", X_test.shape)
print("Taux de churn train:", y_train.mean().round(3), "| test:", y_test.mean().round(3))

# Baseline : régression logistique
# %%
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train_scaled, y_train)

y_pred = log_reg.predict(X_test_scaled)
y_proba = log_reg.predict_proba(X_test_scaled)[:, 1]

print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))  # % de prédictions correctes au global (peut être trompeur avec des classes déséquilibrées comme ici, 75/25)
print("Precision:", round(precision_score(y_test, y_pred), 3)) #parmi les clients prédits "va partir", combien partent vraiment
print("Recall   :", round(recall_score(y_test, y_pred), 3))    #parmi les clients qui partent vraiment, combien le modèle a réussi à repérer
print("F1       :", round(f1_score(y_test, y_pred), 3))        #compromis entre les deux, precision et recall
print("ROC-AUC  :", round(roc_auc_score(y_test, y_proba), 3))  #capacité du modèle à bien classer les clients à risque par rapport aux autres, indépendamment du seuil choisi.

#Modèle principal : Random Forest
# %%
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)  # pas besoin de standardiser pour un Random Forest

y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

print("Accuracy :", round(accuracy_score(y_test, y_pred_rf), 3))
print("Precision:", round(precision_score(y_test, y_pred_rf), 3))
print("Recall   :", round(recall_score(y_test, y_pred_rf), 3))
print("F1       :", round(f1_score(y_test, y_pred_rf), 3))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_proba_rf), 3))

# Vérification — validation croisée à 5 plis sur les deux modèles
# %%
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

log_reg_pipeline = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))

cv_scores_log = cross_val_score(log_reg_pipeline, X, y, cv=5, scoring="roc_auc")
cv_scores_rf = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=42), X, y, cv=5, scoring="roc_auc")

print("Régression logistique - ROC-AUC (5 plis):", cv_scores_log.round(3), "| moyenne:", round(cv_scores_log.mean(), 3))
print("Random Forest         - ROC-AUC (5 plis):", cv_scores_rf.round(3), "| moyenne:", round(cv_scores_rf.mean(), 3))

#Bloc coefficients
# %%
coef_df = pd.DataFrame({
    "variable": feature_cols,
    "coefficient": log_reg.coef_[0],
}).sort_values("coefficient", key=abs, ascending=False)

print(coef_df.round(3))

#la matrice de confusion et la courbe ROC
# %%
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[0], cmap="Blues")
axes[0].set_title("Matrice de confusion — régression logistique")

RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1], name="Régression logistique")
RocCurveDisplay.from_predictions(y_test, y_proba_rf, ax=axes[1], name="Random Forest")
axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Hasard")
axes[1].set_title("Courbes ROC")
axes[1].legend()

plt.tight_layout()
plt.savefig("figures/confusion_matrix_roc.png", dpi=150)
plt.show()

# %%
rf_importance = pd.DataFrame({
    "variable": feature_cols,
    "importance": rf.feature_importances_,
}).sort_values("importance", ascending=False)
print(rf_importance.round(3))

#le modèle bonus "avec fuite" (transactions_moy_mensuelle réintégrée) pour quantifier l'écart d'AUC
# %%
feature_cols_leak = feature_cols + ["transactions_moy_mensuelle"]
X_leak = df[feature_cols_leak]

log_reg_leak_pipeline = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
cv_scores_leak = cross_val_score(log_reg_leak_pipeline, X_leak, y, cv=5, scoring="roc_auc")

print("Sans transactions_moy_mensuelle - ROC-AUC (5 plis):", cv_scores_log.round(3), "| moyenne:", round(cv_scores_log.mean(), 3))
print("Avec transactions_moy_mensuelle - ROC-AUC (5 plis):", cv_scores_leak.round(3), "| moyenne:", round(cv_scores_leak.mean(), 3))
print("Ecart moyen                    :", round(cv_scores_leak.mean() - cv_scores_log.mean(), 3))

#produire un score de risque par client: entraîner le modèle final (celui sans fuite, retenu) sur l'ensemble des 6000 clients — pas seulement les 4500 du train.
# %%
final_model = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
final_model.fit(X, y)

df["risk_score"] = final_model.predict_proba(X)[:, 1]

df_readable = pd.read_csv("data/features_customers.csv")
df_readable = df_readable.merge(df[["customer_id", "risk_score"]], on="customer_id")

export_cols = ["customer_id", "geography", "age", "anciennete", "num_products",
                "is_active_member", "nb_reclamations", "balance_xaf", "churned", "risk_score"]
df_readable[export_cols].to_csv("data/customer_risk_scores.csv", index=False)

print(df_readable[export_cols].sort_values("risk_score", ascending=False).head(10))

#sauvegarde sur disque le modèle final déjà entraîné
# %%
import os

os.makedirs("models", exist_ok=True)
joblib.dump(final_model, "models/churn_model.pkl")
print("Modèle sauvegardé dans models/churn_model.pkl")

#sauvegarde de la liste de colonnes
# %%
import json

os.makedirs("models", exist_ok=True)
joblib.dump(final_model, "models/churn_model.pkl")

with open("models/feature_cols.json", "w", encoding="utf-8") as f:
    json.dump(feature_cols, f, ensure_ascii=False)

print("Modèle sauvegardé dans models/churn_model.pkl")
print("Colonnes sauvegardées dans models/feature_cols.json")

#Résumé des métriques
# %%
import json

metrics_summary = {
    "logistic_regression": {
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "precision": round(precision_score(y_test, y_pred), 3),
        "recall": round(recall_score(y_test, y_pred), 3),
        "f1": round(f1_score(y_test, y_pred), 3),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 3),
        "cv_roc_auc_mean": round(cv_scores_log.mean(), 3),
    },
    "random_forest": {
        "accuracy": round(accuracy_score(y_test, y_pred_rf), 3),
        "precision": round(precision_score(y_test, y_pred_rf), 3),
        "recall": round(recall_score(y_test, y_pred_rf), 3),
        "f1": round(f1_score(y_test, y_pred_rf), 3),
        "roc_auc": round(roc_auc_score(y_test, y_proba_rf), 3),
        "cv_roc_auc_mean": round(cv_scores_rf.mean(), 3),
    },
    "verification_fuite_donnees": {
        "roc_auc_sans_transactions": round(cv_scores_log.mean(), 3),
        "roc_auc_avec_transactions": round(cv_scores_leak.mean(), 3),
        "ecart": round(cv_scores_leak.mean() - cv_scores_log.mean(), 3),
    },
}

with open("data/model_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2, ensure_ascii=False)

print(json.dumps(metrics_summary, indent=2, ensure_ascii=False))