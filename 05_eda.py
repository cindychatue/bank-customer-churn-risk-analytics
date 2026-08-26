"""
05_eda.py — exploration visuelle avant modélisation
"""
# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/features_customers.csv")

print(df.shape)
print(df.info())
print(df["churned"].value_counts(normalize=True))
# %%
print(df["anciennete"].describe())
print(df[df["tranche_anciennete"].isna()]["anciennete"].describe())

# GRAPHIQUE PAR GEOGRAPHIE(VILLE)
# %%
import os
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/features_customers.csv")  # on recharge la version corrigée

taux_churn_geo = df.groupby("geography")["churned"].mean().sort_values(ascending=False)
print(taux_churn_geo)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(x=taux_churn_geo.index, y=taux_churn_geo.values, ax=ax)
ax.set_ylabel("Taux de churn")
ax.set_title("Taux de churn par ville")
plt.tight_layout()
plt.savefig("figures/churn_by_geography.png", dpi=150)
plt.show()

# GRAPHIQUE PAR ACTIVITE DU COMPTE
# %%
taux_churn_actif = df.groupby("is_active_member")["churned"].mean()
print(taux_churn_actif)

labels = {0: "Inactif", 1: "Actif"}
fig, ax = plt.subplots(figsize=(5, 4))
sns.barplot(x=[labels[i] for i in taux_churn_actif.index], y=taux_churn_actif.values, ax=ax)
ax.set_ylabel("Taux de churn")
ax.set_title("Churn — clients actifs vs inactifs")
plt.tight_layout()
plt.savefig("figures/churn_by_activity.png", dpi=150)
plt.show()

# GRAPHIQUE PAR RECLAMATIONS
# %%
df["nb_reclamations_plafonne"] = df["nb_reclamations"].clip(upper=3)  # regroupe "3 et plus" ensemble
taux_churn_reclam = df.groupby("nb_reclamations_plafonne")["churned"].mean()
print(taux_churn_reclam)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(x=taux_churn_reclam.index, y=taux_churn_reclam.values, ax=ax)
ax.set_xlabel("Nombre de réclamations (3 = 3 ou plus)")
ax.set_ylabel("Taux de churn")
ax.set_title("Churn en fonction du nombre de réclamations")
plt.tight_layout()
plt.savefig("figures/churn_by_complaints.png", dpi=150)
plt.show()

# GRAPHIQUE HEATMAP: Vue d'ensemble
# %%
numeric_cols = [
    "age", "anciennete", "num_products", "balance_xaf",
    "is_active_member", "nb_reclamations", "transactions_moy_mensuelle", "churned",
]
corr = df[numeric_cols].corr()
print(corr["churned"].sort_values(ascending=False))

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set_title("Corrélations entre variables numériques")
plt.tight_layout()
plt.savefig("figures/correlation_heatmap.png", dpi=150)
plt.show()