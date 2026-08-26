"""
04_clean_feature_engineering.py — nettoyage et préparation des variables pour la modélisation
"""
# %%
import pandas as pd

customers = pd.read_csv("data/raw_customers.csv")
transactions = pd.read_csv("data/raw_transactions_monthly.csv")

print(customers.shape, transactions.shape)

# %%
# résumer le comportement de chaque client sur les 6 mois en une seule valeur
transactions_summary = transactions.groupby("customer_id")["nb_transactions"].mean().reset_index()
transactions_summary = transactions_summary.rename(columns={"nb_transactions": "transactions_moy_mensuelle"})

print(transactions_summary.head())

# %%
df = customers.merge(transactions_summary, on="customer_id", how="left")
print(df.shape)
print(df.head())
# %%
df["tranche_age"] = pd.cut(
    df["age"],
    bins=[18, 25, 35, 50, 65, 100],
    labels=["18-25", "26-35", "36-50", "51-65", "65+"],
    include_lowest=True,  # inclut la borne du bas de la toute première tranche
)

print(df["tranche_age"].isna().sum())
print(df["tranche_age"].value_counts().sort_index())
# %%
print(df["tranche_age"].isna().sum())  # combien de valeurs n'ont été classées dans AUCUNE tranche ?
# %%
df["tranche_anciennete"] = pd.cut(
    df["anciennete"],
    bins=[0, 2, 5, 10, 25, 100],
    labels=["0-2 ans", "3-5 ans", "6-10 ans", "11-25 ans", "25+ ans"],
    include_lowest=True,
)
print(df["tranche_anciennete"].value_counts().sort_index())
print(df["tranche_anciennete"].isna().sum())  # doit afficher 0 maintenant

# %%
# à partir d'ici, on construit une version 100% numérique pour le modèle
df_model = df.copy()

df_model["gender_F"] = (df_model["gender"] == "F").astype(int)  # 1 si femme, 0 si homme
df_model = df_model.drop(columns=["gender"])

df_model = pd.get_dummies(df_model, columns=["geography"], prefix="geo", drop_first=True)

print(df_model.columns.tolist())

# %%
df.to_csv("data/features_customers.csv", index=False)               # version lisible, pour l'exploration/le dashboard
df_model.to_csv("data/features_customers_model_ready.csv", index=False)  # version numérique, pour le modèle

print("Fichiers sauvegardés.")