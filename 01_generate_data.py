# %%
import numpy as np
import pandas as pd

np.random.seed(42)  # générateur pseudo-aléatoire

N_CUSTOMERS = 6000  # nombre de clients fictifs à générer
# %%
print(f"On va générer {N_CUSTOMERS} clients fictifs.")
# %%
customer_id = np.arange(1, N_CUSTOMERS + 1) # identifiants uniques : 1, 2, 3, ..., 6000

age = np.random.randint(18, 75, size=N_CUSTOMERS) # âge tiré au hasard entre 18 et 74 ans

gender = np.random.choice(["M", "F"], size=N_CUSTOMERS, p=[0.52, 0.48]) # 52% hommes, 48% femmes

geography = np.random.choice(
    ["Douala", "Yaoundé", "Bafoussam", "Garoua"],
    size=N_CUSTOMERS,
    p=[0.45, 0.35, 0.12, 0.08], # Douala et Yaoundé concentrent le plus de clients
)

df = pd.DataFrame({
    "customer_id": customer_id,
    "age": age,
    "gender": gender,
    "geography": geography,
})

print(df.head()) # affiche les 5 premières lignes pour vérifier que ça a l'air correct

# %%
# ancienneté : bornée par l'âge (on suppose qu'on devient client à partir de 18 ans)
anciennete_max = age - 18
anciennete = (np.random.rand(N_CUSTOMERS) * anciennete_max).astype(int)

num_products = np.random.choice([1, 2, 3, 4], size=N_CUSTOMERS, p=[0.50, 0.30, 0.15, 0.05])

df["anciennete"] = anciennete
df["num_products"] = num_products

print(df.head())
# %%
# solde du compte : distribution log-normale pour refléter l'asymétrie réelle
# (beaucoup de petits soldes, quelques très gros)
balance_xaf = np.random.lognormal(mean=13.5, sigma=1.1, size=N_CUSTOMERS).astype(int) #cette fonction tire des nombres selon une loi log-normale, une distribution asymétrique à droite

df["balance_xaf"] = balance_xaf

print(df[["age", "anciennete", "num_products", "balance_xaf"]].describe())
# %%
is_active_member = np.random.choice([0, 1], size=N_CUSTOMERS, p=[0.3, 0.7]) # 70% de clients actifs

# nb_reclamations : loi de Poisson, adaptée pour compter des événements rares
# la plupart des clients ont 0 réclamation, quelques-uns en ont 1, 2, très rarement plus
nb_reclamations = np.random.poisson(lam=0.3, size=N_CUSTOMERS)

df["is_active_member"] = is_active_member
df["nb_reclamations"] = nb_reclamations

print(df[["is_active_member", "nb_reclamations"]].describe())
print(df["nb_reclamations"].value_counts().sort_index())
# %%
# score de risque : plus il est élevé, plus la probabilité de churn sera grande
score = (
    0.5                                      # base : la plupart des clients ne partent pas, <-- on remonte l'intercept de -2.5 à 0.5
    + 0.9 * nb_reclamations                   # chaque réclamation augmente le risque
    - 0.4 * (num_products - 1)                # plus de produits = plus "accroché" à la banque
    - 1.3 * is_active_member                  # un client actif part beaucoup moins qu'un client inactif
    - 0.04 * anciennete                       # plus ancien = plus fidèle
    - 0.3 * (balance_xaf / 1_000_000)         # solde exprimé en millions, gros soldes = moins de départs
)

proba_churn = 1 / (1 + np.exp(-score)) # fonction sigmoïde : transforme le score en probabilité entre 0 et 1

churned = np.random.binomial(1, proba_churn) # tirage au hasard : 1 (part) avec probabilité proba_churn, sinon 0

df["proba_churn"] = proba_churn
df["churned"] = churned

print(df["churned"].value_counts(normalize=True)) # proportions de 0 et de 1
# %%
import os

os.makedirs("data", exist_ok=True) # crée le dossier "data" s'il n'existe pas déjà, ne fait rien s'il existe

df_export = df.drop(columns=["proba_churn"]) # on retire la colonne "triche" avant de sauvegarder

df_export.to_csv("data/raw_customers.csv", index=False)

print("Fichier sauvegardé :", os.path.abspath("data/raw_customers.csv"))
print(df_export.shape) # (nombre de lignes, nombre de colonnes) — un réflexe de vérification rapide

# Creation des donnees de transactions mensuelles
# %%
N_MONTHS = 6 # on simule les 6 derniers mois d'activité de chaque client

# activité "normale" : plus de produits et un statut actif => plus de transactions par mois
base_transactions = 3 + 2 * num_products + 3 * is_active_member

rows = []
for month in range(1, N_MONTHS + 1):
    # les clients qui vont finir par partir réduisent progressivement leur activité
    # avant de partir vraiment -- un vrai signal comportemental, pas une triche
    facteur_declin = np.where(churned == 1, 1 - 0.12 * month, 1.0)
    facteur_declin = np.clip(facteur_declin, 0.1, None)  # jamais en dessous de 10% de l'activité normale

    lam = base_transactions * facteur_declin
    nb_transactions = np.random.poisson(lam)

    rows.append(pd.DataFrame({
        "customer_id": customer_id,
        "mois": month,
        "nb_transactions": nb_transactions,
    }))

transactions = pd.concat(rows, ignore_index=True)
transactions.to_csv("data/raw_transactions_monthly.csv", index=False)

print(transactions.shape)
print(transactions.head(12))

