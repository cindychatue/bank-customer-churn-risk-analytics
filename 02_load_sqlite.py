"""
02_load_sqlite.py — charge les données brutes dans une base SQLite
"""
# %%
import sqlite3
import pandas as pd

df = pd.read_csv("data/raw_customers.csv")
print(df.shape)

# %%
conn = sqlite3.connect("data/bank_churn.db") # crée le fichier .db s'il n'existe pas, sinon l'ouvre

df.to_sql("customers", conn, if_exists="replace", index=False) # écrit le DataFrame comme une table SQL

# %%
transactions = pd.read_csv("data/raw_transactions_monthly.csv")
transactions.to_sql("transactions", conn, if_exists="replace", index=False)
print("Table 'transactions' chargée,", transactions.shape)

conn.close() # referme la connexion : libère le fichier et force l'écriture définitive sur disque

print("Table 'customers' chargée dans data/bank_churn.db")