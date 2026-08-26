"""
03_sql_queries.py — pratique SQL sur la base bank_churn.db
"""
# %%
import sqlite3
import pandas as pd

conn = sqlite3.connect("data/bank_churn.db")

# %%
query = """
SELECT customer_id, age, geography, balance_xaf, churned
FROM customers
WHERE geography = 'Douala'
ORDER BY balance_xaf DESC
LIMIT 10
"""

result = pd.read_sql(query, conn)
print(result)
# %%
query_geo = """
SELECT
    geography,
    COUNT(*) AS nb_clients,
    ROUND(AVG(churned) * 100, 1) AS taux_churn_pct,
    ROUND(AVG(balance_xaf), 0) AS solde_moyen
FROM customers
GROUP BY geography
ORDER BY taux_churn_pct DESC
"""

result_geo = pd.read_sql(query_geo, conn)
print(result_geo)
# %%
query_subquery = """
SELECT customer_id, geography, balance_xaf
FROM customers
WHERE balance_xaf > (
    SELECT AVG(balance_xaf) FROM customers
)
ORDER BY balance_xaf DESC
LIMIT 5
"""

result_sub = pd.read_sql(query_subquery, conn)
print(result_sub)
# %%
query_cte = """
WITH stats_par_ville AS (
    SELECT
        geography,
        COUNT(*) AS nb_clients,
        AVG(churned) AS taux_churn
    FROM customers
    GROUP BY geography
)
SELECT *
FROM stats_par_ville
WHERE taux_churn > (SELECT AVG(churned) FROM customers)
ORDER BY taux_churn DESC
"""

result_cte = pd.read_sql(query_cte, conn)
print(result_cte)
# %%
query_window = """
WITH classement AS (
    SELECT
        customer_id,
        geography,
        balance_xaf,
        RANK() OVER (PARTITION BY geography ORDER BY balance_xaf DESC) AS rang
    FROM customers
)
SELECT *
FROM classement
WHERE rang <= 3
ORDER BY geography, rang
"""

result_window = pd.read_sql(query_window, conn)
print(result_window)
# %%
query_validation = """
WITH transactions_moyennes AS (
    SELECT
        customer_id,
        AVG(nb_transactions) AS transactions_moyennes
    FROM transactions
    GROUP BY customer_id
)
SELECT
    c.churned,
    COUNT(*) AS nb_clients,
    ROUND(AVG(t.transactions_moyennes), 1) AS moyenne_transactions
FROM customers AS c
JOIN transactions_moyennes AS t ON c.customer_id = t.customer_id
GROUP BY c.churned
"""

result_validation = pd.read_sql(query_validation, conn)
print(result_validation)

conn.close()