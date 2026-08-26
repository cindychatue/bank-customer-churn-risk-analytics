import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt

st.set_page_config(page_title="Bank Churn & Risk Analytics", page_icon="🏦", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load("models/churn_model.pkl")
    with open("models/feature_cols.json", "r", encoding="utf-8") as f:
        feature_cols = json.load(f)
    return model, feature_cols


@st.cache_data
def load_data():
    return pd.read_csv("data/customer_risk_scores.csv")


model, feature_cols = load_model()
df = load_data()

st.title("Bank Customer Churn & Risk Analytics")
st.caption("Exploration interactive et prédiction de risque de churn")

#les 3 cartes KPI
st.markdown("""
<style>
.kpi-row {
    display: flex;
    gap: 16px;
    margin-bottom: 24px;
}
.kpi-card {
    flex: 1;
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 20px 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}
.kpi-label {
    color: #c2410c;
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 8px;
}
.kpi-value {
    color: #111827;
    font-size: 32px;
    font-weight: 700;
    margin-bottom: 6px;
}
.kpi-caption {
    color: #6b7280;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

taux_churn = df["churned"].mean()
nb_clients = len(df)
nb_critiques = (df["risk_score"] >= 0.75).sum()
nb_clients_fmt = f"{nb_clients:,}".replace(",", " ")

st.markdown(f"""
<div class="kpi-row">
    <div class="kpi-card">
        <div class="kpi-label">Taux de churn</div>
        <div class="kpi-value">{taux_churn:.1%}</div>
        <div class="kpi-caption">sur l'ensemble des 6 000 clients</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Nombre de clients</div>
        <div class="kpi-value">{nb_clients_fmt}</div>
        <div class="kpi-caption">population totale analysée</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Clients à risque critique</div>
        <div class="kpi-value">{nb_critiques}</div>
        <div class="kpi-caption">score de risque ≥ 0,75</div>
    </div>
</div>
""", unsafe_allow_html=True)

#les filtres
st.sidebar.header("Filtres")

villes = ["Toutes"] + sorted(df["geography"].unique().tolist())
ville_choisie = st.sidebar.selectbox("Ville", villes)

activite_choisie = st.sidebar.radio("Statut d'activité", ["Tous", "Actif", "Inactif"])

seuil_risque = st.sidebar.slider("Score de risque minimum", 0.0, 1.0, 0.0, 0.05)

df_filtre = df.copy()
if ville_choisie != "Toutes":
    df_filtre = df_filtre[df_filtre["geography"] == ville_choisie]
if activite_choisie == "Actif":
    df_filtre = df_filtre[df_filtre["is_active_member"] == 1]
elif activite_choisie == "Inactif":
    df_filtre = df_filtre[df_filtre["is_active_member"] == 0]
df_filtre = df_filtre[df_filtre["risk_score"] >= seuil_risque]

st.sidebar.caption(f"{len(df_filtre)} client(s) après filtrage")

#churn par variable
st.divider()
st.header("Exploration par variable")

df_filtre["reclamations_plafonnees"] = df_filtre["nb_reclamations"].clip(upper=3)

row1_col1, row1_col2 = st.columns(2)
row2_col1, row2_col2 = st.columns(2)

with row1_col1:
    st.subheader("Churn par ville")
    taux_ville = df_filtre.groupby("geography")["churned"].mean().sort_values(ascending=False)
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.bar(taux_ville.index, taux_ville.values, color="#4C78A8")
    ax3.set_ylabel("Taux de churn")
    ax3.set_xlabel("Ville")
    st.pyplot(fig3, use_container_width=True)

with row1_col2:
    st.subheader("Churn par statut d'activité")
    labels_activite = {0: "Inactif", 1: "Actif"}
    taux_activite = df_filtre.groupby("is_active_member")["churned"].mean()
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ax4.bar([labels_activite[i] for i in taux_activite.index], taux_activite.values, color="#4C78A8")
    ax4.set_ylabel("Taux de churn")
    ax4.set_xlabel("Statut d'activité")
    st.pyplot(fig4, use_container_width=True)

with row2_col1:
    st.subheader("Churn par nombre de produits")
    taux_produits = df_filtre.groupby("num_products")["churned"].mean().sort_index()
    fig5, ax5 = plt.subplots(figsize=(6, 4))
    ax5.bar(taux_produits.index.astype(str), taux_produits.values, color="#4C78A8")
    ax5.set_ylabel("Taux de churn")
    ax5.set_xlabel("Nombre de produits")
    st.pyplot(fig5, use_container_width=True)

with row2_col2:
    st.subheader("Churn par réclamations")
    taux_reclamations = df_filtre.groupby("reclamations_plafonnees")["churned"].mean().sort_index()
    fig6, ax6 = plt.subplots(figsize=(6, 4))
    ax6.bar(taux_reclamations.index.astype(str), taux_reclamations.values, color="#4C78A8")
    ax6.set_ylabel("Taux de churn")
    ax6.set_xlabel("Nombre de réclamations (3 = 3 ou plus)")
    st.pyplot(fig6, use_container_width=True)

#creation des graphiques
col_g1, col_g2 = st.columns(2)

with col_g1:
    st.divider()
    st.subheader("Répartition du score de risque")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df_filtre["risk_score"], bins=20, color="#4C78A8", edgecolor="white")
    ax.set_xlabel("Score de risque")
    ax.set_ylabel("Nombre de clients")
    ax.set_title("Distribution du score de risque")
    st.pyplot(fig, use_container_width=True)

with col_g2:
    st.divider()
    st.subheader("Taux de churn par segment")
    bins = [0, 0.25, 0.5, 0.75, 1.01]
    labels = ["Faible", "Moyen", "Élevé", "Critique"]
    df_filtre["segment_risque"] = pd.cut(df_filtre["risk_score"], bins=bins, labels=labels, include_lowest=True)
    taux_par_segment = df_filtre.groupby("segment_risque", observed=True)["churned"].mean()

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.bar(taux_par_segment.index.astype(str), taux_par_segment.values, color="#F58518")
    ax2.set_xlabel("Segment de risque prédit")
    ax2.set_ylabel("Taux de churn réel")
    ax2.set_title("Taux de churn observé par segment")
    st.pyplot(fig2, use_container_width=True)

#Creation de la table "clients à surveiller"
st.divider()
st.subheader("Clients à surveiller")

colonnes_affichees = ["customer_id", "geography", "age", "anciennete", "num_products",
                       "is_active_member", "nb_reclamations", "balance_xaf", "risk_score", "segment_risque"]

table_affichee = df_filtre[colonnes_affichees].sort_values("risk_score", ascending=False)

st.dataframe(table_affichee, use_container_width=True, hide_index=True)

csv_export = table_affichee.to_csv(index=False).encode("utf-8")
st.download_button(
    "Télécharger cette sélection (CSV)",
    data=csv_export,
    file_name="clients_filtres.csv",
    mime="text/csv",
)

#creation du formulaire de prédiction en direct
st.divider()
st.header("Prédire le risque de churn d'un nouveau client")

with st.form("formulaire_prediction"):
    col_a, col_b = st.columns(2)

    with col_a:
        age = st.number_input("Âge", min_value=18, max_value=100, value=35)
        anciennete = st.number_input("Ancienneté (années)", min_value=0, max_value=60, value=5)
        num_products = st.number_input("Nombre de produits", min_value=1, max_value=10, value=1)
        balance_xaf = st.number_input("Solde du compte (XAF)", min_value=0, max_value=20_000_000, value=500_000, step=10_000)
        nb_reclamations = st.number_input("Nombre de réclamations", min_value=0, max_value=10, value=0)

    with col_b:
        genre = st.selectbox("Genre", ["Homme", "Femme"])
        ville = st.selectbox("Ville", ["Bafoussam", "Douala", "Garoua", "Yaoundé"])
        actif = st.checkbox("Client actif", value=True)

    valider = st.form_submit_button("Prédire le risque")

if valider:
    nouveau_client = {
        "age": age,
        "anciennete": anciennete,
        "num_products": num_products,
        "balance_xaf": balance_xaf,
        "is_active_member": 1 if actif else 0,
        "nb_reclamations": nb_reclamations,
        "gender_F": 1 if genre == "Femme" else 0,
        "geo_Douala": 1 if ville == "Douala" else 0,
        "geo_Garoua": 1 if ville == "Garoua" else 0,
        "geo_Yaoundé": 1 if ville == "Yaoundé" else 0,
    }

    X_nouveau = pd.DataFrame([nouveau_client])[feature_cols]
    proba = model.predict_proba(X_nouveau)[0, 1]

    if proba >= 0.75:
        segment = "Critique"
    elif proba >= 0.5:
        segment = "Élevé"
    elif proba >= 0.25:
        segment = "Moyen"
    else:
        segment = "Faible"

    st.metric("Probabilité de churn prédite", f"{proba:.1%}")
    st.write(f"Segment de risque : **{segment}**")

st.divider()
st.caption("Projet 2026 — Bank Customer Churn & Risk Analytics · Cindy Chatue · Data Analyst")