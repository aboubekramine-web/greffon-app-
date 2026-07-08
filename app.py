# -*- coding: utf-8 -*-
"""
Application Streamlit : Prédiction du risque de rejet aigu de greffon rénal
============================================================================
Cette application utilise un modèle XGBoost entraîné sur des données simulées
de patients transplantés pour prédire le risque de rejet aigu, en se basant
sur la charge en mismatches d'eplets HLA donneur-receveur et sur des
paramètres cliniques (immunosuppression, âge, type de greffe).

L'explicabilité du modèle est assurée par SHAP (TreeExplainer), qui permet
de visualiser la contribution de chaque variable (eplet ou clinique) à la
prédiction finale pour un patient donné.

Auteur : Assistant IA (bio-informatique / data science santé)
"""

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIGURATION GÉNÉRALE DE LA PAGE
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prédiction du Risque de Rejet de Greffon",
    page_icon="🧬",
    layout="wide",
)

# Liste des eplets HLA clés suivis par l'application (basés sur des eplets
# fréquemment décrits dans la littérature sur l'immunogénicité HLA)
EPLETS = ["62QE", "144TK", "163TG", "82LR", "44RT", "156DA", "76VD", "116I"]

# Mapping du type de greffe vers un code numérique utilisé par le modèle
# (0 = risque immunologique le plus faible, 2 = le plus élevé)
TRANSPLANT_TYPES = {
    "Rénale (donneur vivant apparenté)": 0,
    "Rénale (donneur vivant non apparenté)": 1,
    "Rénale (donneur décédé)": 2,
}


# ---------------------------------------------------------------------------
# ÉTAPE 1 : GÉNÉRATION D'UN JEU DE DONNÉES SYNTHÉTIQUE (200 PATIENTS)
# ---------------------------------------------------------------------------
def generer_donnees_simulees(n_patients: int = 200, graine: int = 42) -> pd.DataFrame:
    """
    Génère un jeu de données synthétique et cliniquement plausible de patients
    transplantés rénaux, avec leurs caractéristiques HLA et cliniques, ainsi
    qu'une étiquette binaire de rejet aigu (0 = pas de rejet, 1 = rejet).

    La probabilité de rejet est construite à partir d'une combinaison
    pondérée de facteurs de risque connus en immunogénétique de la
    transplantation, puis bruitée pour simuler la variabilité biologique.
    """
    rng = np.random.default_rng(graine)

    # --- Variables cliniques ---
    age = rng.integers(18, 81, size=n_patients)
    type_greffe = rng.integers(0, 3, size=n_patients)  # 0, 1 ou 2
    tacrolimus = rng.normal(loc=7.0, scale=3.0, size=n_patients).clip(0.5, 20.0)
    mmf_dose = rng.normal(loc=1.5, scale=0.6, size=n_patients).clip(0.0, 3.0)

    # --- Mismatches d'eplets HLA (variables binaires) ---
    eplet_data = {}
    for eplet in EPLETS:
        # Probabilité de mismatch variable selon l'immunogénicité propre à l'eplet
        proba_mismatch = rng.uniform(0.2, 0.5)
        eplet_data[f"eplet_{eplet}"] = rng.binomial(1, proba_mismatch, size=n_patients)

    df = pd.DataFrame({
        "age": age,
        "transplant_type_code": type_greffe,
        "tacrolimus": tacrolimus,
        "mmf_dose": mmf_dose,
        **eplet_data,
    })

    # --- Construction du score de risque "vérité terrain" ---
    charge_eplets = df[[f"eplet_{e}" for e in EPLETS]].sum(axis=1)

    score_logit = (
        0.45 * charge_eplets                      # + de mismatches = + de risque
        - 0.35 * (df["tacrolimus"] - 6.0)         # tacrolimus sous-thérapeutique = + de risque
        - 0.6 * (df["mmf_dose"] - 1.0)            # sous-dosage MMF = + de risque
        - 0.02 * (df["age"] - 45)                 # immunosénescence : âge élevé = - de risque
        + 0.5 * df["transplant_type_code"]        # donneur décédé = + de risque
        - 1.8                                      # intercept (ajuste la prévalence globale)
    )

    # Ajout de bruit biologique aléatoire
    score_logit += rng.normal(0, 0.8, size=n_patients)

    proba_rejet = 1 / (1 + np.exp(-score_logit))
    df["rejet_aigu"] = rng.binomial(1, proba_rejet)

    return df


# ---------------------------------------------------------------------------
# ÉTAPE 2 : ENTRAÎNEMENT DU MODÈLE XGBOOST (mis en cache pour l'application)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Entraînement du modèle XGBoost sur les données simulées...")
def entrainer_modele():
    """
    Entraîne un classifieur XGBoost sur le jeu de données synthétique et
    initialise l'explicateur SHAP (TreeExplainer) associé.
    Le résultat est mis en cache pour éviter un ré-entraînement à chaque
    interaction de l'utilisateur.
    """
    df = generer_donnees_simulees()

    colonnes_features = [c for c in df.columns if c != "rejet_aigu"]
    X = df[colonnes_features]
    y = df["rejet_aigu"]

    modele = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
    )
    modele.fit(X, y)

    explainer = shap.TreeExplainer(modele)

    return modele, explainer, colonnes_features


modele, explainer, colonnes_features = entrainer_modele()


# ---------------------------------------------------------------------------
# INITIALISATION DE L'ÉTAT DE SESSION (pour transmettre les données entre onglets)
# ---------------------------------------------------------------------------
if "patient_data" not in st.session_state:
    st.session_state.patient_data = None
if "patient_id" not in st.session_state:
    st.session_state.patient_id = ""


# ---------------------------------------------------------------------------
# EN-TÊTE DE L'APPLICATION
# ---------------------------------------------------------------------------
st.title("🧬 Prédiction du Risque de Rejet Aigu de Greffon")
st.caption(
    "Outil d'aide à la décision basé sur la charge en mismatches d'eplets HLA "
    "et les paramètres cliniques du couple donneur-receveur. **Usage démonstratif / recherche uniquement.**"
)

onglet1, onglet2, onglet3 = st.tabs([
    "📋 Dossier Patient & Traitement",
    "📊 Résultats de Prédiction",
    "🔍 Analyse Explicative SHAP",
])


# ---------------------------------------------------------------------------
# ONGLET 1 : DOSSIER PATIENT & TRAITEMENT
# ---------------------------------------------------------------------------
with onglet1:
    st.header("Informations du patient et du traitement")

    col_gauche, col_droite = st.columns(2)

    with col_gauche:
        patient_id = st.text_input("ID du patient", value="PAT-0001")
        age_receveur = st.slider("Âge du receveur (années)", 18, 80, 45)
        type_greffe_label = st.selectbox("Type de greffe", list(TRANSPLANT_TYPES.keys()))

    with col_droite:
        tacrolimus_taux = st.number_input(
            "Taux résiduel de Tacrolimus (ng/mL)",
            min_value=0.0, max_value=20.0, value=7.0, step=0.1,
        )
        mmf_dose = st.number_input(
            "Dose de MMF (g/jour)",
            min_value=0.0, max_value=3.0, value=1.5, step=0.1,
        )

    st.divider()
    st.subheader("Mismatches d'eplets HLA donneur-receveur")
    st.caption("Cochez les eplets pour lesquels un mismatch a été identifié chez ce couple donneur-receveur.")

    # Affichage des cases à cocher sur 4 colonnes pour une meilleure lisibilité
    cases_eplets = {}
    colonnes_eplets = st.columns(4)
    for i, eplet in enumerate(EPLETS):
        with colonnes_eplets[i % 4]:
            cases_eplets[eplet] = st.checkbox(eplet, key=f"chk_{eplet}")

    st.divider()

    if st.button("✅ Valider le dossier et calculer la prédiction", type="primary"):
        # Construction du vecteur de caractéristiques dans le même ordre que l'entraînement
        donnees_patient = {
            "age": age_receveur,
            "transplant_type_code": TRANSPLANT_TYPES[type_greffe_label],
            "tacrolimus": tacrolimus_taux,
            "mmf_dose": mmf_dose,
        }
        for eplet in EPLETS:
            donnees_patient[f"eplet_{eplet}"] = int(cases_eplets[eplet])

        st.session_state.patient_data = pd.DataFrame([donnees_patient])[colonnes_features]
        st.session_state.patient_id = patient_id

        st.success(
            f"Dossier du patient **{patient_id}** validé. "
            "Consultez les onglets **Résultats de Prédiction** et **Analyse Explicative SHAP**."
        )


# ---------------------------------------------------------------------------
# ONGLET 2 : RÉSULTATS DE PRÉDICTION
# ---------------------------------------------------------------------------
with onglet2:
    st.header("Résultat de la prédiction")

    if st.session_state.patient_data is None:
        st.info("⬅️ Veuillez d'abord remplir et valider le dossier patient dans le premier onglet.")
    else:
        X_patient = st.session_state.patient_data
        proba_rejet = modele.predict_proba(X_patient)[0, 1]
        score_pourcentage = round(proba_rejet * 100, 1)

        st.metric(
            label=f"Score de risque de rejet aigu — Patient {st.session_state.patient_id}",
            value=f"{score_pourcentage} %",
        )
        st.progress(min(int(score_pourcentage), 100))

        if score_pourcentage > 70:
            st.error(
                f"🔴 **HAUT RISQUE** ({score_pourcentage} %) — Risque immunologique élevé de rejet aigu."
            )
            st.markdown(
                """
                **Recommandations cliniques automatisées :**
                - 🧪 Préconiser un dosage des anticorps donneur-spécifiques (**DSA**) par technique **Luminex**.
                - 💊 Réévaluer en urgence le schéma d'immunosuppression (adéquation dose/taux de Tacrolimus et de MMF).
                - 📅 Rapprocher la fréquence du suivi clinique et biologique du patient.
                - 🔬 Envisager une biopsie de greffon de contrôle si des signes cliniques associés apparaissent.

                *Ces recommandations sont générées automatiquement et doivent être validées par l'équipe médicale.*
                """
            )
        elif score_pourcentage > 40:
            st.warning(
                f"🟠 **RISQUE MODÉRÉ** ({score_pourcentage} %) — Une surveillance rapprochée est recommandée."
            )
            st.markdown(
                """
                **Recommandations cliniques automatisées :**
                - 🔎 Surveillance renforcée des taux résiduels d'immunosuppresseurs.
                - 📈 Contrôle biologique à intervalle rapproché (créatininémie, protéinurie).
                - 🧪 Dosage des DSA à envisager selon le contexte clinique.
                """
            )
        else:
            st.success(
                f"🟢 **RISQUE FAIBLE** ({score_pourcentage} %) — Profil immunologique favorable."
            )
            st.markdown(
                "Poursuite du suivi standard post-transplantation selon le protocole habituel du centre."
            )

        with st.expander("Voir les données utilisées pour la prédiction"):
            st.dataframe(X_patient, use_container_width=True)


# ---------------------------------------------------------------------------
# ONGLET 3 : ANALYSE EXPLICATIVE SHAP
# ---------------------------------------------------------------------------
with onglet3:
    st.header("Analyse explicative de la prédiction (SHAP)")

    if st.session_state.patient_data is None:
        st.info("⬅️ Veuillez d'abord remplir et valider le dossier patient dans le premier onglet.")
    else:
        X_patient = st.session_state.patient_data

        st.markdown(
            "Le graphique ci-dessous décompose la prédiction du modèle pour ce patient : "
            "chaque barre représente la contribution d'une variable (eplet HLA ou paramètre clinique) "
            "qui **augmente** (rouge) ou **diminue** (bleu) le risque prédit de rejet aigu, "
            "par rapport à la valeur de base moyenne du modèle."
        )

        # Calcul des valeurs SHAP pour le patient courant
        shap_values = explainer(X_patient)

        type_graphique = st.radio(
            "Type de graphique", ["Waterfall plot", "Bar plot"], horizontal=True
        )

        fig, ax = plt.subplots(figsize=(9, 6))

        if type_graphique == "Waterfall plot":
            shap.plots.waterfall(shap_values[0], max_display=12, show=False)
        else:
            shap.plots.bar(shap_values[0], max_display=12, show=False)

        fig = plt.gcf()  # Récupère la figure générée par SHAP
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True, use_container_width=True)

        st.caption(
            "Lecture : une valeur SHAP positive pousse la prédiction vers un risque de rejet plus élevé ; "
            "une valeur négative la pousse vers un risque plus faible."
        )
