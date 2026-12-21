"""
Dashboard de Détection de Fraude - Carte de Crédit
Projet CPMAI - Streamlit App (thème sombre, style cards)

Lance ce fichier avec : streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, roc_auc_score
)

# ----------------------------------------------------------------
# Thème matplotlib global (texte clair sur fond sombre, partout)
# ----------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "#12141C",
    "axes.facecolor": "#12141C",
    "savefig.facecolor": "#12141C",
    "axes.edgecolor": "#3A3F4E",
    "axes.labelcolor": "#E8EAF0",
    "xtick.color": "#C7CDD9",
    "ytick.color": "#C7CDD9",
    "text.color": "#E8EAF0",
    "axes.titlecolor": "#FFFFFF",
    "legend.facecolor": "#1B1E29",
    "legend.edgecolor": "#3A3F4E",
    "legend.labelcolor": "#E8EAF0",
    "grid.color": "#2A2D3A",
})

# ----------------------------------------------------------------
# Configuration de la page
# ----------------------------------------------------------------
st.set_page_config(
    page_title="FraudGuard - Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# ----------------------------------------------------------------
# CSS custom (thème sombre + cards)
# ----------------------------------------------------------------
st.markdown("""
<style>
    header[data-testid="stHeader"] {
        background-color: #12141C;
    }
    header[data-testid="stHeader"] * {
        color: #E8EAF0 !important;
    }
    .stApp {
        background-color: #12141C;
        color: #E8EAF0;
    }
    .block-container {
        padding-top: 2rem;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B0D13;
        border-right: 1px solid #2A2D3A;
    }
    section[data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] label span {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #2A2D3A !important;
    }
    .header-banner {
        padding: 1.4rem 1.8rem;
        background: linear-gradient(120deg, #7B2FF7, #F72585);
        border-radius: 16px;
        margin-bottom: 1.8rem;
    }
    .header-banner h1 {
        color: white; margin: 0; font-size: 1.7rem; font-weight: 700;
    }
    .header-banner p {
        color: #F0DFFF; margin: 0.3rem 0 0 0; font-size: 0.9rem;
    }
    .kpi-card {
        background-color: #1B1E29;
        border: 1px solid #2A2D3A;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .kpi-icon {
        width: 42px; height: 42px; border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.3rem; margin-bottom: 0.6rem;
    }
    .kpi-value { font-size: 1.6rem; font-weight: 700; color: white; margin: 0; }
    .kpi-label { font-size: 0.8rem; color: #9099AC; margin: 0.2rem 0 0 0; }
    .section-title {
        font-size: 1.1rem; font-weight: 600; color: #E8EAF0;
        margin: 1.6rem 0 0.8rem 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown(
    """
    <div class="header-banner">
        <h1>🛡️ FraudGuard — Détection de Fraude par Carte de Crédit</h1>
        <p>Projet CPMAI · Machine Learning · Données transactionnelles générées (variables interprétables)</p>
    </div>
    """,
    unsafe_allow_html=True
)

DATA_DIR = "dashboard_files"

ICON_COLORS = ["#F72585", "#7B2FF7", "#3A86FF", "#06D6A0", "#FFB703"]

def kpi_card(col, icon, value, label, color_idx=0):
    color = ICON_COLORS[color_idx % len(ICON_COLORS)]
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon" style="background-color:{color}22; color:{color};">{icon}</div>
                <p class="kpi-value">{value}</p>
                <p class="kpi-label">{label}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ----------------------------------------------------------------
# Chargement des ressources
# ----------------------------------------------------------------
@st.cache_resource
def load_models():
    models = {}
    for name in ["lr", "rf", "xgb"]:
        with open(f"{DATA_DIR}/model_{name}.pkl", "rb") as f:
            models[name] = pickle.load(f)
    return models


@st.cache_data
def load_test_data():
    X_test = pd.read_csv(f"{DATA_DIR}/X_test.csv")
    y_test = pd.read_csv(f"{DATA_DIR}/y_test.csv").squeeze()
    return X_test, y_test


try:
    models = load_models()
    X_test, y_test = load_test_data()
    DATA_LOADED = True
except FileNotFoundError:
    DATA_LOADED = False

MODEL_LABELS = {
    "lr": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost"
}

# ----------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------
st.sidebar.markdown("## FraudGuard")
page = st.sidebar.radio(
    "Section",
    ["Vue d'ensemble", "Prédiction en direct", "Explicabilité (SHAP)"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Projet** : Détection de fraude par carte de crédit\n\n"
    "**Méthodologie** : CPMAI\n\n"
    "**Dataset** : données générées, variables interprétables"
)

if not DATA_LOADED:
    st.error(
        f"Fichiers introuvables dans `{DATA_DIR}/`. "
        "Assure-toi d'avoir exécuté la cellule de sauvegarde dans Colab "
        "et d'avoir uploadé le dossier `dashboard_files/` à côté de ce script."
    )
    st.stop()

# ==================================================================
# PAGE 1 — Vue d'ensemble
# ==================================================================
if page == "Vue d'ensemble":

    metrics_summary = []
    for key, label in MODEL_LABELS.items():
        model = models[key]
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        report = classification_report(y_test, y_pred, output_dict=True)
        metrics_summary.append({
            "key": key, "Modèle": label, "AUC": auc,
            "Précision (Fraude)": report["1"]["precision"],
            "Rappel (Fraude)": report["1"]["recall"],
            "F1 (Fraude)": report["1"]["f1-score"]
        })
    df_summary = pd.DataFrame(metrics_summary)
    best_row = df_summary.loc[df_summary["AUC"].idxmax()]

    left, right = st.columns([2, 1])

    with left:
        st.markdown('<p class="section-title">Modèles entraînés</p>', unsafe_allow_html=True)
        kcols = st.columns(3)
        icons = ["📈", "🌳", "⚡"]
        for i, row in df_summary.iterrows():
            kpi_card(
                kcols[i], icons[i],
                f"{row['AUC']:.1%}",
                f"{row['Modèle']} · AUC",
                color_idx=i
            )

    with right:
        st.markdown('<p class="section-title">Score du meilleur modèle</p>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=best_row["AUC"] * 100,
            number={"suffix": "%", "font": {"color": "white", "size": 40}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#9099AC"},
                "bar": {"color": "#F72585"},
                "bgcolor": "#1B1E29",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60], "color": "#2A2D3A"},
                    {"range": [60, 85], "color": "#3A2D4A"},
                    {"range": [85, 100], "color": "#4A2050"},
                ],
            },
            title={"text": f"AUC — {best_row['Modèle']}", "font": {"color": "#9099AC", "size": 14}}
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=260,
            margin=dict(l=20, r=20, t=50, b=10),
            font={"color": "#E8EAF0"}
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown('<p class="section-title">Détail — meilleur modèle</p>', unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)
    kpi_card(d1, "🎯", f"{best_row['Précision (Fraude)']:.0%}", "Précision (Fraude)", 1)
    kpi_card(d2, "📡", f"{best_row['Rappel (Fraude)']:.0%}", "Rappel (Fraude)", 2)
    kpi_card(d3, "⚖️", f"{best_row['F1 (Fraude)']:.0%}", "F1-score (Fraude)", 3)
    kpi_card(d4, "🧾", f"{len(X_test):,}", "Transactions testées", 4)

    st.markdown("### Tableau récapitulatif")
    st.dataframe(
        df_summary.drop(columns="key").style.format({
            "AUC": "{:.3f}", "Précision (Fraude)": "{:.3f}",
            "Rappel (Fraude)": "{:.3f}", "F1 (Fraude)": "{:.3f}"
        }),
        use_container_width=True
    )

    roc_col, donut_col = st.columns([2, 1])

    with roc_col:
        st.markdown("### Courbe ROC comparée")
        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("#12141C")
        ax.set_facecolor("#12141C")
        palette = ["#3A86FF", "#F72585", "#06D6A0"]
        for i, (key, label) in enumerate(MODEL_LABELS.items()):
            model = models[key]
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", color=palette[i], linewidth=2)
        ax.plot([0, 1], [0, 1], linestyle="--", color="#555")
        ax.set_xlabel("False Positive Rate", color="#E8EAF0")
        ax.set_ylabel("True Positive Rate (Recall)", color="#E8EAF0")
        ax.tick_params(colors="#9099AC")
        for spine in ax.spines.values():
            spine.set_color("#2A2D3A")
        ax.legend(facecolor="#1B1E29", labelcolor="#E8EAF0")
        ax.grid(True, color="#2A2D3A")
        st.pyplot(fig)

    with donut_col:
        st.markdown("### Répartition (test set)")
        n_normal = int((y_test == 0).sum())
        n_fraud = int((y_test == 1).sum())
        fig_donut = go.Figure(go.Pie(
            labels=["Normal", "Fraude"],
            values=[n_normal, n_fraud],
            hole=0.65,
            marker=dict(colors=["#3A86FF", "#F72585"]),
            textinfo="percent"
        ))
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=320,
            showlegend=True,
            legend=dict(font=dict(color="#E8EAF0")),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown("### Matrice de confusion par modèle")
    selected_model = st.selectbox(
        "Choisir un modèle", list(MODEL_LABELS.keys()),
        format_func=lambda k: MODEL_LABELS[k]
    )
    model = models[selected_model]
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig2, ax2 = plt.subplots(figsize=(5, 4))
    fig2.patch.set_facecolor("#12141C")
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="rocket",
        xticklabels=["Normal", "Fraud"],
        yticklabels=["Normal", "Fraud"],
        ax=ax2, cbar=False, annot_kws={"color": "white"}
    )
    ax2.set_xlabel("Predicted Label", color="#E8EAF0")
    ax2.set_ylabel("True Label", color="#E8EAF0")
    ax2.tick_params(colors="#9099AC")
    ax2.set_title(f"Confusion Matrix - {MODEL_LABELS[selected_model]}", color="#E8EAF0")
    st.pyplot(fig2)

# ==================================================================
# PAGE 2 — Prédiction en direct
# ==================================================================
elif page == "Prédiction en direct":
    st.markdown('<p class="section-title">Prédiction en direct</p>', unsafe_allow_html=True)

    model_choice = st.selectbox(
        "Modèle à utiliser",
        list(MODEL_LABELS.keys()),
        format_func=lambda k: MODEL_LABELS[k]
    )
    model = models[model_choice]

    input_mode = st.radio(
        "Méthode d'entrée",
        ["Choisir une transaction du jeu de test", "Uploader un CSV"]
    )

    if input_mode == "Choisir une transaction du jeu de test":
        idx = st.slider("Index de la transaction (jeu de test)", 0, len(X_test) - 1, 0)
        row = X_test.iloc[[idx]]
        true_label = y_test.iloc[idx]

        st.markdown("**Valeurs de la transaction sélectionnée :**")
        st.dataframe(row, use_container_width=True)

        if st.button("Prédire"):
            pred = model.predict(row)[0]
            prob = model.predict_proba(row)[0, 1]

            c1, c2, c3 = st.columns(3)
            kpi_card(c1, "🚨" if pred == 1 else "✅", "FRAUDE" if pred == 1 else "Normale", "Prédiction", 1 if pred == 1 else 2)
            kpi_card(c2, "📊", f"{prob:.1%}", "Probabilité de fraude", 3)
            kpi_card(c3, "🏷️", "Fraude" if true_label == 1 else "Normale", "Vraie étiquette", 4)

            if pred == true_label:
                st.success("Prédiction correcte ✅")
            else:
                st.warning("Prédiction incorrecte ⚠️")

    else:
        uploaded_file = st.file_uploader("Uploader un CSV avec les mêmes colonnes que X_test", type="csv")
        if uploaded_file is not None:
            new_data = pd.read_csv(uploaded_file)
            missing_cols = set(X_test.columns) - set(new_data.columns)
            if missing_cols:
                st.error(f"Colonnes manquantes : {missing_cols}")
            else:
                new_data = new_data[X_test.columns]
                preds = model.predict(new_data)
                probs = model.predict_proba(new_data)[:, 1]

                results = new_data.copy()
                results["Prédiction"] = np.where(preds == 1, "Fraude", "Normale")
                results["Probabilité"] = probs

                st.dataframe(results, use_container_width=True)
                n_fraud = (preds == 1).sum()
                st.info(f"{n_fraud} transaction(s) sur {len(preds)} détectée(s) comme frauduleuse(s).")

# ==================================================================
# PAGE 3 — Explicabilité SHAP
# ==================================================================
elif page == "Explicabilité (SHAP)":
    st.markdown('<p class="section-title">Explicabilité avec SHAP</p>', unsafe_allow_html=True)
    st.markdown("Analyse des features qui influencent le plus les prédictions du modèle.")

    try:
        import shap
    except ImportError:
        st.error("Le package `shap` n'est pas installé. Lance `pip install shap`.")
        st.stop()

    model_choice = st.selectbox(
        "Modèle à expliquer",
        ["rf", "xgb"],
        format_func=lambda k: MODEL_LABELS[k]
    )
    model = models[model_choice]

    n_samples = st.slider("Nombre de transactions à analyser (échantillon)", 50, 1000, 300, step=50)
    X_sample = X_test.sample(n_samples, random_state=42)

    with st.spinner("Calcul des valeurs SHAP..."):
        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(X_sample)

        # Normalise shap_values quelle que soit la version de la lib SHAP :
        # - liste de tableaux (une par classe) -> on garde la classe "fraude" (1)
        # - tableau 3D (n, features, n_classes) -> idem
        # - tableau 2D (n, features) -> déjà bon
        if isinstance(raw_shap, list):
            shap_values = raw_shap[1]
        elif hasattr(raw_shap, "ndim") and raw_shap.ndim == 3:
            shap_values = raw_shap[:, :, 1]
        else:
            shap_values = raw_shap

        # Normalise expected_value (valeur de base) de la même façon
        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev_arr = np.atleast_1d(ev)
            base_value = float(ev_arr[1]) if len(ev_arr) > 1 else float(ev_arr[0])
        else:
            base_value = float(ev)

    st.markdown("### Importance globale des features (SHAP summary plot)")
    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    fig = plt.gcf()
    fig.patch.set_facecolor("#12141C")
    for ax in fig.get_axes():
        ax.set_facecolor("#12141C")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Explication d'une transaction individuelle")
    idx = st.slider("Index dans l'échantillon", 0, n_samples - 1, 0)
    row = X_sample.iloc[[idx]]
    pred = model.predict(row)[0]
    prob = model.predict_proba(row)[0, 1]

    st.write(f"**Prédiction** : {'🚨 Fraude' if pred == 1 else '✅ Normale'} "
             f"(probabilité = {prob:.2%})")

    plt.figure(figsize=(10, 4))
    shap.plots.bar(
        shap.Explanation(
            values=shap_values[idx],
            base_values=base_value,
            data=row.values[0],
            feature_names=list(X_sample.columns)
        ),
        show=False
    )
    fig3 = plt.gcf()
    fig3.patch.set_facecolor("#12141C")
    for ax in fig3.get_axes():
        ax.set_facecolor("#12141C")
    st.pyplot(fig3)
    plt.close(fig3)

# ------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #8A97A8; font-size: 0.85rem; padding: 1rem 0;">
        Projet de stage — Détection de fraude par carte de crédit · Méthodologie CPMAI<br>
        Ines · ESPRIT
    </div>
    """,
    unsafe_allow_html=True
)
