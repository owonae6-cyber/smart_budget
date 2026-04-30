"""
Smart Budget — Collecte & Analyse Descriptive des Données Budgétaires
Backend : Supabase (PostgreSQL)
Stack   : Python 3.10+ · Streamlit · Pandas · Plotly · Scikit-Learn · Font Awesome 6
Run     : streamlit run test.py
"""

from __future__ import annotations

import io
import os
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# 0.  PAGE CONFIG  — must be the first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Budget",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
LOCAL_SAMPLE_PATH = BASE_DIR / "smart_budget_data.csv"
CSV_TEMPLATE_PATH = BASE_DIR / "data.csv"
DEFAULT_CITY = "Non renseigne"
TYPE_DEPENSE = "Depense"
TYPE_REVENU = "Revenu"
TX_COLUMNS = ["id", "date", "nom", "categorie", "description", "montant", "type", "ville"]

CATS_DEPENSE = [
    "Alimentation", "Logement", "Transport", "Sante", "Education",
    "Loisirs", "Vetements", "Technologie", "Epargne", "Autre",
]
CATS_REVENU = [
    "Salaire", "Freelance", "Investissements", "Location", "Prime", "Autre revenu",
]
MOIS_FR = {
    1: "Janvier", 2: "Fevrier", 3: "Mars", 4: "Avril", 5: "Mai", 6: "Juin",
    7: "Juillet", 8: "Aout", 9: "Septembre", 10: "Octobre", 11: "Novembre", 12: "Decembre",
}

PLOTLY_BG    = "#0d1e33"
PLOTLY_PAPER = "#0d1e33"
PLOTLY_FONT  = "#dde6f0"
LAYOUT_BASE  = dict(
    template="plotly_dark",
    paper_bgcolor=PLOTLY_PAPER,
    plot_bgcolor=PLOTLY_BG,
    font_color=PLOTLY_FONT,
    legend=dict(bgcolor=PLOTLY_BG),
    margin=dict(l=10, r=10, t=45, b=10),
)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def normalize_key(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value).strip())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.split()).casefold()


def clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())


COLUMN_ALIASES = {
    "id": "id",
    "date": "date",
    "nom": "nom",
    "name": "nom",
    "categorie": "categorie",
    "category": "categorie",
    "description": "description",
    "montant": "montant",
    "amount": "montant",
    "type": "type",
    "ville": "ville",
    "city": "ville",
}

TYPE_ALIASES = {
    "revenu": TYPE_REVENU,
    "revenue": TYPE_REVENU,
    "income": TYPE_REVENU,
    "salaire": TYPE_REVENU,
    "depense": TYPE_DEPENSE,
    "depenses": TYPE_DEPENSE,
    "expense": TYPE_DEPENSE,
    "expenses": TYPE_DEPENSE,
}

CATEGORY_ALIASES = {
    "alimentation": "Alimentation",
    "logement": "Logement",
    "transport": "Transport",
    "sante": "Sante",
    "education": "Education",
    "loisirs": "Loisirs",
    "vetement": "Vetements",
    "vetements": "Vetements",
    "technologie": "Technologie",
    "epargne": "Epargne",
    "autre": "Autre",
    "salaire": "Salaire",
    "freelance": "Freelance",
    "investissement": "Investissements",
    "investissements": "Investissements",
    "location": "Location",
    "prime": "Prime",
    "autre revenu": "Autre revenu",
    "revenus divers": "Autre revenu",
}


def normalize_type(value: Any) -> str | None:
    return TYPE_ALIASES.get(normalize_key(value))


def normalize_category(value: Any, tx_type: str | None) -> str:
    raw = clean_text(value)
    normalized = CATEGORY_ALIASES.get(normalize_key(value))
    if normalized:
        return normalized
    if raw:
        return raw
    return "Autre revenu" if tx_type == TYPE_REVENU else "Autre"


def prepare_transactions_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return _empty_df()

    tmp = df.copy()
    tmp = tmp.rename(
        columns=lambda col: COLUMN_ALIASES.get(
            normalize_key(col),
            normalize_key(col).replace(" ", "_"),
        )
    )

    for col in TX_COLUMNS:
        if col not in tmp.columns:
            tmp[col] = pd.NA

    tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce")
    tmp["montant"] = pd.to_numeric(tmp["montant"], errors="coerce")
    tmp["type"] = tmp["type"].map(normalize_type)
    tmp["nom"] = tmp["nom"].map(clean_text)
    tmp["description"] = tmp["description"].map(clean_text)
    tmp["ville"] = tmp["ville"].map(clean_text).replace("", DEFAULT_CITY)
    tmp["categorie"] = tmp.apply(
        lambda row: normalize_category(row["categorie"], row["type"]),
        axis=1,
    )

    tmp = tmp.dropna(subset=["date", "montant", "type"]).copy()
    tmp = tmp[tmp["nom"] != ""]
    tmp = tmp[tmp["description"] != ""]

    tmp["montant"] = tmp["montant"].astype(float).round(2)
    tmp["id"] = pd.to_numeric(tmp["id"], errors="coerce").astype("Int64")

    return (
        tmp[TX_COLUMNS]
        .sort_values(["date", "nom", "categorie"], na_position="last")
        .reset_index(drop=True)
    )


def serialize_rows_for_db(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean_df = prepare_transactions_df(pd.DataFrame(rows))
    if clean_df.empty:
        return []

    records: list[dict[str, Any]] = []
    for row in clean_df.to_dict("records"):
        row.pop("id", None)
        row["date"] = pd.Timestamp(row["date"]).date().isoformat()
        row["montant"] = float(row["montant"])
        row["ville"] = row.get("ville") or DEFAULT_CITY
        records.append(row)
    return records


def read_csv_source(source: Any) -> pd.DataFrame:
    raw = source.read_bytes() if isinstance(source, Path) else source.getvalue()
    errors: list[str] = []
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=encoding)
        except Exception as exc:
            errors.append(f"{encoding}: {exc}")
    raise ValueError("Impossible de lire le CSV. " + " | ".join(errors))


@st.cache_data(show_spinner=False)
def load_local_demo_data() -> pd.DataFrame:
    if not LOCAL_SAMPLE_PATH.exists():
        return _empty_df()
    try:
        return prepare_transactions_df(read_csv_source(LOCAL_SAMPLE_PATH))
    except Exception:
        return _empty_df()


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SUPABASE CONNECTION
# ─────────────────────────────────────────────────────────────────────────────
def _get_config_value(*keys: str) -> str | None:
    for key in keys:
        try:
            value = st.secrets[key]
        except Exception:
            value = os.getenv(key)
        if value:
            return str(value).strip()
    return None


@st.cache_resource(show_spinner=False)
def _create_supabase_client(url: str, key: str):
    from supabase import create_client  # type: ignore

    return create_client(url, key)


def get_supabase_client() -> tuple[Any | None, str]:
    url = _get_config_value("SUPABASE_URL")
    key = _get_config_value("SUPABASE_KEY", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_ANON_KEY")

    if not url or not key:
        return None, (
            "Ajoutez `SUPABASE_URL` et `SUPABASE_KEY` "
            "(ou `SUPABASE_SERVICE_ROLE_KEY` / `SUPABASE_ANON_KEY`) "
            "dans `.streamlit/secrets.toml`."
        )

    try:
        return _create_supabase_client(url, key), ""
    except ModuleNotFoundError:
        return None, "Le package `supabase` n'est pas installé. Exécutez `pip install -r requirements.txt`."
    except Exception as exc:
        return None, f"Connexion Supabase impossible : {exc}"


def fetch_data() -> pd.DataFrame:
    """Load all transactions from Supabase and return a clean DataFrame."""
    client, reason = get_supabase_client()
    if client is None:
        demo_df = load_local_demo_data()
        st.session_state["_data_source"] = "local_demo" if not demo_df.empty else "local_empty"
        st.session_state["_supabase_reason"] = reason
        return demo_df
    try:
        response = client.table("transactions").select("*").order("date", desc=False).execute()
        rows = response.data or []
        st.session_state["_supabase_reason"] = ""
        if not rows:
            st.session_state["_data_source"] = "supabase_empty"
            return _empty_df()
        st.session_state["_data_source"] = "supabase"
        return prepare_transactions_df(pd.DataFrame(rows))
    except Exception as exc:
        demo_df = load_local_demo_data()
        st.session_state["_data_source"] = "local_demo" if not demo_df.empty else "local_empty"
        st.session_state["_supabase_reason"] = f"Lecture Supabase impossible : {exc}"
        return demo_df


def insert_row(row: dict) -> bool:
    """Insert one transaction into Supabase. Returns True on success."""
    payload = serialize_rows_for_db([row])
    if not payload:
        st.error("La transaction contient des valeurs invalides.")
        return False

    client, reason = get_supabase_client()
    if client is None:
        st.error(f"Enregistrement désactivé. {reason}")
        return False
    try:
        client.table("transactions").insert(payload[0]).execute()
        return True
    except Exception as exc:
        st.error(f"Erreur lors de l'enregistrement : {exc}")
        return False


def insert_bulk(rows: list[dict]) -> bool:
    """Insert multiple transactions. Returns True on success."""
    payload = serialize_rows_for_db(rows)
    if not payload:
        st.error("Aucune ligne exploitable à importer.")
        return False

    client, reason = get_supabase_client()
    if client is None:
        st.error(f"Importation désactivée. {reason}")
        return False
    try:
        client.table("transactions").insert(payload).execute()
        return True
    except Exception as exc:
        st.error(f"Erreur lors de l'importation : {exc}")
        return False


def delete_row(row_id: int) -> bool:
    """Delete a transaction by id."""
    client, reason = get_supabase_client()
    if client is None:
        st.error(f"Suppression désactivée. {reason}")
        return False
    try:
        client.table("transactions").delete().eq("id", row_id).execute()
        return True
    except Exception as exc:
        st.error(f"Erreur lors de la suppression : {exc}")
        return False


def _empty_df() -> pd.DataFrame:
    return pd.DataFrame(columns=TX_COLUMNS)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def reload() -> None:
    """Clear cached data and rerun."""
    st.cache_data.clear()
    if "df" in st.session_state:
        del st.session_state["df"]
    st.rerun()


def get_df() -> pd.DataFrame:
    """Return df from session_state, fetching from Supabase if needed."""
    if "df" not in st.session_state:
        st.session_state["df"] = fetch_data()
    return st.session_state["df"]


def zscore_safe(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    std = s.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Build a robust monthly Revenu/Depense/Solde/Taux summary."""
    if df.empty:
        return pd.DataFrame(columns=["Mois","Revenu","Depense","Solde","Taux Epargne (%)"])
    tmp = df.copy()
    tmp["Mois"] = tmp["date"].dt.to_period("M").astype(str)
    rev = tmp[tmp["type"]=="Revenu"].groupby("Mois")["montant"].sum().rename("Revenu")
    dep = tmp[tmp["type"]=="Depense"].groupby("Mois")["montant"].sum().rename("Depense")
    ms  = pd.concat([rev, dep], axis=1).fillna(0.0).reset_index()
    ms["Revenu"]  = ms["Revenu"].round(0).astype(int)
    ms["Depense"] = ms["Depense"].round(0).astype(int)
    ms["Solde"]   = ms["Revenu"] - ms["Depense"]
    ms["Taux Epargne (%)"] = ms.apply(
        lambda r: round(r["Solde"] / r["Revenu"] * 100, 1) if r["Revenu"] > 0 else 0.0,
        axis=1,
    )
    return ms.sort_values("Mois", ascending=False).reset_index(drop=True)


def needs_more_data(n: int, minimum: int, label: str = "analyses") -> bool:
    """Show an info banner and return True when data is insufficient."""
    if n < minimum:
        st.info(
            f"Données insuffisantes pour les {label}. "
            f"Minimum requis : **{minimum}** enregistrements (actuellement {n})."
        )
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# 3.  STYLES
# ─────────────────────────────────────────────────────────────────────────────
def inject_styles() -> None:
    st.markdown("""
    <link rel="stylesheet"
          href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css"
          crossorigin="anonymous"/>
    <link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500;600&display=swap"
          rel="stylesheet"/>
    <style>
    html,body,[data-testid="stAppViewContainer"],
    [data-testid="stMain"],section.main {
        background:#060d1a !important; color:#dde6f0 !important;
        font-family:'DM Sans',sans-serif !important;
    }
    .block-container {
        padding-top:1.2rem !important;
        padding-bottom:2.5rem !important;
        max-width:1440px !important;
    }
    [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#0a1628 0%,#060d1a 100%) !important;
        border-right:1px solid #1a2d4a;
    }
    [data-testid="stSidebar"] * { color:#8ba3bf !important; }
    [data-testid="stSidebar"] .stRadio label { font-size:.9rem !important; }
    .stTextInput input,.stNumberInput input,
    .stSelectbox>div>div,.stDateInput input,.stTextArea textarea {
        background:#0d1e33 !important; color:#dde6f0 !important;
        border:1px solid #1e3555 !important; border-radius:.6rem !important;
        font-family:'DM Sans',sans-serif !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        background:#0d1e33; border-radius:.8rem; padding:.3rem; gap:.2rem;
    }
    .stTabs [data-baseweb="tab"] {
        color:#6a8aaa !important; border-radius:.5rem;
        font-family:'DM Sans',sans-serif; font-weight:500; font-size:.88rem;
    }
    .stTabs [aria-selected="true"] {
        background:linear-gradient(135deg,#0077ff,#00c8ff) !important;
        color:#fff !important;
    }
    .stButton>button {
        background:linear-gradient(135deg,#0077ff,#00c8ff) !important;
        color:#fff !important; border:none !important; border-radius:.6rem !important;
        font-family:'DM Sans',sans-serif !important; font-weight:600 !important;
        transition:all .2s;
    }
    .stButton>button:hover { opacity:.88 !important; transform:translateY(-1px); }
    [data-testid="stDownloadButton"]>button {
        background:#0d1e33 !important; color:#8ba3bf !important;
        border:1px solid #1e3555 !important; border-radius:.6rem !important;
    }
    .stDataFrame { background:#0d1e33 !important; border-radius:.8rem; }
    hr { border-color:#1a2d4a !important; }
    ::-webkit-scrollbar { width:5px; height:5px; }
    ::-webkit-scrollbar-track { background:#060d1a; }
    ::-webkit-scrollbar-thumb { background:#1e3555; border-radius:3px; }
    [data-testid="stAlert"] { border-radius:.8rem !important; }
    .sb-card {
        background:#0d1e33; border:1px solid #1a2d4a;
        border-radius:1rem; padding:1.3rem 1.5rem;
    }
    .sb-card-blue  { border-left:4px solid #00c8ff; }
    .sb-card-green { border-left:4px solid #00e896; }
    .sb-card-red   { border-left:4px solid #ff4d6d; }
    .sb-card-gold  { border-left:4px solid #ffd166; }
    .sb-card-purple{ border-left:4px solid #a78bfa; }
    .sb-sec {
        display:flex; align-items:center; gap:.65rem;
        font-family:'Syne',sans-serif; font-size:1.05rem; font-weight:700;
        color:#dde6f0; margin:1.2rem 0 .9rem;
    }
    .sb-header {
        background:linear-gradient(100deg,#0a1628,#0d2040,#081830);
        border:1px solid #1a2d4a;
        border-radius:1.2rem;
        padding:1rem 1.6rem;
        margin-bottom:1.4rem;
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:1rem;
        flex-wrap:wrap;
        box-shadow:0 4px 30px rgba(0,80,200,.12);
    }
    .sb-header-main {
        display:flex;
        align-items:center;
        gap:1rem;
        min-width:0;
    }
    .sb-header-badges {
        display:flex;
        gap:.9rem;
        align-items:center;
        justify-content:flex-end;
        flex-wrap:wrap;
    }
    .sb-kpi-grid {
        display:grid;
        grid-template-columns:repeat(5,minmax(0,1fr));
        gap:.9rem;
        margin-bottom:1rem;
    }
    .sb-inline-note {
        background:rgba(0,119,255,.08);
        border:1px solid rgba(0,200,255,.22);
        color:#8ba3bf;
        border-radius:.9rem;
        padding:.95rem 1rem;
        margin-bottom:1rem;
        font-size:.84rem;
    }
    @media (max-width: 1200px) {
        .sb-kpi-grid { grid-template-columns:repeat(3,minmax(0,1fr)); }
    }
    @media (max-width: 900px) {
        .sb-kpi-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
        [data-testid="stHorizontalBlock"] { gap:.75rem !important; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            min-width:100% !important;
            flex:1 1 100% !important;
        }
    }
    @media (max-width: 680px) {
        .sb-header { padding:1rem; }
        .sb-header-main, .sb-header-badges { width:100%; }
        .sb-header-badges { justify-content:flex-start; }
        .sb-kpi-grid { grid-template-columns:1fr; }
        .stTabs [data-baseweb="tab-list"] {
            overflow-x:auto;
            white-space:nowrap;
            scrollbar-width:none;
        }
        .stButton>button, [data-testid="stDownloadButton"]>button {
            width:100%;
        }
    }
    </style>
    """, unsafe_allow_html=True)


def sec(icon: str, color: str, text: str) -> None:
    st.markdown(
        f'<div class="sb-sec"><i class="fas {icon}" style="color:{color}"></i>{text}</div>',
        unsafe_allow_html=True,
    )


def kpi_card(icon: str, label: str, value: str, color: str,
             sub: str = "", accent: str = "blue") -> str:
    sub_html = (
        f'<div style="font-size:.7rem;color:#3d5a7a;margin-top:.25rem;">{sub}</div>'
        if sub else ""
    )
    return f"""
    <div class="sb-card sb-card-{accent}">
        <div style="display:flex;align-items:center;gap:.55rem;margin-bottom:.65rem;">
            <div style="background:{color}18;width:32px;height:32px;border-radius:.55rem;
                        display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                <i class="fas {icon}" style="color:{color};font-size:.85rem;"></i>
            </div>
            <span style="font-size:.68rem;color:#4d6a8a;font-weight:600;
                         text-transform:uppercase;letter-spacing:.07em;">{label}</span>
        </div>
        <div style="font-family:'Syne',sans-serif;font-size:1.45rem;
                    font-weight:800;color:{color};line-height:1.1;">{value}</div>
        {sub_html}
    </div>"""


def format_fcfa(value: float) -> str:
    amount = float(value or 0)
    abs_amount = abs(amount)
    if abs_amount >= 1_000_000:
        return f"{amount / 1_000_000:.2f}M FCFA"
    if abs_amount >= 1_000:
        return f"{amount / 1_000:.1f}k FCFA"
    return f"{amount:,.0f} FCFA"


# ─────────────────────────────────────────────────────────────────────────────
# 4.  HEADER
# ─────────────────────────────────────────────────────────────────────────────
def render_header(df: pd.DataFrame) -> None:
    n_tx = len(df)
    if n_tx == 0:
        balance, s_color, s_icon, s_text = 0, "#8ba3bf", "fa-circle-minus", "Aucune donnée"
    else:
        total_rev = df[df["type"] == "Revenu"]["montant"].sum()
        total_dep = df[df["type"] == "Depense"]["montant"].sum()
        balance   = total_rev - total_dep
        s_color   = "#00e896" if balance >= 0 else "#ff4d6d"
        s_icon    = "fa-circle-check" if balance >= 0 else "fa-circle-xmark"
        s_text    = "Solvable" if balance >= 0 else "Déficitaire"

    st.markdown(f"""
    <div class="sb-header">
        <div class="sb-header-main">
            <div style="background:linear-gradient(135deg,#0077ff,#00c8ff);
                        width:46px; height:46px; border-radius:.9rem;
                        display:flex; align-items:center; justify-content:center;
                        box-shadow:0 4px 14px rgba(0,120,255,.35); flex-shrink:0;">
                <i class="fas fa-brain" style="color:white;font-size:1.25rem;"></i>
            </div>
            <div>
                <h1 style="margin:0;font-family:'Syne',sans-serif;font-size:1.65rem;
                           font-weight:800;
                           background:linear-gradient(90deg,#00c8ff,#0077ff,#00e896);
                           -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                    Smart Budget
                </h1>
                <p style="margin:0;font-size:.7rem;color:#3d5a7a;letter-spacing:.06em;
                          text-transform:uppercase;">
                    Collecte &amp; Analyse Descriptive — TP INF232 EC2
                </p>
            </div>
        </div>
        <div class="sb-header-badges">
            <div style="text-align:center;padding:.45rem .85rem;
                        background:#060d1a;border-radius:.7rem;border:1px solid #1a2d4a;">
                <div style="font-size:.62rem;color:#3d5a7a;text-transform:uppercase;
                            letter-spacing:.06em;">Transactions</div>
                <div style="font-size:1.05rem;font-weight:700;color:#00c8ff;">{n_tx:,}</div>
            </div>
            <div style="display:flex; align-items:center; gap:.45rem;
                        background:#060d1a; padding:.45rem 1rem;
                        border-radius:2rem; border:1px solid #1a2d4a;">
                <i class="fas {s_icon}"
                   style="color:{s_color};filter:drop-shadow(0 0 5px {s_color});
                          font-size:.82rem;"></i>
                <span style="font-size:.8rem;color:{s_color};font-weight:600;">
                    {s_text}
                </span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  KPI CARDS
# ─────────────────────────────────────────────────────────────────────────────
def render_kpis(df: pd.DataFrame, sel_month: str) -> None:
    # Global
    total_rev = df[df["type"] == "Revenu"]["montant"].sum() if not df.empty else 0
    total_dep = df[df["type"] == "Depense"]["montant"].sum() if not df.empty else 0
    balance   = total_rev - total_dep

    # Period filter
    if not df.empty and sel_month != "Tous":
        mdf = df[df["date"].dt.to_period("M").astype(str) == sel_month]
    else:
        mdf = df

    m_rev  = mdf[mdf["type"] == "Revenu"]["montant"].sum()  if not mdf.empty else 0
    m_dep  = mdf[mdf["type"] == "Depense"]["montant"].sum() if not mdf.empty else 0
    s_rate = (m_rev - m_dep) / m_rev * 100 if m_rev > 0 else 0.0
    n_contrib = mdf["nom"].nunique() if not mdf.empty else 0

    bal_c  = "#00e896" if balance >= 0 else "#ff4d6d"
    rate_c = "#00e896" if s_rate >= 20 else ("#ffd166" if s_rate >= 10 else "#ff4d6d")

    cards = [
        kpi_card(
            "fa-scale-balanced",
            "Solde Global",
            format_fcfa(balance),
            bal_c,
            "Depuis le debut",
            "green" if balance >= 0 else "red",
        ),
        kpi_card("fa-arrow-trend-up", "Revenus", format_fcfa(m_rev), "#00c8ff", sel_month, "blue"),
        kpi_card("fa-arrow-trend-down", "Depenses", format_fcfa(m_dep), "#ff4d6d", sel_month, "red"),
        kpi_card(
            "fa-piggy-bank",
            "Taux d'Epargne",
            f"{s_rate:.1f} %",
            rate_c,
            "Objectif >= 20 %",
            "green" if s_rate >= 20 else "gold",
        ),
        kpi_card("fa-users", "Contributeurs", str(n_contrib), "#a78bfa", "Utilisateurs actifs", "purple"),
    ]
    st.markdown(f'<div class="sb-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  PAGE — COLLECTE DES DONNÉES
# ─────────────────────────────────────────────────────────────────────────────
def page_collecte(df: pd.DataFrame) -> None:
    sec("fa-database","#00c8ff","Collecte des Données Budgétaires")

    client, reason = get_supabase_client()
    can_write = client is not None
    if not can_write:
        st.markdown(f"""
        <div class="sb-inline-note">
            <strong style="color:#dde6f0;">Mode démo local actif.</strong><br>
            Les graphiques utilisent <code>smart_budget_data.csv</code>. La saisie,
            l'import CSV et la suppression resteront en lecture seule tant que Supabase
            n'est pas configuré.<br>
            <span style="color:#6a8aaa;">{reason}</span>
        </div>
        """, unsafe_allow_html=True)

    tab_add, tab_imp, tab_hist, tab_del = st.tabs([
        "  Saisie manuelle  ",
        "  Import CSV  ",
        "  Historique  ",
        "  Supprimer  ",
    ])

    # ── Saisie manuelle ──────────────────────────────────────────────────────
    with tab_add:
        st.markdown('<div class="sb-card sb-card-blue" style="margin-bottom:1rem;">',
                    unsafe_allow_html=True)
        st.markdown("**Formulaire de saisie d'une transaction**")

        with st.form("form_saisie", clear_on_submit=True):
            r1a, r1b, r1c = st.columns(3)
            with r1a:
                t_nom   = st.text_input("Nom complet *", placeholder="Prenom NOM")
            with r1b:
                t_date  = st.date_input("Date *", value=datetime.today())
            with r1c:
                t_ville = st.text_input("Ville", placeholder="Ex: Yaounde")

            r2a, r2b = st.columns(2)
            with r2a:
                t_type = st.selectbox("Type *", ["Depense", "Revenu"])
            with r2b:
                t_montant = st.number_input("Montant (FCFA) *",
                                            min_value=1.0, step=500.0, format="%.0f")

            r3a, r3b = st.columns(2)
            with r3a:
                cats  = CATS_DEPENSE if t_type == "Depense" else CATS_REVENU
                t_cat = st.selectbox("Catégorie *", cats)
            with r3b:
                t_desc = st.text_input("Description *", placeholder="Décrivez la transaction")

            submitted = st.form_submit_button(
                "Enregistrer la transaction",
                disabled=not can_write,
            )
            if submitted:
                errors: list[str] = []
                if not t_nom.strip():  errors.append("Nom complet requis.")
                if not t_desc.strip(): errors.append("Description requise.")
                if t_montant <= 0:     errors.append("Montant invalide.")
                if errors:
                    for e in errors: st.error(e)
                else:
                    row = {
                        "date":        str(t_date),
                        "nom":         t_nom.strip(),
                        "categorie":   t_cat,
                        "description": t_desc.strip(),
                        "montant":     float(round(t_montant, 2)),
                        "type":        t_type,
                        "ville":       t_ville.strip() or "Non renseigne",
                    }
                    if insert_row(row):
                        st.success(f"Transaction de **{t_nom.strip()}** enregistrée.")
                        reload()

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Import CSV ───────────────────────────────────────────────────────────
    with tab_imp:
        st.markdown("""
        <div class="sb-card sb-card-blue" style="font-size:.85rem;
                    color:#8ba3bf;margin-bottom:1rem;">
            <strong style="color:#dde6f0;">
                <i class="fas fa-circle-info"
                   style="color:#00c8ff;margin-right:.4rem;"></i>
                Format CSV attendu
            </strong><br>
            Colonnes : <code style="color:#00c8ff;">
                date, nom, categorie, description, montant, type, ville
            </code><br>
            Format date : <code style="color:#00c8ff;">YYYY-MM-DD</code>
            &nbsp;|&nbsp;
            Type : <code style="color:#00c8ff;">Revenu</code>
            ou <code style="color:#00c8ff;">Depense</code>
        </div>
        """, unsafe_allow_html=True)

        template_bytes = (
            CSV_TEMPLATE_PATH.read_bytes()
            if CSV_TEMPLATE_PATH.exists()
            else b"date,nom,categorie,description,montant,type,ville\n"
        )
        st.download_button(
            "Telecharger le modele CSV",
            data=template_bytes,
            file_name="smart_budget_template.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Sélectionner un fichier CSV",
                                     type=["csv"], key="csv_up")
        if uploaded is not None:
            try:
                raw_imp = read_csv_source(uploaded)
                present_cols = {
                    COLUMN_ALIASES.get(normalize_key(col), normalize_key(col).replace(" ", "_"))
                    for col in raw_imp.columns
                }
                required = {"date", "nom", "categorie", "description", "montant", "type"}
                missing = required - present_cols
                if missing:
                    st.error(f"Colonnes manquantes : {', '.join(sorted(missing))}")
                else:
                    imp = prepare_transactions_df(raw_imp)
                    if imp.empty:
                        st.error("Aucune ligne valide trouvée.")
                    else:
                        dropped = max(len(raw_imp) - len(imp), 0)
                        preview = imp.copy()
                        preview["date"] = preview["date"].dt.strftime("%Y-%m-%d")
                        st.markdown(
                            f"**Aperçu — {len(imp)} ligne(s) valide(s)**"
                            + (f" · {dropped} ligne(s) ignorée(s)" if dropped else "")
                        )
                        st.dataframe(preview.head(10), width="stretch", hide_index=True)

                        st.session_state["_csv_pending"] = serialize_rows_for_db(
                            imp.to_dict("records")
                        )

                        if st.button(
                            "Confirmer l'importation",
                            key="btn_imp",
                            disabled=not can_write,
                        ):
                            pending = st.session_state.pop("_csv_pending", [])
                            if insert_bulk(pending):
                                st.success(f"{len(pending)} transaction(s) importée(s).")
                                reload()
            except Exception as exc:
                st.error(f"Erreur de lecture : {exc}")

    # ── Historique ───────────────────────────────────────────────────────────
    with tab_hist:
        if df.empty:
            st.info("Aucune transaction enregistrée pour l'instant.")
        else:
            fc1, fc2, fc3, fc4 = st.columns(4)
            with fc1:
                f_type = st.selectbox("Type", ["Tous","Revenu","Depense"], key="h_type")
            with fc2:
                cats   = ["Toutes"] + sorted(df["categorie"].dropna().unique().tolist())
                f_cat  = st.selectbox("Catégorie", cats, key="h_cat")
            with fc3:
                months = ["Tous"] + sorted(
                    df["date"].dt.to_period("M").astype(str).unique().tolist(), reverse=True)
                f_mois = st.selectbox("Mois", months, key="h_mois")
            with fc4:
                f_srch = st.text_input("Recherche (nom / description)", key="h_srch")

            fdf = df.copy()
            if f_type != "Tous":   fdf = fdf[fdf["type"] == f_type]
            if f_cat  != "Toutes": fdf = fdf[fdf["categorie"] == f_cat]
            if f_mois != "Tous":
                fdf = fdf[fdf["date"].dt.to_period("M").astype(str) == f_mois]
            if f_srch.strip():
                mask = (
                    fdf["nom"].astype(str).str.contains(f_srch, case=False, na=False)
                    | fdf["description"].astype(str).str.contains(f_srch, case=False, na=False)
                )
                fdf = fdf[mask]

            fdf = fdf.sort_values("date", ascending=False).head(300).copy()
            fdf["date"] = fdf["date"].dt.strftime("%Y-%m-%d")

            display_cols = [c for c in ["id","date","nom","categorie","description",
                                         "type","montant","ville"] if c in fdf.columns]
            fdf = fdf[display_cols]

            def col_type(v):
                if v == "Revenu":  return "color:#00e896;font-weight:700"
                if v == "Depense": return "color:#ff4d6d;font-weight:700"
                return ""

            styled = (fdf.style
                      .map(col_type, subset=["type"])
                      .format({"montant": "{:,.0f} FCFA"}))
            st.dataframe(styled, width="stretch", hide_index=True)
            st.caption(f"{len(fdf)} transaction(s) affichée(s) sur {len(df)} au total.")

            export_df = df.copy()
            export_df["date"] = export_df["date"].dt.strftime("%Y-%m-%d")
            csv_bytes = export_df.to_csv(index=False).encode("utf-8")
            st.download_button("Exporter toutes les données (CSV)",
                               data=csv_bytes,
                               file_name="smart_budget_export.csv",
                               mime="text/csv")

    # ── Supprimer ────────────────────────────────────────────────────────────
    with tab_del:
        if df.empty:
            st.info("Aucune transaction à supprimer.")
        else:
            st.markdown("""
            <div class="sb-card sb-card-red" style="font-size:.85rem;
                        color:#8ba3bf;margin-bottom:1rem;">
                <i class="fas fa-triangle-exclamation"
                   style="color:#ff4d6d;margin-right:.4rem;"></i>
                Entrez l'<strong style="color:#dde6f0;">ID</strong> de la transaction
                à supprimer (visible dans l'onglet Historique).
            </div>
            """, unsafe_allow_html=True)

            with st.form("form_delete", clear_on_submit=True):
                del_id = st.number_input("ID de la transaction", min_value=1,
                                          step=1, format="%d")
                confirmed = st.form_submit_button(
                    "Supprimer cette transaction",
                    disabled=not can_write,
                )
                if confirmed:
                    if delete_row(int(del_id)):
                        st.success(f"Transaction #{int(del_id)} supprimée.")
                        reload()


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PAGE — TABLEAU DE BORD
# ─────────────────────────────────────────────────────────────────────────────
def page_dashboard(df: pd.DataFrame, sel_month: str) -> None:
    sec("fa-gauge-high","#00c8ff","Vue d'Ensemble du Budget")

    mdf = df if sel_month == "Tous" else \
          df[df["date"].dt.to_period("M").astype(str) == sel_month]
    if mdf.empty:
        st.info("Aucune donnée disponible pour cette période.")
        return
    if sel_month == "Tous" and needs_more_data(len(df), 2, "graphiques"):
        return

    # ── Solde cumulé ────────────────────────────────────────────────────────
    daily = mdf.copy()
    daily["flux"] = daily.apply(
        lambda r: r["montant"] if r["type"] == "Revenu" else -r["montant"], axis=1)
    ds = daily.groupby("date")["flux"].sum().reset_index().sort_values("date")
    ds["Solde"] = ds["flux"].cumsum()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ds["date"], y=ds["Solde"], mode="lines",
        name="Solde", line=dict(color="#00c8ff", width=2.5),
        fill="tozeroy", fillcolor="rgba(0,200,255,.07)"))
    neg = ds[ds["Solde"] < 0]
    if not neg.empty:
        fig.add_trace(go.Scatter(x=neg["date"], y=neg["Solde"], mode="lines",
            name="Zone deficit", line=dict(color="#ff4d6d", width=2),
            fill="tozeroy", fillcolor="rgba(255,77,109,.1)"))
    fig.add_hline(y=0, line_dash="dot", line_color="#1e3555",
                  annotation_text="Equilibre", annotation_font_color="#3d5a7a")
    fig.update_layout(**LAYOUT_BASE, title="Evolution du Solde Cumulé",
                      height=300, xaxis_title="Date", yaxis_title="FCFA",
                      hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    # ── Revenus vs Dépenses par mois ────────────────────────────────────────
    df2 = df.copy()
    df2["Mois"] = df2["date"].dt.to_period("M").astype(str)
    rev_m = df2[df2["type"]=="Revenu"].groupby("Mois")["montant"].sum().rename("Revenus")
    dep_m = df2[df2["type"]=="Depense"].groupby("Mois")["montant"].sum().rename("Depenses")
    monthly = pd.concat([rev_m, dep_m], axis=1).fillna(0).reset_index()
    monthly = monthly.sort_values("Mois").tail(12)

    if not monthly.empty:
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=monthly["Mois"], y=monthly["Revenus"],
                              name="Revenus", marker_color="#00e896", opacity=.85))
        fig2.add_trace(go.Bar(x=monthly["Mois"], y=monthly["Depenses"],
                              name="Depenses", marker_color="#ff4d6d", opacity=.85))
        fig2.update_layout(**LAYOUT_BASE, barmode="group",
                           title="Revenus vs Depenses — 12 derniers mois", height=300)
        st.plotly_chart(fig2, width="stretch")

    # ── Donut + Villes ───────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        ebc = (mdf[mdf["type"]=="Depense"].groupby("categorie")["montant"]
               .sum().sort_values(ascending=False).reset_index())
        if not ebc.empty:
            fig3 = px.pie(ebc, values="montant", names="categorie", hole=.45,
                          template="plotly_dark",
                          title="Depenses par Categorie",
                          color_discrete_sequence=px.colors.qualitative.Bold)
            fig3.update_layout(paper_bgcolor=PLOTLY_PAPER, font_color=PLOTLY_FONT,
                               legend=dict(bgcolor=PLOTLY_BG), height=320,
                               margin=dict(l=10,r=10,t=40,b=10))
            st.plotly_chart(fig3, width="stretch")
    with c2:
        if "ville" in mdf.columns:
            vdf = (mdf[mdf["ville"].notna() & (mdf["ville"] != "")]
                   .groupby("ville")["montant"].sum()
                   .sort_values(ascending=False).head(8).reset_index())
            if not vdf.empty:
                fig4 = px.bar(vdf, x="montant", y="ville", orientation="h",
                              template="plotly_dark",
                              title="Volume Financier par Ville",
                              color="montant", color_continuous_scale="Blues")
                fig4.update_layout(paper_bgcolor=PLOTLY_PAPER, plot_bgcolor=PLOTLY_BG,
                                   font_color=PLOTLY_FONT, coloraxis_showscale=False,
                                   height=320, yaxis=dict(autorange="reversed"),
                                   margin=dict(l=10,r=10,t=40,b=10))
                st.plotly_chart(fig4, width="stretch")

    # ── Résumé mensuel ───────────────────────────────────────────────────────
    sec("fa-calendar-days","#00c8ff","Résumé Mensuel")
    ms = monthly_summary(df if sel_month == "Tous" else mdf)

    if ms.empty:
        st.info("Aucune donnée mensuelle disponible."); return

    si = ms.columns.get_loc("Solde")
    ri = ms.columns.get_loc("Taux Epargne (%)")

    def sty_ms(row):
        s = [""] * len(row)
        sc  = "#00e896" if row["Solde"] >= 0 else "#ff4d6d"
        rc2 = "#00e896" if row["Taux Epargne (%)"] >= 20 \
              else ("#ffd166" if row["Taux Epargne (%)"] >= 10 else "#ff4d6d")
        s[si] = f"color:{sc};font-weight:700"
        s[ri] = f"color:{rc2};font-weight:700"
        return s

    st.dataframe(
        ms.style.apply(sty_ms, axis=1)
          .format({"Revenu":"{:,}", "Depense":"{:,}", "Solde":"{:,}"}),
        width="stretch", hide_index=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 8.  PAGE — ANALYSE DESCRIPTIVE
# ─────────────────────────────────────────────────────────────────────────────
def page_descriptive(df: pd.DataFrame, sel_month: str) -> None:
    sec("fa-chart-bar","#a78bfa","Analyse Descriptive Complète")

    if needs_more_data(len(df), 5, "l'analyse descriptive"):
        return

    mdf = df if sel_month == "Tous" else \
          df[df["date"].dt.to_period("M").astype(str) == sel_month]
    expenses = mdf[mdf["type"] == "Depense"]["montant"]
    revenues = mdf[mdf["type"] == "Revenu"]["montant"]

    if expenses.empty and revenues.empty:
        st.info("Aucune donnée pour cette période."); return

    # ── Statistiques descriptives ────────────────────────────────────────────
    sec("fa-table-cells","#00c8ff","Statistiques Descriptives")
    idx_map = {"count":"N","mean":"Moyenne","std":"Ecart-type",
               "min":"Min","25%":"Q1","50%":"Mediane","75%":"Q3","max":"Max"}

    c1, c2, c3 = st.columns(3)
    for col, series, title in [
        (c1, mdf["montant"], "Global"),
        (c2, expenses,       "Depenses"),
        (c3, revenues,       "Revenus"),
    ]:
        with col:
            st.markdown(f"**{title}**")
            if series.empty:
                st.caption("Aucune donnée.")
                continue
            desc = series.describe()
            d    = pd.DataFrame({
                "Indicateur": [idx_map.get(i, i) for i in desc.index],
                "Valeur (FCFA)": desc.values.round(0),
            })
            st.dataframe(d, width="stretch", hide_index=True)

    # ── Distributions ────────────────────────────────────────────────────────
    if not expenses.empty:
        sec("fa-chart-area","#00e896","Distributions")
        d1, d2 = st.columns(2)
        with d1:
            fig = px.histogram(expenses, nbins=min(40, max(5, len(expenses))),
                template="plotly_dark", title="Distribution des Depenses",
                labels={"value":"Montant (FCFA)","count":"Frequence"},
                color_discrete_sequence=["#0077ff"])
            fig.update_layout(**LAYOUT_BASE, showlegend=False, height=300)
            st.plotly_chart(fig, width="stretch")
        with d2:
            fig2 = px.box(mdf, x="type", y="montant", color="type",
                template="plotly_dark", title="Boites a Moustaches par Type",
                color_discrete_map={"Revenu":"#00e896","Depense":"#ff4d6d"})
            fig2.update_layout(**LAYOUT_BASE, showlegend=False, height=300)
            st.plotly_chart(fig2, width="stretch")

        # Violin + Scatter mensuel
        top5 = (mdf[mdf["type"]=="Depense"]["categorie"]
                .value_counts().head(5).index.tolist())
        vdf  = mdf[mdf["categorie"].isin(top5)]
        d3, d4 = st.columns(2)
        with d3:
            if not vdf.empty and len(top5) > 0:
                fig3 = px.violin(vdf, y="montant", x="categorie", color="categorie",
                    template="plotly_dark", title="Violin — Top 5 Categories",
                    color_discrete_sequence=px.colors.qualitative.Bold)
                fig3.update_layout(**LAYOUT_BASE, showlegend=False, height=300)
                st.plotly_chart(fig3, width="stretch")
        with d4:
            tmp2 = mdf.copy()
            tmp2["mois_num"] = tmp2["date"].dt.month
            agg = (tmp2[tmp2["type"]=="Depense"]
                   .groupby("mois_num")["montant"].mean().reset_index())
            if not agg.empty:
                agg["mois_label"] = agg["mois_num"].map(lambda m: MOIS_FR.get(m, str(m)))
                fig4 = px.scatter(agg, x="mois_label", y="montant", size="montant",
                    template="plotly_dark", title="Moyenne Mensuelle des Depenses",
                    color="montant", color_continuous_scale="Blues",
                    labels={"mois_label":"Mois","montant":"Moy. Depenses"})
                fig4.update_layout(**LAYOUT_BASE, coloraxis_showscale=False, height=300)
                st.plotly_chart(fig4, width="stretch")

    # ── Z-Score anomalies ────────────────────────────────────────────────────
    if not expenses.empty:
        sec("fa-triangle-exclamation","#ffd166","Detection d'Anomalies — Z-Score > 2.5")
        exp2 = mdf[mdf["type"]=="Depense"].copy()
        exp2["Z-Score"] = zscore_safe(exp2["montant"]).round(3)
        anom = exp2[exp2["Z-Score"].abs() > 2.5].sort_values("Z-Score", ascending=False)

        if anom.empty:
            st.success("Aucune anomalie detectée pour cette période.")
        else:
            st.warning(f"{len(anom)} transaction(s) anormale(s) détectée(s) — Z-Score > 2.5")
            cols = [c for c in ["date","nom","categorie","description","montant","Z-Score"]
                    if c in anom.columns]
            disp = anom[cols].copy()
            disp["date"] = disp["date"].dt.strftime("%Y-%m-%d")

            def hl(row):
                intensity = min(abs(row["Z-Score"]) / 5, 1.0)
                r = int(255 * intensity)
                return [f"background:rgba({r},40,40,.4)"] * len(row)

            st.dataframe(disp.style.apply(hl, axis=1),
                         width="stretch", hide_index=True)

    # ── Heatmap ──────────────────────────────────────────────────────────────
    sec("fa-fire","#ff4d6d","Heatmap — Intensité des Depenses par Mois")
    hdf = mdf[mdf["type"]=="Depense"].copy()
    if not hdf.empty:
        hdf["Mois"] = hdf["date"].dt.month.map(lambda m: MOIS_FR.get(m, str(m)))
        pivot = hdf.pivot_table(index="categorie", columns="Mois",
                                values="montant", aggfunc="sum", fill_value=0)
        if not pivot.empty and pivot.shape[1] > 0:
            fig5 = px.imshow(pivot, template="plotly_dark", text_auto=".2s",
                color_continuous_scale="Blues",
                title="Volume des Depenses par Categorie et Mois")
            fig5.update_layout(paper_bgcolor=PLOTLY_PAPER, font_color=PLOTLY_FONT,
                               height=350, margin=dict(l=10,r=10,t=45,b=10))
            st.plotly_chart(fig5, width="stretch")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  PAGE — RÉGRESSION
# ─────────────────────────────────────────────────────────────────────────────
def page_regression(df: pd.DataFrame) -> None:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    sec("fa-chart-line","#00e896","Analyse de Régression")

    tab1, tab2 = st.tabs([
        "  Régression Linéaire Simple  ",
        "  Régression Linéaire Multiple  ",
    ])

    # ── Helper: monthly depenses by number ───────────────────────────────────
    def get_monthly_dep():
        tmp = df.copy()
        tmp["mois_num"] = (
            (tmp["date"].dt.year - tmp["date"].dt.year.min()) * 12
            + tmp["date"].dt.month
        )
        return (tmp[tmp["type"]=="Depense"]
                .groupby("mois_num")["montant"].sum()
                .reset_index()
                .rename(columns={"mois_num":"Mois","montant":"Depenses"}))

    # ── Régression simple ─────────────────────────────────────────────────────
    with tab1:
        sec("fa-arrow-trend-up","#00c8ff","Régression Linéaire Simple")
        st.markdown("""
        <div class="sb-card sb-card-blue" style="font-size:.85rem;color:#8ba3bf;margin-bottom:1rem;">
            <i class="fas fa-circle-info" style="color:#00c8ff;margin-right:.4rem;"></i>
            Prédit les dépenses totales mensuelles futures à partir du numéro de mois.
        </div>
        """, unsafe_allow_html=True)

        monthly_dep = get_monthly_dep()
        if not needs_more_data(len(monthly_dep), 4, "la régression simple"):
            X = monthly_dep[["Mois"]].values
            y = monthly_dep["Depenses"].values

            test_size = 0.25 if len(monthly_dep) >= 8 else 1 / len(monthly_dep)
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, random_state=0)

            model = LinearRegression().fit(X_tr, y_tr)
            y_pred = model.predict(X_te)

            r2   = r2_score(y_te, y_pred)   if len(y_te) > 1 else float("nan")
            mae  = mean_absolute_error(y_te, y_pred)
            rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))

            m1, m2, m3 = st.columns(3)
            for col, lbl, val, clr in [
                (m1, "R² Score",      f"{r2:.4f}" if not np.isnan(r2) else "N/A", "#00e896"),
                (m2, "MAE",           f"{mae:,.0f} FCFA",  "#00c8ff"),
                (m3, "RMSE",          f"{rmse:,.0f} FCFA", "#ffd166"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="sb-card sb-card-blue" style="text-align:center;">
                        <div style="font-size:.7rem;color:#4d6a8a;text-transform:uppercase;
                                    margin-bottom:.3rem;">{lbl}</div>
                        <div style="font-family:'Syne',sans-serif;font-size:1.45rem;
                                    font-weight:800;color:{clr};">{val}</div>
                    </div>""", unsafe_allow_html=True)

            future_m  = np.arange(monthly_dep["Mois"].max() + 1,
                                  monthly_dep["Mois"].max() + 4).reshape(-1, 1)
            fut_pred  = model.predict(future_m)
            full_X    = np.concatenate([X, future_m])
            full_line = model.predict(full_X)

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=monthly_dep["Mois"], y=monthly_dep["Depenses"],
                mode="markers+lines", name="Donnees reelles",
                line=dict(color="#00c8ff"), marker=dict(size=7)))
            fig.add_trace(go.Scatter(x=full_X.flatten(), y=full_line,
                mode="lines", name="Droite de regression",
                line=dict(color="#00e896", dash="dot", width=2)))
            for i, (m, p) in enumerate(zip(future_m.flatten(), fut_pred)):
                fig.add_trace(go.Scatter(
                    x=[m], y=[p], mode="markers+text",
                    marker=dict(color="#ffd166", size=12, symbol="star"),
                    text=[f"{p:,.0f}"], textposition="top center",
                    name=f"Prediction M+{i+1}", showlegend=(i == 0),
                ))
            fig.update_layout(**LAYOUT_BASE,
                              title=f"Regression Lineaire Simple — R²={r2:.3f}" if not np.isnan(r2) else "Regression Lineaire Simple",
                              xaxis_title="Numero du mois", yaxis_title="Depenses (FCFA)",
                              hovermode="x unified", height=380)
            st.plotly_chart(fig, width="stretch")

            st.markdown(f"""
            <div class="sb-card sb-card-green" style="font-size:.85rem;color:#8ba3bf;">
                <strong style="color:#dde6f0;">Equation du modele</strong><br>
                Depenses = <strong style="color:#00c8ff;">{model.coef_[0]:,.0f}</strong>
                × Mois + <strong style="color:#00c8ff;">{model.intercept_:,.0f}</strong>
            </div>
            """, unsafe_allow_html=True)

    # ── Régression multiple ───────────────────────────────────────────────────
    with tab2:
        sec("fa-layer-group","#a78bfa","Régression Linéaire Multiple")
        st.markdown("""
        <div class="sb-card sb-card-purple" style="font-size:.85rem;color:#8ba3bf;margin-bottom:1rem;">
            <i class="fas fa-circle-info" style="color:#a78bfa;margin-right:.4rem;"></i>
            Prédit les dépenses mensuelles à partir de plusieurs variables (catégories).
        </div>
        """, unsafe_allow_html=True)

        tmp = df.copy()
        tmp["mois_num"] = (
            (tmp["date"].dt.year - tmp["date"].dt.year.min()) * 12
            + tmp["date"].dt.month
        )
        dep_rows = tmp[tmp["type"] == "Depense"][["mois_num", "categorie", "montant"]]
        if dep_rows.empty:
            st.info("Aucune dépense disponible pour la régression multiple.")
        elif not needs_more_data(len(dep_rows), 10, "la régression multiple"):
            monthly_feat = dep_rows.pivot_table(
                index="mois_num",
                columns="categorie",
                values="montant",
                aggfunc="sum",
                fill_value=0,
            )
            monthly_feat["Depenses"] = monthly_feat.sum(axis=1)
            monthly_feat = monthly_feat.reset_index()

            if not needs_more_data(len(monthly_feat), 4, "la régression multiple"):
                X_m = monthly_feat.drop(columns=["Depenses"])
                y_m = monthly_feat["Depenses"]
                scaler = StandardScaler()
                X_s    = scaler.fit_transform(X_m)

                test_sz = 0.25 if len(monthly_feat) >= 8 else 1 / len(monthly_feat)
                X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
                    X_s, y_m, test_size=test_sz, random_state=42)

                model2 = LinearRegression().fit(X_tr2, y_tr2)
                y_pred2 = model2.predict(X_te2)

                r2_m = r2_score(y_te2, y_pred2) if len(y_te2) > 1 else float("nan")
                mae_m = mean_absolute_error(y_te2, y_pred2)
                r2_m_label = f"{r2_m:.4f}" if not np.isnan(r2_m) else "N/A"

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown(f"""<div class="sb-card sb-card-green" style="text-align:center;">
                        <div style="font-size:.7rem;color:#4d6a8a;text-transform:uppercase;">R² Score</div>
                        <div style="font-family:'Syne',sans-serif;font-size:1.45rem;font-weight:800;
                                    color:#00e896;">{r2_m_label}</div>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""<div class="sb-card sb-card-blue" style="text-align:center;">
                        <div style="font-size:.7rem;color:#4d6a8a;text-transform:uppercase;">MAE</div>
                        <div style="font-family:'Syne',sans-serif;font-size:1.45rem;font-weight:800;
                                    color:#00c8ff;">{mae_m:,.0f} FCFA</div>
                    </div>""", unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""<div class="sb-card sb-card-purple" style="text-align:center;">
                        <div style="font-size:.7rem;color:#4d6a8a;text-transform:uppercase;">Variables</div>
                        <div style="font-family:'Syne',sans-serif;font-size:1.45rem;font-weight:800;
                                    color:#a78bfa;">{X_m.shape[1]}</div>
                    </div>""", unsafe_allow_html=True)

                if len(y_te2) > 1:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=list(y_te2), y=list(y_pred2), mode="markers",
                        marker=dict(color="#a78bfa", size=9, opacity=.85), name="Predictions"))
                    lo = float(min(y_te2.min(), y_pred2.min()))
                    hi = float(max(y_te2.max(), y_pred2.max()))
                    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                        line=dict(color="#ffd166", dash="dash"), name="Ligne parfaite"))
                    fig.update_layout(**LAYOUT_BASE,
                                      title=f"Valeurs reelles vs Predites — R²={r2_m:.3f}" if not np.isnan(r2_m) else "Valeurs reelles vs Predites",
                                      xaxis_title="Valeurs reelles (FCFA)",
                                      yaxis_title="Valeurs predites (FCFA)", height=360)
                    st.plotly_chart(fig, width="stretch")

                coef_df = pd.DataFrame({
                    "Variable": X_m.columns,
                    "Importance": np.abs(model2.coef_),
                }).sort_values("Importance", ascending=False).head(10)

                fig2 = px.bar(coef_df, x="Importance", y="Variable", orientation="h",
                              template="plotly_dark", title="Importance des Variables (|coeff|)",
                              color="Importance", color_continuous_scale="Blues")
                fig2.update_layout(**LAYOUT_BASE, coloraxis_showscale=False,
                                   yaxis=dict(autorange="reversed"), height=350)
                st.plotly_chart(fig2, width="stretch")


# ─────────────────────────────────────────────────────────────────────────────
# 10.  PAGE — PCA
# ─────────────────────────────────────────────────────────────────────────────
def page_pca(df: pd.DataFrame) -> None:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sec("fa-compress","#ffd166","Réduction de Dimensionnalité — ACP (PCA)")

    st.markdown("""
    <div class="sb-card sb-card-gold" style="font-size:.85rem;color:#8ba3bf;margin-bottom:1rem;">
        <i class="fas fa-circle-info" style="color:#ffd166;margin-right:.4rem;"></i>
        L'<strong style="color:#dde6f0;">Analyse en Composantes Principales (ACP)</strong>
        réduit les données de dépenses par catégorie et par mois pour visualiser
        les patterns cachés dans un espace 2D.
    </div>
    """, unsafe_allow_html=True)

    dep_df = df[df["type"] == "Depense"].copy()
    if needs_more_data(len(dep_df), 10, "l'ACP"):
        return

    dep_df["Mois"] = dep_df["date"].dt.to_period("M").astype(str)
    pivot = dep_df.pivot_table(index="Mois", columns="categorie",
                               values="montant", aggfunc="sum", fill_value=0)

    n_mois = pivot.shape[0]
    n_cats = pivot.shape[1]

    if needs_more_data(n_mois, 4, "l'ACP (minimum 4 mois distincts)"):
        return
    if n_cats < 2:
        st.info("Au moins 2 catégories de dépenses sont requises pour l'ACP."); return

    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(pivot)
    n_comp  = min(n_cats, n_mois, 6)
    pca     = PCA(n_components=n_comp)
    X_pca   = pca.fit_transform(X_sc)

    var_ratio = pca.explained_variance_ratio_ * 100
    cum_var   = np.cumsum(var_ratio)

    # ── Variance expliquée ───────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        fig_ev = go.Figure()
        labels = [f"CP{i+1}" for i in range(len(var_ratio))]
        fig_ev.add_trace(go.Bar(x=labels, y=var_ratio, name="Variance (%)",
                                marker_color="#0077ff", opacity=.85))
        fig_ev.add_trace(go.Scatter(x=labels, y=cum_var, name="Cumulee (%)",
            mode="lines+markers", line=dict(color="#ffd166", width=2), yaxis="y2"))
        fig_ev.update_layout(**LAYOUT_BASE,
            title="Variance Expliquee par Composante", height=320,
            yaxis2=dict(overlaying="y", side="right", range=[0, 105]))
        st.plotly_chart(fig_ev, width="stretch")

    with c2:
        if n_comp >= 2:
            pca2_df = pd.DataFrame(X_pca[:, :2], columns=["CP1","CP2"])
            pca2_df["Mois"] = pivot.index.tolist()
            fig2 = px.scatter(pca2_df, x="CP1", y="CP2", text="Mois",
                template="plotly_dark",
                title=f"Projection 2D — CP1 ({var_ratio[0]:.1f}%) vs CP2 ({var_ratio[1]:.1f}%)",
                color="CP1", color_continuous_scale="Blues")
            fig2.update_traces(textposition="top center",
                               marker=dict(size=10, opacity=.85))
            fig2.update_layout(**LAYOUT_BASE, coloraxis_showscale=False, height=320)
            st.plotly_chart(fig2, width="stretch")

    # ── Biplot ───────────────────────────────────────────────────────────────
    if n_comp >= 2:
        sec("fa-vector-square","#00c8ff","Biplot — Contribution des Variables")
        load_df = pd.DataFrame(
            pca.components_[:2].T, columns=["CP1","CP2"], index=pivot.columns)
        pca2_df = pd.DataFrame(X_pca[:, :2], columns=["CP1","CP2"])
        pca2_df["Mois"] = pivot.index.tolist()

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=pca2_df["CP1"], y=pca2_df["CP2"],
            mode="markers+text", text=pca2_df["Mois"],
            textposition="top center",
            marker=dict(color="#00c8ff", size=9, opacity=.75), name="Mois"))
        for var, row in load_df.iterrows():
            scale = 2.0
            fig3.add_annotation(
                x=row["CP1"]*scale, y=row["CP2"]*scale, ax=0, ay=0,
                xref="x", yref="y", axref="x", ayref="y",
                text=str(var), font=dict(color="#ffd166", size=11),
                arrowcolor="#ffd166", arrowwidth=1.5, arrowhead=2,
            )
        fig3.update_layout(**LAYOUT_BASE,
                           title="Biplot ACP — Mois et Categories", height=420)
        st.plotly_chart(fig3, width="stretch")

    # ── Top contributions ────────────────────────────────────────────────────
    sec("fa-ranking-star","#a78bfa","Top Contributions par Composante")
    n_show = min(3, n_comp)
    cols   = st.columns(n_show)
    for i in range(n_show):
        with cols[i]:
            comp_df = pd.DataFrame({
                "Categorie":    pivot.columns,
                "Contribution": np.abs(pca.components_[i]),
            }).sort_values("Contribution", ascending=False).head(6)
            st.markdown(f"**CP{i+1} — {var_ratio[i]:.1f}%**")
            st.dataframe(comp_df.style.format({"Contribution":"{:.3f}"}),
                         width="stretch", hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 11.  PAGE — CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────
def _build_health_df(df: pd.DataFrame) -> pd.DataFrame:
    """Build month-level features with 3-class budget health label."""
    if df.empty:
        return pd.DataFrame()
    tmp = df.copy()
    tmp["Mois"] = tmp["date"].dt.to_period("M").astype(str)
    rev = tmp[tmp["type"]=="Revenu"].groupby("Mois")["montant"].sum().rename("RevTotal")
    dep = tmp[tmp["type"]=="Depense"].groupby("Mois")["montant"].sum().rename("DepTotal")
    ms  = pd.concat([rev, dep], axis=1).fillna(0.0).reset_index()
    ms["Solde"]         = ms["RevTotal"] - ms["DepTotal"]
    ms["Taux_depense"]  = np.where(ms["RevTotal"] > 0,
                                   ms["DepTotal"] / ms["RevTotal"], 1.0)
    ms["Taux_epargne"]  = np.where(ms["RevTotal"] > 0,
                                   ms["Solde"] / ms["RevTotal"], 0.0)

    def label(row):
        td = row["Taux_depense"]
        if td < 0.70: return "Bon"
        if td < 0.90: return "Attention"
        return "Critique"

    ms["Sante_Budget"] = ms.apply(label, axis=1)
    return ms.dropna()


def page_classification(df: pd.DataFrame) -> None:
    from sklearn.cluster import KMeans
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    sec("fa-sitemap","#00e896","Techniques de Classification")

    tab1, tab2 = st.tabs([
        "  Classification Supervisée (KNN / Arbre)  ",
        "  Classification Non-Supervisée (K-Means)  ",
    ])

    ms = _build_health_df(df)

    # ── Supervisée ────────────────────────────────────────────────────────────
    with tab1:
        sec("fa-tag","#00c8ff","Classification Supervisée — Santé Budgétaire")
        st.markdown("""
        <div class="sb-card sb-card-blue" style="font-size:.85rem;color:#8ba3bf;margin-bottom:1rem;">
            <i class="fas fa-circle-info" style="color:#00c8ff;margin-right:.4rem;"></i>
            Chaque mois est classé automatiquement :
            <span style="color:#00e896;font-weight:700;">Bon</span> (dépenses &lt; 70 % revenus),
            <span style="color:#ffd166;font-weight:700;">Attention</span> (70–90 %),
            <span style="color:#ff4d6d;font-weight:700;">Critique</span> (&gt; 90 %).
        </div>
        """, unsafe_allow_html=True)

        if ms.empty:
            st.info("Aucune donnée mensuelle disponible pour la classification supervisée.")
        elif not needs_more_data(len(ms), 6, "la classification supervisée"):
            feat_cols = ["RevTotal","DepTotal","Solde","Taux_depense","Taux_epargne"]
            X   = ms[feat_cols].values
            y   = ms["Sante_Budget"].values
            le  = LabelEncoder()
            y_e = le.fit_transform(y)
            sc  = StandardScaler()
            X_s = sc.fit_transform(X)

            test_sz = 0.3 if len(ms) >= 8 else 1 / len(ms)
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_s, y_e, test_size=test_sz, random_state=42)

            algo = st.selectbox("Algorithme",
                                ["K-Nearest Neighbors (KNN)", "Arbre de Decision"],
                                key="clf_algo")
            if "KNN" in algo:
                max_neighbors = max(1, min(10, len(X_tr)))
                k = st.slider("Nombre de voisins (k)", 1, max_neighbors, min(3, max_neighbors))
                clf = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
            else:
                depth = st.slider("Profondeur max", 2, 8, 3)
                clf = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_tr, y_tr)

            y_pred = clf.predict(X_te)
            acc = accuracy_score(y_te, y_pred) if len(y_te) > 0 else 0.0

            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f"""<div class="sb-card sb-card-green" style="text-align:center;">
                    <div style="font-size:.7rem;color:#4d6a8a;text-transform:uppercase;">Precision</div>
                    <div style="font-family:'Syne',sans-serif;font-size:1.45rem;font-weight:800;
                                color:#00e896;">{acc*100:.1f}%</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""<div class="sb-card sb-card-blue" style="text-align:center;">
                    <div style="font-size:.7rem;color:#4d6a8a;text-transform:uppercase;">Algorithme</div>
                    <div style="font-family:'Syne',sans-serif;font-size:.95rem;font-weight:700;
                                color:#00c8ff;">{algo.split("(")[0].strip()}</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                st.markdown(f"""<div class="sb-card sb-card-purple" style="text-align:center;">
                    <div style="font-size:.7rem;color:#4d6a8a;text-transform:uppercase;">Classes</div>
                    <div style="font-family:'Syne',sans-serif;font-size:1.45rem;font-weight:800;
                                color:#a78bfa;">{len(le.classes_)}</div>
                </div>""", unsafe_allow_html=True)

            ms2 = ms.copy()
            ms2["Prediction"] = le.inverse_transform(clf.predict(X_s))
            ms2["Correct"]    = ms2["Sante_Budget"] == ms2["Prediction"]

            color_map = {"Bon":"#00e896","Attention":"#ffd166","Critique":"#ff4d6d"}
            fig = px.scatter(ms2, x="RevTotal", y="DepTotal",
                color="Sante_Budget", symbol="Correct",
                template="plotly_dark",
                title=f"Classification Sante Budgetaire — Precision {acc*100:.1f}%",
                color_discrete_map=color_map,
                hover_data=["Mois","Solde"])
            fig.update_layout(**LAYOUT_BASE, height=380)
            st.plotly_chart(fig, width="stretch")

            disp_cols = ["Mois","RevTotal","DepTotal","Solde",
                         "Sante_Budget","Prediction","Correct"]
            disp = ms2[disp_cols].copy()
            for c in ["RevTotal","DepTotal","Solde"]:
                disp[c] = disp[c].round(0).astype(int)

            n_cols = len(disp.columns)
            sb_i   = disp.columns.get_loc("Sante_Budget")
            pr_i   = disp.columns.get_loc("Prediction")
            ok_i   = disp.columns.get_loc("Correct")

            def sty_clf(row):
                s = [""] * n_cols
                cmap = {"Bon":"color:#00e896","Attention":"color:#ffd166",
                        "Critique":"color:#ff4d6d"}
                s[sb_i] = cmap.get(row["Sante_Budget"], "")
                s[pr_i] = cmap.get(row["Prediction"], "")
                s[ok_i] = ("color:#00e896;font-weight:700" if row["Correct"]
                           else "color:#ff4d6d;font-weight:700")
                return s

            st.dataframe(disp.style.apply(sty_clf, axis=1),
                         width="stretch", hide_index=True)

    # ── Non-supervisée K-Means ────────────────────────────────────────────────
    with tab2:
        sec("fa-circle-nodes","#a78bfa","Classification Non-Supervisée — K-Means")
        st.markdown("""
        <div class="sb-card sb-card-purple" style="font-size:.85rem;color:#8ba3bf;margin-bottom:1rem;">
            <i class="fas fa-circle-info" style="color:#a78bfa;margin-right:.4rem;"></i>
            K-Means regroupe automatiquement les mois en clusters selon leur profil budgétaire,
            sans étiquettes prédéfinies — révélant les patterns naturels.
        </div>
        """, unsafe_allow_html=True)

        if ms.empty:
            st.info("Aucune donnée mensuelle disponible pour K-Means.")
        elif not needs_more_data(len(ms), 4, "K-Means"):
            feat_cols = ["RevTotal","DepTotal","Solde","Taux_depense","Taux_epargne"]
            X_km = ms[feat_cols].values
            sc2  = StandardScaler()
            X_s2 = sc2.fit_transform(X_km)

            max_k = min(6, len(ms) - 1)
            if max_k < 2:
                st.info("Pas assez de mois pour K-Means (minimum 3).")
            else:
                k = st.slider("Nombre de clusters K", 2, max_k, min(3, max_k), key="km_k")

                km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_s2)
                ms_km = ms.copy()
                ms_km["Cluster"] = [f"Cluster {c+1}" for c in km.labels_]

                ks = range(2, max_k + 1)
                inertias = [KMeans(n_clusters=ki, random_state=42, n_init=10)
                            .fit(X_s2).inertia_ for ki in ks]

                fig_e = go.Figure()
                fig_e.add_trace(go.Scatter(x=list(ks), y=inertias, mode="lines+markers",
                    line=dict(color="#a78bfa", width=2),
                    marker=dict(color="#ffd166", size=9)))
                fig_e.add_vline(x=k, line_dash="dot", line_color="#00c8ff",
                                annotation_text=f"K={k}", annotation_font_color="#00c8ff")
                fig_e.update_layout(**LAYOUT_BASE, title="Methode du Coude (Elbow)",
                                    xaxis_title="Nombre de clusters K",
                                    yaxis_title="Inertie", height=300)
                st.plotly_chart(fig_e, width="stretch")

                c1, c2 = st.columns(2)
                with c1:
                    fig_k1 = px.scatter(ms_km, x="RevTotal", y="DepTotal", color="Cluster",
                        text="Mois", template="plotly_dark",
                        title="Clusters — Revenu vs Depenses",
                        color_discrete_sequence=px.colors.qualitative.Bold)
                    fig_k1.update_traces(textposition="top center", marker=dict(size=10))
                    fig_k1.update_layout(**LAYOUT_BASE, height=350)
                    st.plotly_chart(fig_k1, width="stretch")
                with c2:
                    fig_k2 = px.scatter(ms_km, x="Taux_depense", y="Taux_epargne",
                        color="Cluster", text="Mois", template="plotly_dark",
                        title="Clusters — Taux Depense vs Epargne",
                        color_discrete_sequence=px.colors.qualitative.Bold)
                    fig_k2.update_traces(textposition="top center", marker=dict(size=10))
                    fig_k2.update_layout(**LAYOUT_BASE, height=350)
                    st.plotly_chart(fig_k2, width="stretch")

                sec("fa-chart-bar","#00c8ff","Profil Moyen par Cluster")
                profile = (ms_km.groupby("Cluster")[feat_cols]
                           .mean().round(0).astype(int))
                st.dataframe(profile, width="stretch")

                fig_k3 = px.bar(
                    profile.reset_index().melt(id_vars="Cluster"),
                    x="Cluster", y="value", color="variable", barmode="group",
                    template="plotly_dark", title="Comparaison des Clusters",
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                fig_k3.update_layout(**LAYOUT_BASE)
                st.plotly_chart(fig_k3, width="stretch")


# ─────────────────────────────────────────────────────────────────────────────
# 12.  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar(df: pd.DataFrame) -> tuple[str, str]:
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:1.2rem 0 1.5rem;">
            <div style="background:linear-gradient(135deg,#0077ff,#00c8ff);
                        width:54px;height:54px;border-radius:1rem;
                        display:flex;align-items:center;justify-content:center;
                        margin:0 auto .8rem;box-shadow:0 4px 18px rgba(0,120,255,.4);">
                <i class="fas fa-brain" style="color:white;font-size:1.45rem;"></i>
            </div>
            <div style="font-family:'Syne',sans-serif;font-size:1.2rem;font-weight:800;
                        background:linear-gradient(90deg,#00c8ff,#00e896);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                Smart Budget
            </div>
            <div style="font-size:.66rem;color:#2d4a6a;text-transform:uppercase;
                        letter-spacing:.08em;margin-top:.2rem;">
                TP INF232 — EC2
            </div>
        </div>
        <hr style="border-color:#1a2d4a;margin-bottom:1.2rem;">
        """, unsafe_allow_html=True)

        # Month selector — safe when df is empty
        if not df.empty:
            months = sorted(
                df["date"].dt.to_period("M").astype(str).unique().tolist(),
                reverse=True,
            )
        else:
            months = []
        sel_m = st.selectbox("Periode d'analyse", ["Tous"] + months)

        st.markdown("<hr style='border-color:#1a2d4a;margin:.8rem 0;'>",
                    unsafe_allow_html=True)

        sel_page = st.radio("Navigation", [
            "Collecte des Donnees",
            "Tableau de Bord",
            "Analyse Descriptive",
            "Regression Lineaire",
            "Reduction (PCA)",
            "Classification",
        ], label_visibility="collapsed")

        st.markdown("<hr style='border-color:#1a2d4a;margin:.8rem 0;'>",
                    unsafe_allow_html=True)

        # Stats — safe when df is empty
        n_tx      = len(df)
        n_contrib = df["nom"].nunique()       if not df.empty else 0
        n_cats    = df["categorie"].nunique() if not df.empty else 0
        d_range   = (
            f"{df['date'].min().strftime('%d/%m/%Y')} — {df['date'].max().strftime('%d/%m/%Y')}"
            if not df.empty else "—"
        )

        st.markdown(f"""
        <div style="font-size:.79rem;line-height:2.2;color:#2d4a6a;">
            <i class="fas fa-database"
               style="color:#1e3555;width:16px;margin-right:.4rem;"></i>
            <b style="color:#4d6a8a;">{n_tx:,}</b> transactions<br>
            <i class="fas fa-calendar"
               style="color:#1e3555;width:16px;margin-right:.4rem;"></i>
            <span style="color:#4d6a8a;">{d_range}</span><br>
            <i class="fas fa-users"
               style="color:#1e3555;width:16px;margin-right:.4rem;"></i>
            <b style="color:#4d6a8a;">{n_contrib}</b> contributeurs<br>
            <i class="fas fa-tags"
               style="color:#1e3555;width:16px;margin-right:.4rem;"></i>
            <b style="color:#4d6a8a;">{n_cats}</b> categories
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color:#1a2d4a;margin:.8rem 0;'>",
                    unsafe_allow_html=True)

        if st.button("Rafraichir les donnees"):
            reload()

    return sel_m, sel_page


# ─────────────────────────────────────────────────────────────────────────────
# 13.  CONNECTION STATUS BANNER
# ─────────────────────────────────────────────────────────────────────────────
def render_connection_banner() -> None:
    client, reason = get_supabase_client()
    source = st.session_state.get("_data_source", "unknown")
    runtime_reason = st.session_state.get("_supabase_reason") or reason

    if client is None:
        title = "Supabase non configuré"
        detail = runtime_reason
        if source == "local_demo":
            title = "Mode démo local"
            detail = (
                "Les écrans lisent `smart_budget_data.csv` en lecture seule. "
                f"{runtime_reason}"
            )

        st.markdown(f"""
        <div style="background:#1a0a0a;border:1px solid #ff4d6d;border-radius:.8rem;
                    padding:.9rem 1.2rem;margin-bottom:1rem;
                    display:flex;align-items:center;gap:.8rem;">
            <i class="fas fa-plug-circle-xmark"
               style="color:#ff4d6d;font-size:1.2rem;"></i>
            <div>
                <strong style="color:#ff4d6d;">{title}</strong><br>
                <span style="font-size:.82rem;color:#8ba3bf;">
                    {detail}<br>
                    Créez <code>.streamlit/secrets.toml</code> et suivez
                    <code>SUPABASE_SETUP.md</code>.
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    elif source == "supabase_empty":
        st.markdown("""
        <div style="background:#1a170a;border:1px solid #ffd166;border-radius:.8rem;
                    padding:.9rem 1.2rem;margin-bottom:1rem;
                    display:flex;align-items:center;gap:.8rem;">
            <i class="fas fa-database"
               style="color:#ffd166;font-size:1.1rem;"></i>
            <div>
                <strong style="color:#ffd166;">Supabase connecté, table vide</strong><br>
                <span style="font-size:.82rem;color:#8ba3bf;">
                    La base répond correctement, mais la table <code>transactions</code>
                    ne contient encore aucune ligne. Importez <code>data.csv</code> ou
                    <code>smart_budget_data.csv</code> depuis l'onglet Collecte.
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:#0a1a0a;border:1px solid #00e896;border-radius:.8rem;
                    padding:.6rem 1.2rem;margin-bottom:1rem;
                    display:flex;align-items:center;gap:.7rem;">
            <i class="fas fa-plug-circle-check"
               style="color:#00e896;font-size:1rem;"></i>
            <span style="font-size:.82rem;color:#00e896;font-weight:600;">
                Connecté à Supabase
            </span>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 14.  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    inject_styles()

    df = get_df()

    sel_month, sel_page = render_sidebar(df)

    render_connection_banner()
    render_header(df)
    render_kpis(df, sel_month)
    st.markdown("<br>", unsafe_allow_html=True)

    if sel_page == "Collecte des Donnees":
        page_collecte(df)
    elif sel_page == "Tableau de Bord":
        page_dashboard(df, sel_month)
    elif sel_page == "Analyse Descriptive":
        page_descriptive(df, sel_month)
    elif sel_page == "Regression Lineaire":
        page_regression(df)
    elif sel_page == "Reduction (PCA)":
        page_pca(df)
    elif sel_page == "Classification":
        page_classification(df)


if __name__ == "__main__":
    main()
