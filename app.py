
import os
import re
import uuid

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
REQUEST_TIMEOUT = 120

ALL_DOCUMENTS = "Tous les documents"

# One id per browser session, generated once and kept in st.session_state.
# Sent as a header on every API call so the backend can scope documents and
# retrieval to this session only — otherwise every visitor would share the
# same ChromaDB collection and could see each other's uploaded documents.
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())
SESSION_HEADERS = {"X-Session-Id": st.session_state["session_id"]}


# ==========================================
# 1. CONFIGURATION DE PAGE
# ==========================================

st.set_page_config(
    page_title="ResearchFlow AI",
    page_icon="▪",
    layout="wide",
)


# ==========================================
# 2. THEME SOMBRE / RECTANGULAIRE / CLASSIQUE
# ==========================================

st.markdown(
    """
    <style>
    :root {
        --bg: #0d0f12;
        --panel: #15181c;
        --border: #2a2f36;
        --accent: #8fa6bf;
        --text: #e6e6e6;
        --text-muted: #9aa1a9;
    }

    .stApp { background-color: var(--bg); color: var(--text); }

    * { border-radius: 0 !important; }

    h1, h2, h3 {
        font-family: "Georgia", "Times New Roman", serif;
        letter-spacing: 0.02em;
        color: var(--text);
    }

    [data-testid="stHeader"] { background-color: var(--bg); }

    [data-testid="stSidebar"] {
        background-color: var(--panel);
        border-right: 1px solid var(--border);
    }

    .stButton > button {
        background-color: var(--panel);
        color: var(--text);
        border: 1px solid var(--accent);
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        font-size: 0.8rem;
    }
    .stButton > button:hover {
        background-color: var(--accent);
        color: var(--bg);
        border-color: var(--accent);
    }

    div[data-testid="stTextArea"] textarea,
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: var(--panel) !important;
        border: 1px solid var(--border) !important;
        color: var(--text) !important;
    }

    [data-testid="stMetric"] {
        background-color: var(--panel);
        border: 1px solid var(--border);
        padding: 0.75rem 1rem;
    }
    [data-testid="stMetricLabel"] { color: var(--text-muted); }

    .stAlert { border: 1px solid var(--border); }

    hr { border-color: var(--border); }

    [data-testid="stExpander"] {
        border: 1px solid var(--border);
        background-color: var(--panel);
    }

    code, pre { border: 1px solid var(--border) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("RESEARCHFLOW AI")
st.caption(
    "MULTI-AGENT RAG · LANGGRAPH · FASTAPI · GROQ · CHROMADB · CROSS-ENCODER RERANK · TAVILY"
)


# ==========================================
# 3. CLIENT API
# ==========================================

def api_get(path: str) -> dict:
    response = requests.get(
        f"{API_BASE_URL}{path}", headers=SESSION_HEADERS, timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    return response.json()


def api_post(path: str, **kwargs) -> requests.Response:
    headers = {**SESSION_HEADERS, **kwargs.pop("headers", {})}
    return requests.post(
        f"{API_BASE_URL}{path}", headers=headers, timeout=REQUEST_TIMEOUT, **kwargs
    )


def check_citations(answer: str, source_count: int) -> list[str]:
    citations = re.findall(r"\[\s*([A-Za-z]\d+)\s*\]", answer)
    allowed = {f"S{i}" for i in range(1, source_count + 1)}
    return sorted({citation for citation in citations if citation not in allowed})


# ==========================================
# 4. DOCUMENTS INDEXES
# ==========================================

try:
    indexed_sources = api_get("/sources")["sources"]
    api_online = True
except requests.exceptions.RequestException as error:
    indexed_sources = []
    api_online = False
    st.error(f"API backend injoignable sur {API_BASE_URL} : {error}")


# ==========================================
# 5. BARRE LATERALE : IMPORT DE FICHIERS
# ==========================================

with st.sidebar:
    st.header("DOCUMENTS")
    st.write("Importer un PDF ou TXT.")

    uploaded_file = st.file_uploader(
        "Choisir un document",
        type=["pdf", "txt"],
        accept_multiple_files=False,
        disabled=not api_online,
    )

    if uploaded_file is not None:
        st.caption(f"Fichier : {uploaded_file.name}")
        st.caption(f"Taille : {uploaded_file.size / 1024:.1f} Ko")

    if st.button(
        "Indexer le document",
        disabled=uploaded_file is None or not api_online,
        use_container_width=True,
    ):
        with st.spinner("Extraction et indexation..."):
            response = api_post(
                "/documents",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
            )
        if response.status_code == 200:
            payload = response.json()
            st.success(f"{payload['source']} indexe : {payload['chunks']} chunks.")
            st.session_state.pop("result", None)
            indexed_sources = api_get("/sources")["sources"]
        else:
            st.error(response.json().get("detail", "L'indexation a echoue."))

    st.divider()
    st.subheader("Documents indexes")

    if indexed_sources:
        for source in indexed_sources:
            st.write("—", source)
        st.caption(f"{len(indexed_sources)} document(s) indexe(s)")
    else:
        st.info("Aucun document indexe.")


# ==========================================
# 6. FORMULAIRE : SELECTION DU DOCUMENT
# ==========================================

st.subheader("Nouvelle recherche")

with st.form("research_form"):
    question = st.text_area(
        "Ta question",
        placeholder="Resume les resultats de mon document.",
        height=110,
    )

    selected_label = st.selectbox(
        "Document a interroger",
        options=[ALL_DOCUMENTS] + indexed_sources,
        index=0,
        help=(
            "La recherche documentaire sera limitee au PDF/TXT choisi. "
            "Tous les documents conserve le fonctionnement precedent."
        ),
    )

    mode = st.selectbox(
        "Mode de recherche",
        options=["auto", "document", "web", "hybride"],
        index=0,
    )

    submitted = st.form_submit_button(
        "Lancer la recherche",
        type="primary",
        disabled=not api_online,
    )


# ==========================================
# 7. EXECUTION DU WORKFLOW (VIA L'API)
# ==========================================

if submitted:
    if not question.strip():
        st.warning("Ecris une question avant de lancer.")
    else:
        selected_source = None if selected_label == ALL_DOCUMENTS else selected_label

        with st.spinner("Recherche, redaction et evaluation..."):
            try:
                response = api_post(
                    "/ask",
                    json={
                        "question": question.strip(),
                        "mode": mode,
                        "selected_source": selected_source,
                    },
                )
                if response.status_code == 200:
                    st.session_state["result"] = response.json()
                else:
                    st.error(response.json().get("detail", "Le workflow a rencontre une erreur."))
                    st.session_state.pop("result", None)
            except requests.exceptions.RequestException as error:
                st.error(f"Appel API echoue : {error}")
                st.session_state.pop("result", None)


# ==========================================
# 8. RESULTATS
# ==========================================

if "result" in st.session_state:
    result = st.session_state["result"]
    st.divider()
    st.subheader("Resultats du workflow")

    st.caption(
        "Document selectionne : "
        + (result.get("selected_source") or ALL_DOCUMENTS)
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mode", result["mode"])
    col2.metric("Passages documentaires", len(result["document_matches"]))
    col3.metric("Sources Web", len(result["web_sources"]))
    col4.metric("Corrections", result["revision_count"])

    st.subheader("Reponse generee")
    st.markdown(result["final_answer"])

    source_count = (
        len(result["document_matches"])
        + len(result["web_sources"])
    )
    invalid_citations = check_citations(result["draft_answer"], source_count)

    if invalid_citations:
        st.warning(
            "Citations non reconnues : " + ", ".join(invalid_citations)
        )

    st.subheader("Rapport du Critic")
    status = result["evaluation_status"]
    valid = result["evaluation_valid"]
    score = result["evaluation_score"]

    if status == "not_run":
        st.info("Critic non execute : pas de reponse documentaire a evaluer.")
    elif status != "completed":
        st.error("L'evaluation n'a pas pu etre terminee.")
    elif valid is False:
        st.error("La reponse n'a pas ete validee par le Critic.")
    elif invalid_citations:
        st.warning(
            "Le Critic a accepte la reponse, "
            "mais certaines citations sont invalides."
        )
    else:
        st.success(
            "Reponse acceptee par le Critic. "
            "Cette validation reste indicative."
        )

    if score is not None:
        st.metric("Score du Critic LLM", f"{score:.2f} / 1")

    if result["evaluation_issues"]:
        st.write("**Problemes signales :**")
        for issue in result["evaluation_issues"]:
            st.write("- " + issue)

    if result["critic_llm_issues"]:
        with st.expander("Observations du Critic"):
            for issue in result["critic_llm_issues"]:
                st.write("- " + issue)

    st.write(
        "**Affirmations numeriques controlees :**",
        result["numeric_checked_claims"],
    )
    if result["numeric_checked_claims"] == 0:
        st.info(
            "Le Numeric Guard n'a verifie aucun chiffre de cette reponse. "
            "Cela ne prouve pas que tous les chiffres sont exacts."
        )

    with st.expander("Voir les sources recuperees"):
        index = 1
        for match in result["document_matches"]:
            score_label = (
                f" · rerank {match['rerank_score']:.2f}"
                if "rerank_score" in match else ""
            )
            st.markdown(
                f"**[S{index}] PDF/TXT — {match['source']}, "
                f"page {match['page']}{score_label}**"
            )
            st.write(match["content"])
            index += 1

        for source in result["web_sources"]:
            st.markdown(f"**[S{index}] Web — {source['title']}**")
            st.write(source["url"])
            st.write(source["snippet"])
            index += 1

    export_text = (
        "# ResearchFlow AI\n\n"
        f"Question : {result['question']}\n\n"
        f"Mode : {result['mode']}\n\n"
        f"Document : {result.get('selected_source') or ALL_DOCUMENTS}\n\n"
        "## Reponse\n\n"
        f"{result['final_answer']}\n\n"
        "## Evaluation\n\n"
        f"Statut : {status}\n\n"
        f"Valide : {valid}\n\n"
        f"Score LLM : {score}\n\n"
        f"Corrections : {result['revision_count']}\n\n"
        f"Citations invalides : {invalid_citations}\n\n"
        f"Problemes : {result['evaluation_issues']}\n"
    )
    st.download_button(
        "Telecharger le rapport Markdown",
        data=export_text,
        file_name="researchflow_result.md",
        mime="text/markdown",
    )
