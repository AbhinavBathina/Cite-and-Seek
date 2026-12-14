


# --- Automatic dependency setup ---
# The Windows launcher installs these into the project virtual environment.
# This fallback also repairs missing packages if the app is started manually.
import importlib.util
import subprocess
import sys

_REQUIRED_PACKAGES = {
    "fitz": "PyMuPDF>=1.24.0",
    "numpy": "numpy>=1.26.0",
    "streamlit": "streamlit>=1.36.0",
    "sentence_transformers": "sentence-transformers>=3.0.0",
}
_missing = [package for module, package in _REQUIRED_PACKAGES.items()
            if importlib.util.find_spec(module) is None]
if _missing:
    print("Installing missing PharmaResearch AI dependencies:", ", ".join(_missing))
    subprocess.check_call([sys.executable, "-m", "pip", "install", *_missing])

import os
from typing import List, Dict, Any

import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="PharmaResearch AI", page_icon="🧬", layout="wide")

st.markdown("""
<style>
    html, body, [class*="css"], .stApp, .stMarkdown, .stTextArea, .stTextInput,
    .stSelectbox, .stSlider, .stButton, .stCaption {
        font-family: "Times New Roman", Times, serif !important;
    }
    .stApp {
        background: linear-gradient(135deg, #edf7fb 0%, #dff4f4 55%, #f5fbfc 100%);
        color: #17384a;
    }
    [data-testid="stSidebar"] {
        background: #d8eef4;
        border-right: 1px solid #99cdd5;
    }
    [data-testid="stSidebar"] * {
        color: #17384a;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
        color: #000000 !important;
    }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(115deg, #87d3dc, #48b9c5);
        border: 1px solid #65bcc6;
        color: #10384a;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(63, 154, 166, 0.15);
    }
    .hero h1 {
        color: #10384a;
        margin: 0;
        font-size: 2.2rem;
    }
    .hero p {
        color: #21586a;
        margin: .35rem 0 0 0;
    }
    .source-card {
        background: #f7fcfd;
        border: 1px solid #add7df;
        border-radius: 12px;
        padding: .9rem 1rem;
        margin: .55rem 0;
    }
    .muted { color: #5d7e8a; font-size: .9rem; }
    .answer-card {
        background: #f7fcfd;
        border-left: 4px solid #45b7c3;
        border-radius: 10px;
        padding: 1rem 1.2rem;
    }
    [data-testid="stMetric"] {
        background: #c9eaf0;
        border: 1px solid #83c4ce;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        box-shadow: 0 3px 10px rgba(48, 132, 145, 0.12);
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #17384a !important;
    }
    [data-testid="stExpander"] {
        background: rgba(247, 252, 253, 0.9);
        border: 1px solid #add7df;
        border-radius: 10px;
    }
    [data-testid="stFileUploader"] {
        background: #fff4df;
        border: 2px dashed #e09a46;
        border-radius: 12px;
        padding: 0.55rem;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #fffaf2;
        border: 1px solid #f0c27c;
        border-radius: 8px;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #7a5024 !important;
    }
    [data-testid="stTextArea"] textarea {
        background: #f7fcfd;
        border: 2px solid #b9dde5;
        border-radius: 12px;
        color: #000000;
    }
    [data-testid="stTextArea"] textarea::placeholder {
        color: #000000;
    }
    [data-testid="stTextArea"] label p {
        color: #000000 !important;
    }
    .stButton > button {
        background: #287f89;
        color: white;
        border: 1px solid #1f6972;
        border-radius: 8px;
    }
    .stButton > button:hover {
        background: #1f6972;
        color: white;
        border-color: #17545c;
    }
    hr { border-color: #b8dce2; }
</style>
<div class="hero">
  <h1>🧬 PharmaResearch AI</h1>
  <p>Enterprise RAG research assistant · Search scientific documents and trace every answer to its source.</p>
</div>
""", unsafe_allow_html=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@st.cache_resource(show_spinner="Loading semantic search model…")
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def extract_pdf(uploaded_file) -> List[Dict[str, Any]]:
    doc = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"text": text, "source": uploaded_file.name, "page": page_num})
    return pages


def split_into_chunks(pages: List[Dict[str, Any]], chunk_words: int = 180, overlap: int = 35):
    chunks = []
    for page in pages:
        words = page["text"].split()
        start = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            chunk = " ".join(words[start:end]).strip()
            if len(chunk) > 40:
                chunks.append({
                    "text": chunk,
                    "source": page["source"],
                    "page": page["page"],
                })
            if end == len(words):
                break
            start = max(end - overlap, start + 1)
    return chunks


def embed_chunks(chunks, model):
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def retrieve(question: str, chunks, vectors, model, top_k: int = 5):
    qv = model.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]
    scores = vectors @ qv
    order = np.argsort(scores)[::-1][: min(top_k, len(chunks))]
    return [{**chunks[i], "score": float(scores[i])} for i in order]


def generate_answer(question: str, hits: List[Dict[str, Any]]):
    threshold = 0.28
    if not hits or hits[0]["score"] < threshold:
        return ("I could not find sufficiently relevant evidence in the currently uploaded documents. "
                "Try rephrasing the question or upload a relevant research paper. I will not infer an answer from missing evidence.", "retrieval-only")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            context = "\n\n".join(
                f"[Source: {h['source']}, page {h['page']}]\n{h['text']}" for h in hits
            )
            response = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0.1,
                messages=[
                    {"role": "system", "content": (
                        "You are PharmaResearch AI, a research-document assistant. Answer only using the supplied context. "
                        "Do not add outside facts or invent findings. If evidence is insufficient, say so. "
                        "Distinguish reported study findings from interpretation. Include inline source references using [Source: filename, page N]. "
                        "Do not provide medical advice or make clinical decisions."
                    )},
                    {"role": "user", "content": f"Question: {question}\n\nRetrieved evidence:\n{context}"},
                ],
            )
            return response.choices[0].message.content, "openai"
        except Exception as exc:
            st.warning(f"LLM generation was unavailable ({type(exc).__name__}). Showing retrieved evidence instead.")

    # Safe local fallback: no fabricated synthesis; show the best retrieved passages.
    passages = []
    for h in hits[:3]:
        passages.append(f"**{h['source']} — page {h['page']}**\n\n> {h['text']}")
    return ("No LLM API key is configured, so this prototype is showing the most relevant retrieved passages rather than generating a synthesized answer.\n\n" + "\n\n".join(passages), "retrieval-only")


if "chunks" not in st.session_state:
    st.session_state.chunks = []
    st.session_state.vectors = None
    st.session_state.files = []

with st.sidebar:
    st.header("📚 Knowledge base")
    uploads = st.file_uploader("Upload research papers (PDF)", type=["pdf"], accept_multiple_files=True)
    chunk_words = st.slider("Chunk size (words)", 100, 350, 180, 10)
    overlap = st.slider("Chunk overlap (words)", 0, 80, 35, 5)
    top_k = st.slider("Retrieved passages", 2, 8, 5)
    build = st.button("Process documents", type="primary", use_container_width=True)
    if st.button("Clear knowledge base", use_container_width=True):
        st.session_state.chunks = []
        st.session_state.vectors = None
        st.session_state.files = []
        st.rerun()
    st.divider()
    st.caption("Model: all-MiniLM-L6-v2\n\nEmbeddings are generated locally after the model is downloaded for the first time.")
    if os.getenv("OPENAI_API_KEY"):
        st.success("LLM generation enabled")
    else:
        st.info("No OPENAI_API_KEY detected. Retrieval and source display still work; add a key for synthesized answers.")

if build:
    if not uploads:
        st.error("Upload at least one PDF first.")
    else:
        with st.spinner("Extracting documents and building the research index…"):
            all_pages = []
            names = []
            for file in uploads:
                try:
                    pages = extract_pdf(file)
                    all_pages.extend(pages)
                    names.append(file.name)
                except Exception as exc:
                    st.warning(f"Could not read {file.name}: {exc}")
            new_chunks = split_into_chunks(all_pages, chunk_words, overlap)
            if not new_chunks:
                st.error("No extractable text was found. The PDFs may be scanned images; OCR is not included in this MVP.")
            else:
                model = load_embedding_model()
                st.session_state.chunks = new_chunks
                st.session_state.vectors = embed_chunks(new_chunks, model)
                st.session_state.files = names
                st.success(f"Indexed {len(names)} PDF(s), {len(all_pages)} text pages and {len(new_chunks)} passages.")

col_a, col_b, col_c = st.columns(3)
col_a.metric("Documents indexed", len(st.session_state.files))
col_b.metric("Searchable passages", len(st.session_state.chunks))
col_c.metric("Search mode", "Semantic" if st.session_state.vectors is not None else "Not ready")

st.subheader("Ask your research question")
question = st.text_area(
    "Example: What outcomes and limitations were reported for Compound X?",
    placeholder="Ask a question grounded in the uploaded research papers…",
    height=90,
)
ask = st.button("Search and generate answer", type="primary", disabled=st.session_state.vectors is None or not question.strip())

if ask:
    with st.spinner("Retrieving relevant research evidence…"):
        model = load_embedding_model()
        hits = retrieve(question, st.session_state.chunks, st.session_state.vectors, model, top_k)
        answer, mode = generate_answer(question, hits)
    st.markdown("### Answer")
    st.markdown(f'<div class="answer-card">{answer.replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
    st.caption("Answer mode: " + ("LLM + retrieved context" if mode == "openai" else "retrieval-only"))
    st.markdown("### Retrieved evidence")
    for idx, hit in enumerate(hits, start=1):
        with st.expander(f"{idx}. {hit['source']} · Page {hit['page']} · Similarity {hit['score']:.3f}", expanded=(idx == 1)):
            st.write(hit["text"])
            st.caption("Use the source PDF to verify the surrounding context and original study details.")

st.divider()
st.caption("Research-support prototype only. Outputs are not medical advice and must be checked against the original publications by qualified researchers. The current MVP processes text-based PDFs; scanned-PDF OCR, user authentication, document permissions and production deployment are not included.")
