r"""
YouTube RAG Assistant
Cloud-based embeddings and generation with Google Gemini, FAISS, and Streamlit.

Run locally:
    python -m venv .venv
    # Windows PowerShell:
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    # Add GOOGLE_API_KEY to .env
    python -m streamlit run app.py

Keep .env private. Never commit your API key.
"""

import os
import re
import time
import json
import hashlib
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from pathlib import Path
from typing import Any
from ragas_evaluation import (
    create_ragas_metrics,
    run_ragas_evaluation,
    run_ragas_batch_evaluation,
)
from hybrid_retrieval import (
    create_bm25_index,
    bm25_search,
    reciprocal_rank_fusion,
)

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from rag_evaluation import evaluate_test_case, evaluate_answer_relevance
from evaluation_dataset import EVALUATION_DATASET

load_dotenv()

st.set_page_config(page_title="YouTube RAG Assistant", page_icon="🎥", layout="wide")
st.markdown("""
<style>
/* Increase tab label size */
.stTabs [data-baseweb="tab"] {
    font-size: 18px !important;
    padding: 12px 16px !important;
}

/* Increase tab label weight */
.stTabs [data-baseweb="tab"] p {
    font-size: 18px !important;
    font-weight: 600 !important;
}

/* Increase normal information messages */
.stAlert p {
    font-size: 17px !important;
}

/* Increase button text */
.stButton button {
    font-size: 16px !important;
    padding: 8px 18px !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --ink: #172033;
    --muted: #68758b;
    --line: #e7ebf3;
    --accent: #6757e8;
    --accent2: #8b5cf6;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #f7f8fc 0%, #f4f6fb 100%);
    color: var(--ink);
}

.block-container {
    max-width: 100%;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

[data-testid="stSidebar"] {
    background: #10182a;
    border-right: 1px solid #26314a;
}

[data-testid="stSidebar"] * {
    color: #e8edfa !important;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
    color: #aab6ce !important;
}

[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #1b2740 !important;
    border-color: #35415b !important;
}

.hero {
    padding: 30px 34px;
    border-radius: 24px;
    color: white;
    background: linear-gradient(120deg, #171f3a, #3f3a87, #7057d9);
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-family: Manrope, sans-serif;
    font-size: 34px;
    font-weight: 800;
}

.hero p {
    color: #e1e3fa;
    font-size: 14px;
}

.section-head {
    font-family: Manrope, sans-serif;
    color: #1b2540;
    font-size: 21px;
    font-weight: 800;
}

.section-sub {
    color: #77839a;
    font-size: 13px;
    margin-bottom: 16px;
}

.metric-card, .panel {
    background: white;
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(25,39,73,.035);
    margin-bottom: 16px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #eaedf5;
    padding: 6px;
    border-radius: 14px;
}

.stTabs [aria-selected="true"] {
    background: white !important;
    color: #5142cb !important;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 14px;
}

[data-testid="stExpander"] {
    background: white;
    border: 1px solid var(--line);
    border-radius: 13px;
}

hr {
    border-color: var(--line);
}

/* Dashboard metric cards */
[data-testid="stMetric"] {
    background: white;
    padding: 20px 22px;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
    transition: all 0.2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 7px 18px rgba(15, 23, 42, 0.09);
}

[data-testid="stMetricLabel"] {
    color: #64748b;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #1e293b;
    font-size: 25px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)


DEFAULT_CHAT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001"
)

EMBEDDING_BATCH_SIZE = 10
EMBEDDING_BATCH_DELAY_SECONDS = 10
EMBEDDING_MAX_RETRIES = 5


def get_api_key() -> str | None:
    """Read the key from Streamlit secrets or the local environment."""
    try:
        key = st.secrets.get("GOOGLE_API_KEY")
        if key:
            return str(key)
    except Exception:
        pass
    return os.getenv("GOOGLE_API_KEY")
def get_groq_api_key() -> str | None:
    """Read Groq API key from Streamlit secrets or environment."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return str(key)
    except Exception:
        pass

    return os.getenv("GROQ_API_KEY")

def get_models(
    api_key: str,
    chat_model: str,
    embedding_model: str,
    groq_api_key: str,
    groq_model: str,
):
    """Create Groq chat and Gemini embedding clients."""

    return (
        ChatGroq(
            model=groq_model,
            groq_api_key=groq_api_key,
            temperature=0.2,
        ),
        GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=api_key,
        ),
    )
def get_gemini_fallback(api_key: str):
    """Create Gemini chat model as a fallback for Groq."""

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash"),
        google_api_key=api_key,
        temperature=0.2,
    )


def content_to_text(content: Any) -> str:
    """Normalize Gemini response content, which may be text or text blocks."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def is_quota_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        marker in message
        for marker in ("resource_exhausted", "429", "quota exceeded", "rate limit")
    )


def _document_cache_key(doc: Document) -> str:
    """Stable key for a transcript chunk, including its source video."""
    payload = "|".join([
        str(doc.metadata.get("video_id", "")),
        str(doc.metadata.get("timestamp", "")),
        doc.page_content,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def create_faiss_index_checkpointed(
    docs: list[Document],
    embeddings: GoogleGenerativeAIEmbeddings,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> tuple[FAISS, int, int, list[str]]:
    """
    Load a compatible local index, embed only missing chunks, and checkpoint
    after every successful batch. The cache is local to this project folder.
    """
    if not docs:
        raise ValueError("No transcript chunks were generated.")

    safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", embedding_model)
    cache_dir = (
        Path(__file__).resolve().parent
        / ".rag_cache"
        / f"{safe_model}_chunk{chunk_size}_overlap{chunk_overlap}"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_dir = cache_dir / "faiss_index"
    manifest_path = cache_dir / "manifest.json"

    manifest = {"completed_keys": [], "video_ids": []}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            st.warning("The embedding cache manifest is unreadable; starting a fresh cache.")
            manifest = {"completed_keys": [], "video_ids": []}

    completed_keys = set(manifest.get("completed_keys", []))
    if (index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists():
        vector_store = FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        vector_store = None
        completed_keys = set()

    missing_docs = []
    seen_in_request = set()
    for doc in docs:
        key = _document_cache_key(doc)
        if key not in completed_keys and key not in seen_in_request:
            missing_docs.append(doc)
            seen_in_request.add(key)

    total_missing = len(missing_docs)
    if total_missing == 0 and vector_store is not None:
        cached_videos = sorted(set(manifest.get("video_ids", [])))
        st.success("All requested transcript chunks were already cached. No new embeddings needed.")
        return vector_store, 0, len(docs), cached_videos

    batch_total = (total_missing + batch_size - 1) // batch_size
    embedded_this_run = 0
    progress_bar = st.progress(
        0,
        text="Preparing video for indexing...",
    )

    for start in range(0, total_missing, batch_size):
        batch = missing_docs[start:start + batch_size]
        batch_number = (start // batch_size) + 1

        # Daily quota exhaustion is not a transient rate-limit condition.
        # Stop immediately instead of sleeping through repeated retries.
        for attempt in range(EMBEDDING_MAX_RETRIES + 1):
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                break
            except Exception as exc:
                message = str(exc).lower()
                daily_quota = (
                    "per_day" in message
                    or "per day" in message
                    or "requests per day" in message
                )
                if daily_quota:
                    raise RuntimeError(
                        "Gemini's daily embedding quota is exhausted. "
                        "The successfully embedded batches have been saved. "
                        "Wait for the quota reset, then run indexing again to resume."
                    ) from exc
                if not is_quota_error(exc) or attempt >= EMBEDDING_MAX_RETRIES:
                    raise
                delay = min(20 * (2 ** attempt), 120)
                st.warning(
                    f"Temporary embedding rate limit on batch {batch_number}/{batch_total}. "
                    f"Retrying in {delay} seconds (attempt {attempt + 1}/{EMBEDDING_MAX_RETRIES})."
                )
                time.sleep(delay)

        # Save the FAISS index after every successful batch.
        vector_store.save_local(str(index_dir))
        completed_keys.update(_document_cache_key(doc) for doc in batch)
        known_videos = set(manifest.get("video_ids", []))
        known_videos.update(
            str(doc.metadata.get("video_id"))
            for doc in batch if doc.metadata.get("video_id")
        )
        manifest = {
            "completed_keys": sorted(completed_keys),
            "video_ids": sorted(known_videos),
        }
        temp_manifest = manifest_path.with_suffix(".tmp")
        temp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temp_manifest.replace(manifest_path)

        embedded_this_run += len(batch)
        done = start + len(batch)
        progress_bar.progress(
            done / max(total_missing, 1),
            text="Processing video transcripts...",
        )
        if start + batch_size < total_missing:
            time.sleep(EMBEDDING_BATCH_DELAY_SECONDS)

    if vector_store is None:
        raise RuntimeError("FAISS index could not be created.")
    return vector_store, embedded_this_run, len(docs), sorted(set(manifest.get("video_ids", [])))


def extract_video_id(value: str) -> str:
    value = value.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value
    patterns = (
        r"(?:youtube\.com/watch\?.*v=)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/embed/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/shorts/)([A-Za-z0-9_-]{11})",
    )
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            return match.group(1)
    raise ValueError("Enter a valid YouTube URL or 11-character video ID.")


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def timestamp_to_seconds(timestamp: str) -> int:
    try:
        parts = [int(part) for part in timestamp.split(":")]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
    except (TypeError, ValueError):
        pass
    return 0




@st.cache_data(show_spinner=False, ttl=3600)
def fetch_transcript(video_id: str, language: str) -> list[dict[str, Any]]:
    """Fetch Hindi or English captions automatically."""

    api = YouTubeTranscriptApi()

    try:
        transcript_list = api.list(video_id)

        # Determine language priority
        if language == "English":
            priority = ["en", "hi"]
        elif language == "Hindi":
            priority = ["hi", "en"]
        else:
            priority = ["en", "hi"]

        transcript = None

        # Prefer the selected language
        for lang in priority:
            try:
                transcript = transcript_list.find_transcript([lang])
                break
            except Exception:
                continue

        # If neither language exists, use any available transcript
        if transcript is None:
            transcript = next(iter(transcript_list))

        fetched = transcript.fetch()

    except Exception as exc:
        raise RuntimeError(
            f"Transcript unavailable: {type(exc).__name__}: {exc}"
        ) from exc

    items = [
        {
            "text": str(snippet.text),
            "start": float(snippet.start),
            "duration": float(snippet.duration),
        }
        for snippet in fetched
    ]

    if not items:
        raise ValueError("No transcript text was returned.")

    return items




def parse_manual_transcript(text: str) -> list[dict[str, Any]]:
    """
    Convert a UTF-8 text transcript into transcript items.
    Timestamped lines such as [01:23] text or 01:23 text retain timestamps.
    Plain text is accepted, but timestamp citations will be unavailable.
    """
    items = []
    timestamp_pattern = re.compile(
        r"^\s*\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*(.*)$"
    )

    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue

        match = timestamp_pattern.match(cleaned)
        if match:
            timestamp_text, content = match.groups()
            start = timestamp_to_seconds(timestamp_text)
            if content.strip():
                items.append({
                    "text": content.strip(),
                    "start": float(start),
                    "duration": 0.0,
                })
        else:
            items.append({
                "text": cleaned,
                "start": 0.0,
                "duration": 0.0,
            })

    if not items:
        raise ValueError("The uploaded transcript is empty.")
    return items


def make_documents(
    transcript_items: list[dict[str, Any]],
    video_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split timestamped transcript text and attach video metadata."""
    lines = [
        f"[{format_timestamp(item['start'])}] {item['text']}"
        for item in transcript_items
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n", ". ", " ", ""],
    )
    docs = splitter.create_documents(["\n".join(lines)])
    for index, doc in enumerate(docs):
        timestamps = re.findall(
            r"\[(\d{2}:\d{2}(?::\d{2})?)\]", doc.page_content
        )
        doc.metadata.update(
            {
                "video_id": video_id,
                "chunk_id": index,
                "timestamp": timestamps[0] if timestamps else "unknown",
                "source": f"https://www.youtube.com/watch?v={video_id}",
            }
        )
    return docs


def rewrite_query(llm, question: str) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the user's question as one concise search query. "
                "Preserve names and technical terms. Do not answer it.",
            ),
            ("human", "{question}"),
        ]
    )
    response = llm.invoke(prompt.format_messages(question=question))
    return content_to_text(response.content)


def make_alternative_queries(llm, question: str) -> list[str]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Generate three distinct search queries for retrieving evidence "
                "to answer the user's question. Return one query per line. "
                "Do not answer the question.",
            ),
            ("human", "{question}"),
        ]
    )
    result = content_to_text(
        llm.invoke(prompt.format_messages(question=question)).content
    )
    return [
        line.strip(" -•\t")
        for line in result.splitlines()
        if line.strip()
    ][:3]

def get_bm25_index(vector_store):
    """Reuse BM25 index until the FAISS document collection changes."""

    documents = list(
        vector_store.docstore._dict.values()
    )

    if not documents:
        raise ValueError("No documents available for BM25 indexing.")

    document_signature = (
        id(vector_store),
        len(documents),
    )

    if (
        st.session_state.get("bm25_signature") != document_signature
    ):
        bm25_index = create_bm25_index(documents)

        st.session_state.bm25_index = bm25_index
        st.session_state.bm25_documents = documents
        st.session_state.bm25_signature = document_signature

    return (
        st.session_state.bm25_index,
        st.session_state.bm25_documents,
    )

def retrieve(
    vector_store,
    llm,
    question: str,
    top_k: int,
    use_query_rewrite: bool,
    use_multi_query: bool,
    video_id: str | None = None,
) -> list[Document]:
    """Retrieve evidence using hybrid BM25 and FAISS search."""

    queries = [question]

    if use_query_rewrite:
        try:
            rewritten = rewrite_query(llm, question)
            if rewritten:
                queries.append(rewritten)
        except Exception:
            pass

    if use_multi_query:
        try:
            queries.extend(make_alternative_queries(llm, question))
        except Exception:
            pass

    bm25_index, all_documents = get_bm25_index(vector_store)

    if video_id:
        bm25_documents = [
            doc for doc in all_documents
            if doc.metadata.get("video_id") == video_id
        ]
    else:
        bm25_documents = all_documents

    if not bm25_documents:
        return []

    if video_id:
        bm25_index = create_bm25_index(bm25_documents)

    # Store rankings from both retrieval systems.
    bm25_rankings = []
    faiss_rankings = []

    metadata_filter = {"video_id": video_id} if video_id else None

    for query in queries:

        # BM25 keyword search.
        bm25_results = bm25_search(
            bm25_index,
            bm25_documents,
            query,
            top_k=top_k,
        )

        bm25_rankings.append(bm25_results)

        # FAISS semantic search.
        search_kwargs = {
            "k": top_k,
            "fetch_k": max(20, top_k * 5),
            "lambda_mult": 0.65,
        }

        if metadata_filter:
            search_kwargs["filter"] = metadata_filter

        faiss_results = vector_store.max_marginal_relevance_search(
            query,
            **search_kwargs,
        )

        faiss_rankings.append(faiss_results)

    # Combine BM25 and FAISS rankings using RRF.
    all_rankings = bm25_rankings + faiss_rankings

    final_documents = reciprocal_rank_fusion(
        all_rankings,
        k=60,
        top_k=max(top_k, 4),
    )

    return final_documents


def compress_documents(llm, question: str, docs: list[Document]) -> list[Document]:
    """Keep only question-relevant evidence; this adds LLM calls and latency."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Extract only evidence directly relevant to the question. "
                "Do not add facts. Preserve timestamp markers. If irrelevant, "
                "return exactly [IRRELEVANT].",
            ),
            ("human", "Question: {question}\n\nTranscript chunk:\n{chunk}"),
        ]
    )
    compressed = []
    for doc in docs:
        result = content_to_text(
            llm.invoke(
                prompt.format_messages(question=question, chunk=doc.page_content)
            ).content
        )
        if result and result != "[IRRELEVANT]":
            compressed.append(Document(page_content=result, metadata=doc.metadata))
    return compressed or docs


def build_context(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(
        f"Source video ID: {doc.metadata.get('video_id', 'unknown')}\n"
        f"Source timestamp: {doc.metadata.get('timestamp', 'unknown')}\n"
        f"Source URL: {doc.metadata.get('source', '')}\n{doc.page_content}"
        for doc in docs
    )


def answer_question(
    llm,
    question: str,
    docs: list[Document],
    history: list[dict[str, str]],
    fallback_llm=None,
) -> str:
    history_text = "\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in history[-4:]
    ) or "No previous conversation."

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a YouTube transcript question-answering assistant.\n"
                "LANGUAGE REQUIREMENT:\n"
                "1. ALWAYS respond entirely in English.\n"
                "2. Never generate Hindi or Devanagari text.\n"
                "3. Translate relevant Hindi transcript evidence into English "
                "before explaining it.\n"
                "4. The language of the transcript must NEVER determine "
                "the language of your response.\n"
                "5. Keep technical terms in English.\n"
                "Rules:\n"
                "1. Answer only from the transcript evidence supplied below.\n"
                "2. Do not use outside knowledge or invent facts.\n"
                "3. If evidence is insufficient, say exactly: "
                "'I couldn't find enough information in the video to answer that.'\n"
                "4. Cite timestamps in square brackets only when they appear "
                "in the evidence.\n"
                "5. Use conversation history only to resolve references; "
                "all factual claims must be supported by the evidence.\n"
                "6. Be clear and concise.",
            ),
            (
                "human",
                "Conversation history:\n{history}\n\n"
                "Transcript evidence:\n{context}\n\n"
                "Question: {question}",
            ),
        ]
    )
    messages = prompt.format_messages(
    history=history_text,
    context=build_context(docs),
    question=question,
    )

    try:
        response = llm.invoke(messages)

    except Exception as exc:
        error_message = str(exc).lower()

        is_rate_limit = (
            "429" in error_message
            or "rate_limit" in error_message
            or "rate limit" in error_message
            or "resource_exhausted" in error_message
        )

        if not is_rate_limit or fallback_llm is None:
            raise

        st.warning("Primary AI service limit reached. Switching to Gemini...")

        response = fallback_llm.invoke(messages)

    return content_to_text(response.content)

def grounding_overlap(answer: str, docs: list[Document]) -> float:
    """Simple diagnostic overlap, not a formal faithfulness metric."""
    answer_words = {
        word.lower() for word in re.findall(r"\b[a-zA-Z]{4,}\b", answer)
    }
    context_words = {
        word.lower()
        for word in re.findall(
            r"\b[a-zA-Z]{4,}\b",
            " ".join(doc.page_content for doc in docs),
        )
    }
    if not answer_words:
        return 0.0
    return round(len(answer_words & context_words) / len(answer_words), 2)

# ------------------------------ UI ---------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-kicker">AI-POWERED KNOWLEDGE ASSISTANT</div>
    <h1>YouTube RAG Studio</h1>
    <p>
        Turn YouTube videos into searchable knowledge.
        Ask questions and get accurate, context-grounded answers from your videos.
    </p>
    <div class="hero-chip">Gemini · FAISS · Retrieval-Augmented Generation</div>
</div>
""", unsafe_allow_html=True)

api_key = get_api_key()
if not api_key:
    st.error(
        "GOOGLE_API_KEY is missing. Add it to your local .env file or "
        "Streamlit Community Cloud Secrets."
    )
    st.code('GOOGLE_API_KEY="your_key_here"')
    st.stop()

with st.sidebar:
    st.header("⚙️ Configuration")

    groq_model = st.text_input(
        "Groq chat model",
        value=DEFAULT_CHAT_MODEL
    )

    embedding_model = st.text_input(
        "Gemini embedding model",
        value=DEFAULT_EMBEDDING_MODEL
    )

    chunk_size = st.slider("Chunk size", 400, 1400, 900, 100)
    chunk_overlap = st.slider("Chunk overlap", 50, 250, 150, 25)
    top_k = st.slider("Retrieved chunks", 2, 8, 4)

    language = st.selectbox(
        "Preferred transcript language",
        ["Auto (Hindi or English)", "English", "Hindi"],
        index=0
    )

    use_query_rewrite = st.checkbox("Query rewriting", value=True)
    use_multi_query = st.checkbox("Multi-query retrieval", value=False)

    use_compression = st.checkbox(
        "Contextual compression (additional LLM calls)",
        value=False
    )

groq_api_key = get_groq_api_key()

if not groq_api_key:
    st.error("GROQ_API_KEY is missing. Add it to your .env file.")
    st.stop()

try:
    llm, embeddings = get_models(
        api_key=api_key,
        chat_model=groq_model,
        embedding_model=embedding_model,
        groq_api_key=groq_api_key,
        groq_model=groq_model,
    )
    fallback_llm = get_gemini_fallback(api_key)
except Exception as exc:
    st.error(f"Could not initialize Groq and Gemini clients: {exc}")
    st.stop()

# Initialize session state
if "ragas_metrics" not in st.session_state:
    st.session_state.ragas_metrics = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "video_ids" not in st.session_state:
    st.session_state.video_ids = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "rag_evaluation_results" not in st.session_state:
    st.session_state.rag_evaluation_results = []

if "rag_evaluation_checkpoint" not in st.session_state:
    st.session_state.rag_evaluation_checkpoint = {}
# Restore saved FAISS index after Streamlit restart
if st.session_state.vector_store is None:
    safe_model = re.sub(
        r"[^a-zA-Z0-9_.-]+", "_", embedding_model
    )

    cache_dir = (
        Path(__file__).resolve().parent
        / ".rag_cache"
        / f"{safe_model}_chunk{chunk_size}_overlap{chunk_overlap}"
    )

    index_dir = cache_dir / "faiss_index"
    manifest_path = cache_dir / "manifest.json"

    if (
        manifest_path.exists()
        and (index_dir / "index.faiss").exists()
        and (index_dir / "index.pkl").exists()
    ):
        try:
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )

            restored_store = FAISS.load_local(
                str(index_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )

            st.session_state.vector_store = restored_store
            st.session_state.video_ids = sorted(
                set(manifest.get("video_ids", []))
            )

        except Exception as exc:
            st.error(f"Saved index restoration failed: {exc}")
  
# Main navigation
chat_tab, about_tab = st.tabs([
    "💬 Chat",
    "ℹ️ About"
])


# Chat section
with chat_tab:
    st.subheader("1. Index YouTube videos")

    video_urls_text = st.text_area(
        "Enter one YouTube URL or video ID per line (up to 10 videos)",
        placeholder=(
            "https://www.youtube.com/watch?v=VIDEO_ID_1\n"
            "https://www.youtube.com/watch?v=VIDEO_ID_2\n"
            "https://www.youtube.com/watch?v=VIDEO_ID_3"
        ),
        height=120,
    )

    st.caption(
        "All supplied videos are combined into one FAISS index. "
        "Each transcript chunk keeps its original video ID and timestamp. "
        "Successful embedding batches are saved locally and reused on later runs."
    )

    manual_transcript_files = st.file_uploader(
        "Optional: upload transcript .txt files if YouTube blocks caption fetching",
        type=["txt"],
        accept_multiple_files=True,
        help=(
            "Name each file with its exact 11-character YouTube video ID, "
            "for example 5hjrPILA3-8.txt. Timestamped lines such as [01:23] "
            "preserve citation timestamps."
        ),
    )

    manual_transcripts = {}

    for uploaded_file in manual_transcript_files or []:
        file_video_id = os.path.splitext(uploaded_file.name)[0].strip()

        try:
            if not re.fullmatch(r"[A-Za-z0-9_-]{11}", file_video_id):
                st.warning(
                    f"Skipping {uploaded_file.name}: filename must be the exact "
                    "11-character YouTube video ID plus .txt."
                )
                continue

            manual_text = uploaded_file.getvalue().decode("utf-8-sig")
            manual_transcripts[file_video_id] = parse_manual_transcript(manual_text)
            st.caption(f"Loaded manual transcript for {file_video_id}.")

        except (UnicodeDecodeError, ValueError) as upload_exc:
            st.warning(f"Could not read {uploaded_file.name}: {upload_exc}")
    if st.button("📥 Load and index videos", type="primary"):
        try:
            raw_urls = [line.strip() for line in video_urls_text.splitlines() if line.strip()]
            if not raw_urls:
                st.error("Enter at least one YouTube URL or video ID.")
                st.stop()
            if len(raw_urls) > 10:
                st.error("Please index no more than 10 videos at a time.")
                st.stop()

            video_ids = []
            for raw_url in raw_urls:
                parsed_id = extract_video_id(raw_url)
                if parsed_id not in video_ids:
                    video_ids.append(parsed_id)

            all_docs = []
            failed_videos = []
            progress = st.progress(0, text="Starting transcript collection...")

            for index, current_video_id in enumerate(video_ids):
                try:
                    if current_video_id in manual_transcripts:
                        transcript_items = manual_transcripts[current_video_id]
                        transcript_source = "uploaded transcript"
                    else:
                        try:
                            with st.spinner(
                                f"Fetching transcript {index + 1}/{len(video_ids)}..."
                            ):
                                transcript_items = fetch_transcript(
                                    current_video_id, language
                                )
                            transcript_source = "YouTube captions"
                        except Exception as fetch_exc:
                            if current_video_id in manual_transcripts:
                                transcript_items = manual_transcripts[current_video_id]
                                transcript_source = "uploaded transcript"
                            else:
                                raise RuntimeError(
                                    f"Automatic transcript fetch failed ({fetch_exc}). "
                                    "Upload a .txt transcript named "
                                    f"{current_video_id}.txt and try again."
                                ) from fetch_exc

                    current_docs = make_documents(
                        transcript_items, current_video_id, chunk_size, chunk_overlap
                    )
                    all_docs.extend(current_docs)
                    st.caption(
                        f"{current_video_id}: {len(current_docs)} chunks from "
                        f"{transcript_source}."
                    )
                except Exception as video_exc:
                    failed_videos.append((current_video_id, str(video_exc)))

                progress.progress(
                    (index + 1) / len(video_ids),
                    text=f"Processed {index + 1}/{len(video_ids)} videos",
                )

            for failed_id, reason in failed_videos:
                st.warning(f"Could not load {failed_id}: {reason}")

            successful_video_ids = sorted({
                doc.metadata.get("video_id") for doc in all_docs
                if doc.metadata.get("video_id")
            })
            if not all_docs:
                st.error("No transcripts could be loaded. Check the URLs and caption availability.")
                st.stop()

            st.info("Your video is being prepared. This may take a few minutes.")
            with st.spinner("Loading saved embeddings and indexing only missing chunks..."):
                store, embedded_now, requested_count, cached_video_ids = (
                    create_faiss_index_checkpointed(
                        all_docs,
                        embeddings,
                        embedding_model,
                        chunk_size,
                        chunk_overlap,
                    )
                )

            st.session_state.vector_store = store
            st.session_state.video_ids = cached_video_ids
            st.session_state.chat_history = []
            st.session_state.rag_evaluation_results = []
            st.session_state.rag_evaluation_checkpoint = {}
            st.success(
                f"Index ready. {embedded_now} new chunks embedded; "
                f"{requested_count - embedded_now} requested chunks reused or already cached. "
                f"Cached videos: {len(cached_video_ids)}."
            )
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")
            if is_quota_error(exc):
                st.warning(
                    "Gemini embedding quota is still exhausted. Wait for the quota "
                    "window to reset, check Google AI Studio rate limits, or review "
                    "your project's tier and billing settings."
                )


    if st.session_state.vector_store is not None:
        st.divider()
        st.subheader("2. Ask questions about the video")
        

        video_scope_options = ["All indexed videos"] + st.session_state.video_ids
        selected_video_scope = st.selectbox(
            "Search scope",
            video_scope_options,
            help="Choose one video to isolate retrieval, or search across all indexed videos.",
            key="rag_video_scope",
        )
        selected_video_id = (
            selected_video_scope if selected_video_scope != "All indexed videos" else None
        )

        question = st.chat_input("Ask a question about this video...")
        if question:
            st.session_state.chat_history.append({"question": question, "answer": ""})
            try:
                with st.spinner("Retrieving relevant transcript evidence..."):
                    retrieved_docs = retrieve(
                        st.session_state.vector_store,
                        llm,
                        question,
                        top_k,
                        use_query_rewrite,
                        use_multi_query,
                        video_id=selected_video_id,
                    )
                    if use_compression:
                        retrieved_docs = compress_documents(llm, question, retrieved_docs)

                    with st.chat_message("assistant"):
                        answer = answer_question(
                            llm,
                            question,
                            retrieved_docs,
                            st.session_state.chat_history[:-1],
                            fallback_llm=fallback_llm,
                        )
                st.session_state.chat_history[-1]["answer"] = answer

                st.subheader("Answer")
                st.write(answer)

                with st.expander("🔎 Retrieved evidence"):
                    for index, doc in enumerate(retrieved_docs, start=1):
                        timestamp = doc.metadata.get("timestamp", "unknown")
                        seconds = timestamp_to_seconds(timestamp)
                        source = doc.metadata.get("source", "")
                        st.markdown(
                            f"**Chunk {index} — [{timestamp}]**\n\n{doc.page_content}"
                        )
                        if source:
                            st.markdown(
                                f"[Open video at {timestamp}]({source}&t={seconds}s)"
                            )
            except Exception as exc:
                st.session_state.chat_history[-1]["answer"] = (
                    f"Sorry, I encountered an error: {exc}"
                )
                st.exception(exc)

        
    with st.expander("💬 Conversation history"):
        for item in st.session_state.chat_history:
            if item["answer"]:
                st.markdown(f"**You:** {item['question']}")
                st.markdown(f"**Assistant:** {item['answer']}")

    if st.button("Clear indexed videos and conversation"):
        st.session_state.vector_store = None
        st.session_state.video_ids = []
        st.session_state.chat_history = []
        st.session_state.rag_evaluation_results = []
        st.session_state.rag_evaluation_checkpoint = {}
        st.rerun()
        


# About section
with about_tab:
    st.markdown(
        "<h2 style='font-size:30px;'>About YouTube RAG Studio</h2>",
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style='font-size:18px; line-height:1.7;'>
    <b>YouTube RAG Studio</b> is an AI-powered application that converts
    YouTube video transcripts into searchable knowledge.

    Users can ask questions about indexed videos and receive answers
    based on relevant transcript content.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("<h3 style='font-size:24px;'>How It Works</h3>",
                unsafe_allow_html=True)

    st.markdown("""
    <div style='font-size:17px; line-height:1.8;'>
    1. <b>Transcript Extraction:</b> Fetches video transcripts in Hindi or English.<br>
    2. <b>Text Processing:</b> Splits transcripts into smaller chunks.<br>
    3. <b>Embeddings:</b> Converts text chunks into numerical representations using Gemini embeddings.<br>
    4. <b>Vector Storage:</b> Stores embeddings in a FAISS vector database.<br>
    5. <b>Retrieval:</b> Finds relevant chunks based on the user's question.<br>
    6. <b>Answer Generation:</b> Uses Groq to generate context-based answers.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("<h3 style='font-size:24px;'>Technology Stack</h3>",
                unsafe_allow_html=True)

    st.markdown("""
    <div style='font-size:17px; line-height:1.8;'>
    - <b>Frontend:</b> Streamlit<br>
    - <b>Programming Language:</b> Python<br>
    - <b>LLM:</b> Groq<br>
    - <b>Embeddings:</b> Gemini Embedding<br>
    - <b>Vector Database:</b> FAISS<br>
    - <b>RAG Framework:</b> LangChain<br>
    - <b>Evaluation:</b> RAGAS and custom evaluation metrics
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("<h3 style='font-size:24px;'>Key Features</h3>",
                unsafe_allow_html=True)

    st.markdown("""
    <div style='font-size:17px; line-height:1.8;'>
    - Hindi and English transcript support<br>
    - Semantic search using FAISS<br>
    - Query rewriting and optional multi-query retrieval<br>
    - Optional contextual compression<br>
    - Timestamp-based source references<br>
    - Faithfulness and Answer Relevancy evaluation<br>
    - Persistent vector index storage
    </div>
    """, unsafe_allow_html=True)
st.divider()
st.caption(
    "Privacy note: transcript text and questions sent to Gemini are processed "
    "by Google's API. Do not index private or sensitive video content."
)
