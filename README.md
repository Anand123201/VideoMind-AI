# YouTube RAG Assistant

An AI-powered YouTube question-answering application built with **Retrieval-Augmented Generation (RAG)**. It extracts video transcripts, converts them into searchable vector embeddings, and generates context-grounded answers with relevant timestamp references.

Users can ask questions about YouTube videos in English or Hindi and receive answers based on the indexed transcript.

## Key Features

- **YouTube Transcript Extraction:** Extract transcripts from supported YouTube videos.
- **Multilingual Support:** Supports English and Hindi transcript retrieval.
- **Semantic Search:** Uses Google Gemini embeddings and FAISS vector search.
- **MMR Retrieval:** Retrieves relevant and diverse transcript chunks.
- **Hybrid Retrieval Support:** Includes BM25-based retrieval functionality.
- **Advanced Retrieval:** Optional query rewriting, multi-query retrieval, and contextual compression.
- **Grounded Answers:** Generates responses using retrieved transcript context.
- **Timestamp References:** Provides transcript timestamp markers as source references.
- **Persistent Local Indexing:** Supports incremental FAISS indexing and cached embeddings.
- **LLM Fallback:** Uses Groq as the primary chat provider and Gemini as a fallback when Groq encounters rate limits.
- **RAG Evaluation:** Includes separate evaluation modules using custom diagnostics and RAGAS.

## Architecture

The application follows a Retrieval-Augmented Generation architecture with two main workflows: document indexing and question answering.

### Architecture Diagram

```mermaid
## System Architecture

The following diagram illustrates the video indexing, retrieval, and answer generation workflows.

```mermaid
flowchart TB
    A["YouTube Video URL"] --> B["Transcript Extraction"]
    B --> C["Transcript Cleaning"]
    C --> D["Text Chunking"]
    D --> E["Gemini Embeddings"]
    E --> F["FAISS Vector Store"]
    F --> G[("Local Cache")]

    H["User Question"] --> I["Query Processing"]
    I --> J["Query Rewriting (Optional)"]
    J --> K["Retriever"]
    G --> K
    K --> L["MMR / Semantic Retrieval"]
    L --> M["Relevant Chunks"]
    M --> N["Context Construction"]
    N --> O["Groq LLM"]
    O --> P{"Rate Limit?"}
    P -->|No| Q["Grounded Answer"]
    P -->|Yes| R["Gemini Fallback"]
    R --> Q
    Q --> S["Answer with Timestamps"]

### Workflow Explanation

**1. Transcript Ingestion**
- User provides a YouTube video URL.
- The application extracts the available transcript.
- English and Hindi transcript options are supported.

**2. Text Processing**
- Transcript content is cleaned and divided into smaller chunks.
- Chunk metadata retains useful video and timestamp information.

**3. Embedding Generation**
- Google Gemini converts transcript chunks into numerical vector representations.
- These embeddings capture semantic meaning.

**4. Vector Storage**
- FAISS stores and searches the generated embeddings.
- Local caching supports incremental indexing and reuse of previously processed chunks.

**5. Question Retrieval**
- User submits a question.
- The retriever searches for relevant transcript chunks.
- MMR helps retrieve diverse and relevant context.
- Optional retrieval enhancements can improve query processing.

**6. Answer Generation**
- Retrieved context is passed to Groq for answer generation.
- If Groq encounters a rate-limit error, the application attempts to use Gemini as a fallback.
- The generated answer includes relevant timestamp references.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Programming Language | Python |
| LLM Provider | Groq |
| Fallback LLM | Google Gemini |
| Embeddings | Google Gemini |
| Framework | LangChain |
| Vector Database | FAISS |
| Retrieval | MMR, BM25 support |
| Transcript Extraction | YouTube Transcript API |
| Evaluation | RAGAS, custom evaluation |
| Environment Management | Python dotenv |

## Requirements

- Python 3.10 or newer recommended.
- Google AI Studio API key.
- Groq API key.
- Internet connection.
- No local GPU required for cloud-based embeddings and generation.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd youtube_rag_cloud
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key

GROQ_MODEL=openai/gpt-oss-20b
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

Use model IDs available to your API accounts. Never upload your `.env` file or expose API keys publicly.

### 5. Run the Application

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## Deployment – Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. Visit https://share.streamlit.io/
3. Create a new application.
4. Select your GitHub repository and branch.
5. Set the main file path to `app.py`.
6. Open the application's Secrets settings.
7. Configure the required API credentials and model settings.

Example Streamlit secrets:

```toml
GOOGLE_API_KEY = "your_google_api_key"
GROQ_API_KEY = "your_groq_api_key"

GROQ_MODEL = "openai/gpt-oss-20b"
GEMINI_CHAT_MODEL = "gemini-3.5-flash-lite"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
```

Do not commit actual credentials to GitHub.

## Important Implementation Notes

- Gemini embeddings and chat generation consume API quota.
- Groq is the primary answer-generation provider; Gemini fallback is attempted for rate-limit errors.
- The fallback depends on Gemini model availability and remaining API quota.
- Re-index videos when changing the embedding model because embeddings from different models are not interchangeable.
- Local FAISS cache files are excluded from Git using `.gitignore`.
- Streamlit Community Cloud's local filesystem should not be treated as permanent storage. Cached indexes may need to be rebuilt after restarts or redeployments.
- Query rewriting, multi-query retrieval, and contextual compression can increase API usage and response time.
- Timestamp references are useful source pointers, not guaranteed word-level citations.
- RAGAS and custom evaluation scripts are maintained separately from the public Chat and About interface.
- The application is a project prototype and does not currently provide production-grade authentication, rate limiting, or persistent multi-user storage.

## Troubleshooting

### API Key Missing

Check that your `.env` file is in the project root or that the required credentials are configured in Streamlit Secrets.

### Groq Rate Limit

Check your Groq usage limits. The application attempts Gemini fallback when it detects a rate-limit error.

### Gemini Model Not Found

Verify that the selected model ID is supported by your Google AI Studio API account.

### YouTube Transcript Unavailable

Some videos have disabled, restricted, or unavailable captions. Try another video or a supported transcript language.

### FAISS Installation Error

Use Python 3.10 or 3.11 in a fresh virtual environment and reinstall dependencies.

## Future Improvements

- Persistent cloud-based vector storage.
- User authentication and session isolation.
- Improved hybrid search and reranking.
- Advanced retrieval evaluation.
- Production monitoring and error tracking.

---

**YouTube RAG Assistant – Ask questions. Retrieve context. Get grounded answers.**