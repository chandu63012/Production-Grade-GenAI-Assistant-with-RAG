# RAG Assistant - IT Support

A production-grade GenAI-powered Chat Assistant using **Retrieval-Augmented Generation (RAG)** built with **FastAPI**, **Google Gemini**, and vanilla HTML/CSS/JS.

## Features
- **Retrieval-Augmented Generation (RAG)**: Ingests documents, chunks them, computes embeddings via Google Gemini, and uses semantic search to answer user queries using context.
- **In-Memory Vector Search**: Uses raw `numpy` for fast in-memory cosine similarity search (suitable for a small docs size).
- **Session Memory**: Uses an in-memory dictionary to store conversation history and context, maintaining conversation continuity without losing document grounding.
- **Frontend UI**: A clean, responsive, glassmorphic dark-theme UI with Markdown support, session management (`localStorage`), and loading indicators.
- **Controlled Hallucination**: The LLM system prompt strictly binds answers to the context chunks. If chunks are below similarity threshold, the interface responds with a safe fallback.
- **Tokens/Chunks Tracking**: Displays generation `tokensUsed` and `retrievedChunks` count per message.

## Setup Instructions

### 1. Prerequisites
- Python 3.9+
- A Google Gemini API Key

### 2. Installation
1. Clone the repository
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate # For Linux/Mac
   .\venv\Scripts\activate  # For Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Configure environment variable:
   Create a `.env` file in the root directory and add your key:
   ```
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

### 3. Running the Server
```bash
uvicorn app:app --reload
```
The server runs by default on `http://127.0.0.1:8000`. This will automatically serve the static files on the root `/` endpoint.

## Architecture

1. **Document Ingestion (`rag.py`)**:
   - Reads `docs.json`.
   - Chunks text into approx. <= 1200 chars splitting by sentences.
   - Generates embeddings using `models/text-embedding-004`.
   - Stores the text array and embedding vectors in a custom `VectorStore` (utilizing `numpy`).

2. **Similarity Search (`rag.py`)**:
   - User query generates an embedding vector.
   - Computes Cosine Similarity utilizing `np.dot` and `np.linalg.norm` to prevent precision errors.
   - Retrieves top 3 chunks (with a `0.6` threshold).

3. **LLM Orchestration (`llm.py`)**:
   - Reads chunks and forms a rigorous system prompt.
   - Stores a `ConversationHistory` using Pythons `collections.deque` and maps it via `session_id`.
   - Calls Gemini `gemini-1.5-flash-8b` with low temperature (`0.1`) to ensure output is factual and grounded.

4. **API Layer (`app.py`)**:
   - Expressed via a single `/api/chat` POST endpoint implementing FastAPI+Pydantic.
   - Separates error handling, request parsing, and metadata inclusion.

5. **Frontend Application**:
   - `static/index.html`: Base layout, calling `marked.js` externally for Markdown rendering.
   - `static/style.css`: Clean variables-based theme.
   - `static/script.js`: Captures inputs, generates `session_id`, triggers UI animations, handles errors and HTTP interaction.
