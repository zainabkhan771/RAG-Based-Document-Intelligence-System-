
# RAG-Based Document Intelligence System

A production-ready, locally runnable Retrieval-Augmented Generation (RAG) system with a Streamlit interface. Users can upload multiple PDF files to build a local semantic knowledge base using local embeddings (`all-MiniLM-L6-v2`) and a local vector index (`faiss-cpu`), then ask natural language questions answered by the Groq API (`llama-3.1-8b-instant`) with source citations.

## Features

- **Local PDF Processing**: Parses PDF layout and extracts text page-by-page.
- **Metadata-Preserving Chunking**: Chunks text while retaining source file name and page numbers, enabling accurate citations.
- **Offline Embeddings**: Generates embeddings locally using the HuggingFace Sentence Transformers `all-MiniLM-L6-v2` model (no external API keys required for embeddings).
- **Fast Vector Storage**: Relies on a local `FAISS` index for semantic similarity search.
- **Strict Grounded Generation**: Leverages `llama3-8b-8192` via Groq with a low-temperature, fact-grounded system prompt. Responses strictly rely on retrieved context and fall back to *"I don't know"* if the answer is missing.
- **Interactive UI**: Clean, modern Streamlit UI with sidebar statistics, file tracking, index status, and a chat interface.

---

## Technical Stack

- **Frontend**: Streamlit
- **Backend**: Python
- **Document Processing**: `pdfplumber`, `langchain-text-splitters`
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Database**: `faiss-cpu`
- **LLM**: `groq` SDK (`llama3-8b-8192`)

---

## Setup Instructions

### 1. Clone/Open the Workspace
Ensure you are in the project root folder:
```bash
cd RAGSystem
```

### 2. Install Dependencies
Install all required Python packages using `pip`:
```bash
pip install -r requirements.txt
```

### 3. Run the Application
Start the Streamlit application:
```bash
streamlit run app.py
```

---

## How to Use

1. **API Key Setup**:
   Obtain a free Groq API key from [console.groq.com](https://console.groq.com/). Enter your key in the **Groq API Key** text input in the sidebar, or set it as an environment variable:
   - On Windows (PowerShell): `$env:GROQ_API_KEY="gsk_..."`
   - On Windows (CMD): `set GROQ_API_KEY=gsk_...`
   - On Linux/macOS: `export GROQ_API_KEY="gsk_..."`

2. **Upload Documents**:
   Use the file uploader in the sidebar to upload one or more PDF documents. The app will extract the text, split it into chunks, generate embeddings locally, and update the FAISS index.

3. **Explore System Status**:
   The sidebar will display system health indicators, including processed file names, page counts, and total chunks indexed in the FAISS database.

4. **Ask Questions**:
   Enter questions in the chat box. The assistant will search the local index for the top 4 most relevant chunks, feed them to Groq, and display the answer along with the exact source documents and page numbers.

5. **Clear Index**:
   Use the "🧹 Clear All Documents" button in the sidebar to reset the index and start fresh.

---

## File Structure

```
RAGSystem/
├── app.py                  # Main Streamlit web application
├── requirements.txt        # Python package dependencies
├── README.md               # User guide and documentation
└── src/
    ├── __init__.py
    ├── pdf_processor.py    # PDF text extraction and chunking
    ├── vector_store.py     # Local FAISS index & embedding manager
    └── llm_client.py       # Groq API client interface
```

