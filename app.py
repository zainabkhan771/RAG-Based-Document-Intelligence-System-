import streamlit as st
import os
import sys
from typing import Set

# Ensure src is in the system path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.pdf_processor import extract_pages_from_pdf, chunk_pages
from src.vector_store import VectorStoreManager
from src.llm_client import GroqRAGClient

# ---------------------------------------------------------
# Page Configurations & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="RAG Document Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling using CSS
st.markdown("""
<style>
/* Font overrides and general theme styling */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
}

/* Custom premium title */
.app-header {
    background: linear-gradient(135deg, #FF4B4B 0%, #7928CA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
    letter-spacing: -0.03em;
}

.app-subtitle {
    color: #8A92A6;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

/* Sidebar document cards styling */
.doc-card {
    background-color: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.doc-name {
    font-weight: 600;
    font-size: 0.85rem;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 180px;
}

.doc-meta {
    font-size: 0.75rem;
    color: #8A92A6;
}

/* Citation design */
.citation-container {
    background-color: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 8px;
    padding: 10px 15px;
    margin-top: 10px;
}

.citation-title {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #FF4B4B;
    font-weight: 700;
    margin-bottom: 6px;
}

.citation-item {
    font-size: 0.8rem;
    color: #A0AEC0;
    display: inline-flex;
    align-items: center;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    padding: 3px 8px;
    border-radius: 6px;
    margin-right: 6px;
    margin-bottom: 6px;
}

/* Info pill badges */
.pill-badge {
    background: rgba(121, 40, 202, 0.1);
    border: 1px solid rgba(121, 40, 202, 0.2);
    color: #BE9DF7;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 30px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# State Initialization
# ---------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStoreManager()
    # Try to load existing FAISS index from disk
    st.session_state.vector_store.load()

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()
    st.session_state.total_pages = 0
    
    # Reconstruct processing stats from loaded metadata
    if len(st.session_state.vector_store.metadata) > 0:
        processed = set()
        pages_per_source = {}
        for item in st.session_state.vector_store.metadata:
            source = item["source"]
            page = item["page"]
            processed.add(source)
            if source not in pages_per_source:
                pages_per_source[source] = set()
            pages_per_source[source].add(page)
            
        st.session_state.processed_files = processed
        st.session_state.total_pages = sum(len(pages) for pages in pages_per_source.values())

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------------------------------
# Sidebar Layout
# ---------------------------------------------------------
st.sidebar.markdown("### 🛠️ Configuration")

# Groq API Key Input
groq_api_key = st.sidebar.text_input(
    "Groq API Key",
    type="password",
    value=os.environ.get("GROQ_API_KEY", ""),
    help="Get a free API key at console.groq.com"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📥 Document Upload")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF Documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload one or more PDFs to index into the local vector database."
)

# Process any new uploads
if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in st.session_state.processed_files]
    if new_files:
        with st.sidebar:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
        for idx, file in enumerate(new_files):
            try:
                status_text.text(f"Extracting: {file.name}...")
                progress_bar.progress(int((idx / len(new_files)) * 100))
                
                # Extract text
                pages = extract_pages_from_pdf(file)
                
                status_text.text(f"Chunking & embedding: {file.name}...")
                # Chunk documents
                chunks = chunk_pages(pages, filename=file.name)
                
                # Add to local FAISS index
                st.session_state.vector_store.add_documents(chunks)
                st.session_state.vector_store.save()
                
                # Update stats
                st.session_state.processed_files.add(file.name)
                
                # Unique page counting
                pages_per_source = {}
                for item in st.session_state.vector_store.metadata:
                    src = item["source"]
                    pg = item["page"]
                    if src not in pages_per_source:
                        pages_per_source[src] = set()
                    pages_per_source[src].add(pg)
                st.session_state.total_pages = sum(len(p) for p in pages_per_source.values())
                
            except Exception as e:
                st.sidebar.error(f"Error indexing {file.name}: {str(e)}")
        
        status_text.text("Ingestion completed! 🎉")
        progress_bar.progress(100)
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 System Status")

# Vector DB status Indicators
if len(st.session_state.processed_files) > 0:
    st.sidebar.success("Vector index is ACTIVE")
else:
    st.sidebar.warning("Vector index is EMPTY")

st.sidebar.markdown(f"**Files Processed:** {len(st.session_state.processed_files)}")
st.sidebar.markdown(f"**Total Pages Processed:** {st.session_state.total_pages}")
st.sidebar.markdown(f"**Total Chunks Indexed:** {st.session_state.vector_store.total_chunks}")

# Loaded Documents List
if st.session_state.processed_files:
    st.sidebar.markdown("#### Loaded Documents:")
    # Group chunks by document to count chunks per doc
    doc_chunk_counts = {}
    for item in st.session_state.vector_store.metadata:
        doc_chunk_counts[item["source"]] = doc_chunk_counts.get(item["source"], 0) + 1
        
    for doc in sorted(st.session_state.processed_files):
        chunks_count = doc_chunk_counts.get(doc, 0)
        st.sidebar.markdown(
            f"""
            <div class="doc-card">
                <div>📄</div>
                <div>
                    <div class="doc-name" title="{doc}">{doc}</div>
                    <div class="doc-meta">{chunks_count} chunks</div>
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )

# Reset Button
if len(st.session_state.processed_files) > 0:
    if st.sidebar.button("🧹 Clear All Documents", use_container_width=True):
        st.session_state.vector_store.clear()
        st.session_state.processed_files = set()
        st.session_state.total_pages = 0
        st.session_state.chat_history = []
        st.success("Vector store and chat history cleared successfully.")
        st.rerun()

# ---------------------------------------------------------
# Main Area Layout
# ---------------------------------------------------------
st.markdown('<div class="app-header">RAG Document Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Semantic Search and Factual Question Answering for PDFs</div>', unsafe_allow_html=True)

# Display a notice if no documents are uploaded yet
if not st.session_state.processed_files:
    st.info("👋 Welcome! Please upload one or more PDF documents in the sidebar to build your local semantic knowledge base.")
    st.stop()

# Prompt if Groq API key is missing
if not groq_api_key:
    st.warning("⚠️ Groq API key is missing. Please enter your API key in the sidebar configuration to ask questions.")

# Render Chat History
for chat in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(chat["question"])
    with st.chat_message("assistant"):
        st.markdown(chat["answer"])
        if chat["citations"]:
            st.markdown('<div class="citation-container"><div class="citation-title">Sources & Citations</div>', unsafe_allow_html=True)
            citation_elements = ""
            for cit in chat["citations"]:
                citation_elements += f'<span class="citation-item">📄 {cit["source"]} (p. {cit["page"]})</span>'
            st.markdown(f'<div>{citation_elements}</div></div>', unsafe_allow_html=True)

# Chat Input
if query := st.chat_input("Ask a question about your documents...", disabled=not groq_api_key):
    # Render user query immediately
    with st.chat_message("user"):
        st.markdown(query)
        
    # Process RAG
    with st.chat_message("assistant"):
        with st.spinner("Searching document context and generating answer..."):
            try:
                # 1. Similarity Search
                relevant_chunks = st.session_state.vector_store.similarity_search(query, k=4)
                
                # 2. LLM Call
                llm_client = GroqRAGClient(api_key=groq_api_key)
                response = llm_client.generate_answer(query, relevant_chunks)
                
                # Render answer
                st.markdown(response["answer"])
                
                # Render citations
                if response["citations"]:
                    st.markdown('<div class="citation-container"><div class="citation-title">Sources & Citations</div>', unsafe_allow_html=True)
                    citation_elements = ""
                    for cit in response["citations"]:
                        citation_elements += f'<span class="citation-item">📄 {cit["source"]} (p. {cit["page"]})</span>'
                    st.markdown(f'<div>{citation_elements}</div></div>', unsafe_allow_html=True)
                
                # Append to state history
                st.session_state.chat_history.append({
                    "question": query,
                    "answer": response["answer"],
                    "citations": response["citations"]
                })
                
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
