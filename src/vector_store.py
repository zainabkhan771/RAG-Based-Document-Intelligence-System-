import os
import pickle
import numpy as np
import faiss
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer

class VectorStoreManager:
    """
    Manages local FAISS index and sentence-transformers embeddings for RAG.
    Saves and loads the index and corresponding metadata from a local directory.
    """
    def __init__(self, index_dir: str = "faiss_index"):
        self.index_dir = index_dir
        self.dimension = 384  # Dimension of all-MiniLM-L6-v2 embeddings
        
        # Load the sentence-transformer model locally
        # This will download the model to HF home directory on first run and cache it
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product for Cosine Similarity (vectors must be normalized)
        self.metadata: List[Dict[str, Any]] = []

    def add_documents(self, chunks: List[Dict[str, Any]]):
        """
        Generates embeddings for text chunks and inserts them into the FAISS index.
        Appends metadata elements to keep them synchronized with FAISS vector IDs.
        """
        if not chunks:
            return
        
        texts = [chunk["content"] for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        
        # Convert to float32 (required by FAISS)
        embeddings = embeddings.astype('float32')
        
        # Normalize for cosine similarity / Inner Product search
        faiss.normalize_L2(embeddings)
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store metadata
        for chunk in chunks:
            self.metadata.append({
                "content": chunk["content"],
                "source": chunk["metadata"]["source"],
                "page": chunk["metadata"]["page"],
                "chunk_id": chunk["metadata"]["chunk_id"]
            })

    def similarity_search(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        Performs cosine similarity search using the embedded query.
        Returns top k chunks with their content, scores, and metadata.
        """
        if self.index.ntotal == 0:
            return []
        
        # Embed and normalize query vector
        query_vector = self.model.encode([query], convert_to_numpy=True, show_progress_bar=False)
        query_vector = query_vector.astype('float32')
        faiss.normalize_L2(query_vector)
        
        # Search FAISS index
        scores, indices = self.index.search(query_vector, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            
            item = self.metadata[idx]
            results.append({
                "content": item["content"],
                "score": float(score),
                "metadata": {
                    "source": item["source"],
                    "page": item["page"],
                    "chunk_id": item["chunk_id"]
                }
            })
            
        return results

    def save(self):
        """
        Persists FAISS index and metadata list to index_dir.
        """
        os.makedirs(self.index_dir, exist_ok=True)
        index_path = os.path.join(self.index_dir, "index.faiss")
        metadata_path = os.path.join(self.index_dir, "metadata.pkl")
        
        faiss.write_index(self.index, index_path)
        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self) -> bool:
        """
        Loads FAISS index and metadata list from index_dir.
        Returns True if successful, False otherwise.
        """
        index_path = os.path.join(self.index_dir, "index.faiss")
        metadata_path = os.path.join(self.index_dir, "metadata.pkl")
        
        if os.path.exists(index_path) and os.path.exists(metadata_path):
            try:
                self.index = faiss.read_index(index_path)
                with open(metadata_path, "rb") as f:
                    self.metadata = pickle.load(f)
                return True
            except Exception:
                return False
        return False

    def clear(self):
        """
        Clears the in-memory index and metadata.
        """
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = []
        
        # Clean index files on disk if they exist
        index_path = os.path.join(self.index_dir, "index.faiss")
        metadata_path = os.path.join(self.index_dir, "metadata.pkl")
        if os.path.exists(index_path):
            try:
                os.remove(index_path)
            except Exception:
                pass
        if os.path.exists(metadata_path):
            try:
                os.remove(metadata_path)
            except Exception:
                pass

    @property
    def total_chunks(self) -> int:
        return self.index.ntotal
