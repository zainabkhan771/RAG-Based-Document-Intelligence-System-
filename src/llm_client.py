import os
from typing import List, Dict, Any, Tuple
from groq import Groq

class GroqRAGClient:
    """
    Client for interacting with Groq API for RAG answer generation.
    Uses 'llama3-8b-8192' to generate strict, context-grounded answers.
    """
    def __init__(self, api_key: str = None):
        # Allow key from parameter or environment
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Groq API Key is missing. Please provide it in the UI sidebar or set the GROQ_API_KEY environment variable.")
        self.client = Groq(api_key=self.api_key)
        self.model = "llama-3.1-8b-instant"

    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generates a grounded answer based on the provided context chunks.
        Returns a dictionary containing the answer and contributing citations.
        """
        if not context_chunks:
            return {
                "answer": "I don't know. (No relevant document context was found to answer this question.)",
                "citations": []
            }

        # Format context for the LLM
        formatted_contexts = []
        citations = []
        for idx, chunk in enumerate(context_chunks):
            meta = chunk["metadata"]
            source = meta["source"]
            page = meta["page"]
            content = chunk["content"]
            
            formatted_contexts.append(
                f"--- Context Block {idx+1} [Source: {source}, Page: {page}] ---\n{content}"
            )
            citations.append((source, page))

        context_text = "\n\n".join(formatted_contexts)

        # Strictly enforce RAG constraints
        system_prompt = (
            "You are a strict Retrieval-Augmented Generation (RAG) assistant. "
            "Your task is to answer the user's question using ONLY the provided Context Blocks. "
            "Do not assume, extrapolate, or use any external knowledge. "
            "Your answer must be factual, direct, and concise. "
            "If the answer cannot be found in the provided Context Blocks, respond with exactly: \"I don't know.\""
        )

        user_content = (
            f"Context Blocks:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        try:
            response = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                model=self.model,
                temperature=0.0,  # Strict, deterministic generation
                max_tokens=800,
            )
            
            answer = response.choices[0].message.content.strip()
            
            # If the model says "I don't know" or similar, clear citations to prevent false attribution
            is_unk = "i don't know" in answer.lower() or "i do not know" in answer.lower()
            
            # Deduplicate citations while preserving order
            unique_citations = []
            if not is_unk:
                seen = set()
                for source, page in citations:
                    cit_key = (source, page)
                    if cit_key not in seen:
                        seen.add(cit_key)
                        unique_citations.append({"source": source, "page": page})
            
            return {
                "answer": answer,
                "citations": unique_citations
            }

        except Exception as e:
            raise RuntimeError(f"Groq API Error: {str(e)}")
