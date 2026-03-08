import os
import json
import numpy as np
import google.generativeai as genai
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

# Configure Gemini
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("WARNING: GEMINI_API_KEY environment variable not set. RAG will fail.")
else:
    genai.configure(api_key=api_key)

EMBEDDING_MODEL = 'models/gemini-embedding-001'

class VectorStore:
    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray = np.array([])
        
    def add_chunk(self, chunk: Dict[str, Any], embedding: List[float]):
        self.chunks.append(chunk)
        
        # Append to embeddings array
        if self.embeddings.size == 0:
            self.embeddings = np.array([embedding])
        else:
            self.embeddings = np.vstack([self.embeddings, embedding])
            
    def search(self, query_embedding: List[float], top_k: int = 3, threshold: float = 0.5) -> List[Dict]:
        """Peform Cosine Similarity search"""
        if self.embeddings.size == 0:
            return []
            
        # Cosine similarity: (A . B) / (||A|| * ||B||)
        query_vec = np.array(query_embedding)
        
        # Calculate dot product
        dot_products = np.dot(self.embeddings, query_vec)
        
        # Calculate norms
        norms_db = np.linalg.norm(self.embeddings, axis=1)
        norm_q = np.linalg.norm(query_vec)
        
        # Handle division by zero
        similarities = dot_products / (norms_db * norm_q + 1e-10)
        
        # Get top k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            sim_score = similarities[idx]
            if sim_score >= threshold:
                res = self.chunks[idx].copy()
                res["similarity"] = float(sim_score)
                results.append(res)
                
        return results

# Global vector store
vstore = VectorStore()

def chunk_text(text: str, max_chars: int = 1200) -> List[str]:
    """
    Simple chunking strategy: split by sentences and group them
    up to a maximum character limit (approx 300 tokens @ ~4 chars/token).
    """
    # Naive sentence split by period. Can be improved.
    sentences = text.replace('!', '.').replace('?', '.').split('.')
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        sentence += "."
        if len(current_chunk) + len(sentence) <= max_chars:
            current_chunk += " " + sentence
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence
            
    if current_chunk:
        chunks.append(current_chunk.strip())
        
    # Fallback if a single sentence is incredibly long
    final_chunks = []
    for c in chunks:
        if len(c) > max_chars:
            # Hard split
            for i in range(0, len(c), max_chars):
                final_chunks.append(c[i:i+max_chars])
        else:
            final_chunks.append(c)
            
    return final_chunks

def load_and_embed_documents(filepath: str = "docs.json"):
    """Loads documents, chunks them, gets embeddings, and stores them in vstore."""
    global vstore
    vstore = VectorStore() # Reset vector store
    
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        return
        
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            docs = json.load(f)
            
        print(f"Loaded {len(docs)} documents. Starting chunking and embedding...")
        
        for doc in docs:
            title = doc.get("title", "Untitled")
            content = doc.get("content", "")
            
            # Create chunks
            chunks = chunk_text(content)
            
            for i, chunk_text_data in enumerate(chunks):
                # Prepare text for embedding: "Title: Content"
                text_to_embed = f"Title: {title}\nContent: {chunk_text_data}"
                
                try:
                    # Call Gemini Embeddings API
                    result = genai.embed_content(
                        model=EMBEDDING_MODEL,
                        content=text_to_embed,
                        task_type="retrieval_document",
                        title=title 
                    )
                    
                    embedding = result['embedding']
                    
                    # Store
                    chunk_meta = {
                        "doc_title": title,
                        "chunk_index": i,
                        "text": chunk_text_data
                    }
                    vstore.add_chunk(chunk_meta, embedding)
                    
                except Exception as e:
                    print(f"Error embedding chunk for '{title}': {e}")
                    
        print(f"Successfully processed and embedded {len(vstore.chunks)} chunks.")
        
    except Exception as e:
        print(f"Failed to load documents: {e}")

def get_query_embedding(query: str) -> List[float]:
    """Generates an embedding for a user query."""
    try:
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=query,
            task_type="retrieval_query",
        )
        return result['embedding']
    except Exception as e:
        print(f"Error generating query embedding: {e}")
        return []

def retrieve(query: str, top_k: int = 3, threshold: float = 0.5) -> List[Dict]:
    """Main retrieval function."""
    query_emb = get_query_embedding(query)
    if not query_emb:
        return []
        
    results = vstore.search(query_emb, top_k=top_k, threshold=threshold)
    return results

# Initialize embeddings on module load if docs exist
if os.environ.get("GEMINI_API_KEY"):
    load_and_embed_documents()
