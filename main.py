from llama_parse import LlamaParse
import streamlit as st
import re
from typing import List
from sentence_transformers import SentenceTransformer
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
import time
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Optional, Tuple, List, Dict
import uuid


def extract_text_using_llamaparse(file_path: str, api_key: str = None, language: str = None, result_type: str = "text"):
    parser = LlamaParse(
        api_key=api_key,          
        language=language,
        result_type=result_type,
        verbose=False
    )

    # Read file
    with open(file_path, "rb") as f:
        # LlamaParse requires extra_info with file_name
        extra_info = {"file_name": file_path}
        docs = parser.load_data(f, extra_info=extra_info)

    # Combine pages
    combined = ""
    for doc in docs:
        combined += doc.text + "\n"

    return combined


def chunk_text(text: str, max_chars: int = 3000, overlap: int = 300) -> List[str]:
    """
    Sentence-aware, language-agnostic chunking.
    Works for English, Hindi, Bengali, Urdu, and Chinese texts.
    """
    # Split by punctuation common across languages
    sentences = re.split(r'(?<=[।.!?。])\s*', text.strip())  
    chunks = []
    current_chunk = ""

    for sent in sentences:
        # Skip empty sentences
        if not sent.strip():
            continue

        # If adding this sentence exceeds max_chars, push current chunk
        if len(current_chunk) + len(sent) + 1 > max_chars:
            chunks.append(current_chunk.strip())
            # Keep overlap for context continuity
            current_chunk = current_chunk[-overlap:] + " " + sent
        else:
            current_chunk += " " + sent

    # Add the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


_labse_model = None
def load_labse_model():
    global _labse_model
    if _labse_model is None:
        from sentence_transformers import SentenceTransformer
        _labse_model = SentenceTransformer("sentence-transformers/LaBSE")
    return _labse_model


def embed_chunks_labse(chunks: List[str]) -> np.ndarray:
    model = load_labse_model()
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    return embeddings


# -------------------------------------------------------------
# 5️⃣ Qdrant setup & upsert
# -------------------------------------------------------------

def init_qdrant(url: str, api_key: str, collection_name: str) -> QdrantClient:
    client = QdrantClient(url=url, api_key=api_key)
    try:
        client.get_collection(collection_name)
    except:
        client.recreate_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE)
        )
    return client

def upsert_to_qdrant(client: QdrantClient, chunks: List[str], embeddings: np.ndarray, language: str, collection_name: str, doc_id: Optional[str] = None):
    points = []
    if doc_id is None:
        doc_id = str(int(time.time()))
    timestamp = int(time.time())
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        chunk_id = f"{doc_id}_{i}"
        payload = {
            "text": chunk,
            "language": language,
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "length": len(chunk)
        }
        points.append(qmodels.PointStruct(
            id=timestamp + i,
            vector=emb.tolist(),
            payload=payload
        ))
    client.upsert(collection_name=collection_name, points=points)
    return doc_id


# -------------------------------------------------------------
# 6️⃣ Search in Qdrant
# -------------------------------------------------------------
def search_qdrant(client, query: str, language: str, embed_model, collection_name: str, top_k: int = 10):
    """
    Embeds query with LaBSE and retrieves top_k similar chunks from Qdrant.
    """
    query_emb = embed_model.encode([query], convert_to_numpy=True)[0]
    hits = client.search(
        collection_name=collection_name,
        query_vector=query_emb.tolist(),
        limit=top_k,
        with_payload=True
    )
    return hits

# -------------------------------------------------------------
# 7️⃣ Reranker setup (cached)
# -------------------------------------------------------------
_reranker = None
def load_reranker():
    """
    Load a lightweight multilingual reranker model.
    """
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

# -------------------------------------------------------------
# 8️⃣ Rerank retrieved results
# -------------------------------------------------------------
def rerank_results(query: str, hits):
    reranker = load_reranker()
    pairs = [(query, hit.payload["text"]) for hit in hits]
    scores = reranker.predict(pairs)
    # Attach scores to hits and sort
    for hit, score in zip(hits, scores):
        hit.payload["rerank_score"] = float(score)
    hits_sorted = sorted(hits, key=lambda x: x.payload["rerank_score"], reverse=True)
    return hits_sorted


# Build TF-IDF index for chunks (store in memory; used for hybrid)
def build_tfidf_index(chunks: List[str]) -> Tuple[TfidfVectorizer, np.ndarray]:
    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=32768)
    X = vectorizer.fit_transform(chunks)
    return vectorizer, X

# keyword search returns top_k indices and scores
def keyword_search(vectorizer: TfidfVectorizer, tfidf_matrix: np.ndarray, query: str, chunks: List[str], top_k: int = 10):
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, tfidf_matrix).ravel()
    top_idx = sims.argsort()[::-1][:top_k]
    return [(int(i), float(sims[i])) for i in top_idx]



def hybrid_search(
    client: QdrantClient,
    query: str,
    embed_model,
    vector_top_k: int,
    vector_collection: str,
    vector_weight: float = 0.7,
    vector_only_topk: int = 10,
    vector_only: bool = False,
    vector_search_k: int = 10,
    tfidf_index: Optional[Tuple] = None,
    chunks: Optional[List[str]] = None
) -> List:
    
    """
    Returns candidate hits (unsorted) from hybrid search.
    vector_weight is how much to weigh vector score vs keyword score (0..1)
    tfidf_index is (vectorizer, tfidf_matrix) if available.
    """
    # 1. Vector search (Qdrant)
    q_emb = embed_model.encode([query], convert_to_numpy=True)[0]
    vector_hits = client.search(collection_name=vector_collection, query_vector=q_emb.tolist(), limit=vector_search_k, with_payload=True)
    # vector_hits: objects with .score and .payload

    # 2. Keyword search
    keyword_hits = []
    if tfidf_index and chunks is not None:
        vectorizer, tfidf_matrix = tfidf_index
        k_hits = keyword_search(vectorizer, tfidf_matrix, query, chunks, top_k=vector_search_k)
        # k_hits: list of (idx, score)
        # convert to a uniform structure
        for idx, score in k_hits:
            payload = {"text": chunks[idx], "chunk_index": idx}
            # create a pseudo-hit with score and payload for merging
            keyword_hits.append({"score": score, "payload": payload, "from_keyword": True})

    # 3. Merge: create candidate dict keyed by chunk text or chunk_id
    candidates: Dict[str, Dict] = {}
    # add vector hits
    for hit in vector_hits:
        key = hit.payload.get("chunk_id", hit.payload.get("text")[:64])
        candidates.setdefault(key, {"vector_score": hit.score, "keyword_score": 0.0, "payload": hit.payload})
    # add keyword hits
    for k in keyword_hits:
        key = k["payload"].get("chunk_index")
        # if matching by chunk_index, find the corresponding vector hit payload (if we have chunk_id mapping)
        # fallback: create new candidate
        ckey = f"kw_{key}"
        if ckey in candidates:
            candidates[ckey]["keyword_score"] = k["score"]
        else:
            candidates.setdefault(ckey, {"vector_score": 0.0, "keyword_score": k["score"], "payload": k["payload"]})

    # 4. Score combination and produce candidate list
    combined = []
    for key, values in candidates.items():
        v = values.get("vector_score", 0.0) or 0.0
        k = values.get("keyword_score", 0.0) or 0.0
        # Normalization step might be needed; for simplicity assume both are in [0,1]
        combined_score = vector_weight * v + (1 - vector_weight) * k
        values["combined_score"] = combined_score
        combined.append(values)

    # 5. Return sorted candidates by combined_score desc
    combined_sorted = sorted(combined, key=lambda x: x["combined_score"], reverse=True)
    return combined_sorted



def decompose_query_gemini(question: str, api_key: str, max_sub: int = 5) -> List[str]:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = f"""Decompose the following user question into up to {max_sub} concise sub-questions that help retrieve focused answers from a document. 
Return only a JSON array of short sub-questions.

User question:
{question}
"""
    resp = model.generate_content(prompt)
    text = resp.text.strip()
    # try parse JSON; fallback to newline split
    try:
        import json
        subs = json.loads(text)
        if isinstance(subs, list):
            return subs
    except Exception:
        # fallback: split by lines or numbered bullets
        parts = [line.strip("-• \t") for line in text.splitlines() if line.strip()]
        return parts[:max_sub]
    return []



def generate_answer_with_gemini(context: str, query: str, language: str, api_key: str) -> str:
    """
    Generates a multilingual answer using Gemini (Google Generative AI).
    """
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")

    prompt = f"""
You are a helpful multilingual assistant.
You must answer the question below in {language}.
Use the provided context to give a concise, accurate, and factual response.

Context:
{context}

Question:
{query}

Answer:
"""

    try:
        response = model.generate_content(prompt)
        return response.text.strip() if response and response.text else "No response generated."
    except Exception as e:
        return f"⚠️ Gemini error: {str(e)}"


def init_memory_collection(client: QdrantClient, collection_name: str = "memories", vector_size: int = 768):
    try:
        client.get_collection(collection_name)
    except:
        client.recreate_collection(collection_name=collection_name,
                                   vectors_config=qmodels.VectorParams(size=vector_size, distance=qmodels.Distance.COSINE))
    return client

def add_memory(client: QdrantClient, text: str, embedding_model, user_id: str = "user", metadata: Optional[dict] = None, collection_name: str = "memories"):
    emb = embedding_model.encode([text], convert_to_numpy=True)[0].tolist()
    mem_id = str(uuid.uuid4())
    payload = {"text": text, "user": user_id}
    if metadata:
        payload.update(metadata)
    client.upsert(collection_name=collection_name, points=[qmodels.PointStruct(id=mem_id, vector=emb, payload=payload)])
    return mem_id

def get_relevant_memories(client: QdrantClient, query: str, embed_model, top_k: int = 5, collection_name: str = "memories"):
    q_emb = embed_model.encode([query], convert_to_numpy=True)[0]
    hits = client.search(collection_name=collection_name, query_vector=q_emb.tolist(), limit=top_k, with_payload=True)
    return hits


def make_qdrant_filter(language: Optional[str]=None, doc_id: Optional[str]=None, page_range: Optional[Tuple[int,int]] = None):
    must = []
    if language:
        must.append(qmodels.FieldCondition(key="language", match=qmodels.MatchValue(value=language)))
    if doc_id:
        must.append(qmodels.FieldCondition(key="doc_id", match=qmodels.MatchValue(value=doc_id)))
    if page_range:
        # assuming "page" payload exists as integer
        from qdrant_client.http.models import Range
        must.append(qmodels.FieldCondition(key="page", range=qmodels.Range(gte=page_range[0], lte=page_range[1])))
    if not must:
        return None
    return qmodels.Filter(must=must)
