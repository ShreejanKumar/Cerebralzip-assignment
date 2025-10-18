import streamlit as st
import os
import tempfile
import numpy as np
import time
from main import *

# ------------------------------------------------------------
# Streamlit App Setup
# ------------------------------------------------------------
st.set_page_config(page_title="Multilingual PDF RAG (Streamlit)", layout="wide")
st.title("🌍 Multilingual PDF RAG")

# --- Load Secrets ---
llamaparse_api_key = st.secrets["LLAMAPARSE_API_KEY"]
QDRANT_URL = st.secrets["QDRANT_URL"]
QDRANT_API_KEY = st.secrets["QDRANT_API_KEY"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
QDRANT_COLLECTION = "cerebralzip"

# ------------------------------------------------------------
# Language selection
# ------------------------------------------------------------
lang_map = {
    "English": "en",
    "Hindi": "hi",
    "Bengali": "bn",
    "Chinese": "ch_tra",
    "Urdu": "ur"
}
lang = st.selectbox("Choose document language", options=list(lang_map.keys()))
lang_short = lang_map[lang]

st.markdown("**Upload a PDF**")

# ------------------------------------------------------------
# File Upload
# ------------------------------------------------------------
uploaded = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded:
    # Save temp file
    with st.spinner("Saving uploaded file..."):
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tfile.write(uploaded.read())
        tfile.flush()
        file_path = tfile.name

    # ------------------------------------------------------------
    # Parse PDF via LlamaParse
    # ------------------------------------------------------------
    if "parsed_text" not in st.session_state:
        with st.spinner("Parsing PDF via LlamaParse..."):
            st.session_state["parsed_text"] = extract_text_using_llamaparse(
                file_path=file_path,
                api_key=llamaparse_api_key,
                language=lang_short,
                result_type="text"
            )

    text = st.session_state["parsed_text"]

    # ------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------
    if "chunks" not in st.session_state:
        with st.spinner("Splitting text into optimized chunks..."):
            st.session_state["chunks"] = chunk_text(text, max_chars=1000, overlap=100)

    # ------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------
    if "embeddings" not in st.session_state:
        with st.spinner("🧠 Generating multilingual embeddings (LaBSE)..."):
            st.session_state["embeddings"] = embed_chunks_labse(st.session_state["chunks"])

    chunks = st.session_state["chunks"]
    embeddings = st.session_state["embeddings"]

    # ------------------------------------------------------------
    # Keyword Index for Hybrid Search
    # ------------------------------------------------------------
    if "tfidf" not in st.session_state:
        with st.spinner("Building keyword (TF-IDF) index..."):
            vectorizer, tfidf_matrix = build_tfidf_index(chunks)
            st.session_state["tfidf"] = (vectorizer, tfidf_matrix)

    # ------------------------------------------------------------
    # Initialize Qdrant
    # ------------------------------------------------------------
    with st.spinner("📦 Connecting to Qdrant..."):
        qdrant = init_qdrant(QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION)
        upsert_to_qdrant(qdrant, chunks, embeddings, lang_short, QDRANT_COLLECTION)
        init_memory_collection(qdrant, "memories")

    st.success("✅ Document indexed successfully!")

    # ------------------------------------------------------------
    # Chat Section
    # ------------------------------------------------------------
    st.markdown("---")
    st.header("💬 Chat with your document")

    # Metadata filters (no doc_id)
    with st.expander("🔍 Advanced filters (optional)"):
        sel_lang = st.selectbox("Filter by language", options=["All", "en", "hi", "bn", "ch_tra", "ur"], index=0)
        page_from = st.number_input("Page from (optional)", min_value=0, value=0)
        page_to = st.number_input("Page to (optional)", min_value=0, value=0)

    q_filter = None
    if sel_lang != "All" or (page_from and page_to and page_to >= page_from):
        page_range = None
        if page_from and page_to and page_to >= page_from:
            page_range = (page_from, page_to)
        q_filter = make_qdrant_filter(
            language=(None if sel_lang == "All" else sel_lang),
            page_range=page_range
        )

    # Two-column layout for input and send button
    col1, col2 = st.columns([8, 1])
    with col1:
        query = st.text_input(
            "Ask a question:",
            placeholder="Type your question in any language...",
            label_visibility="collapsed"
        )
    with col2:
        send = st.button("➡️", help="Send query")

    # ------------------------------------------------------------
    # Handle Chat
    # ------------------------------------------------------------
    if send and query.strip():
        embed_model = load_labse_model()

        # Decompose query if long
        if len(query.split()) > 20:
            st.info("🧩 Decomposing complex query...")
            subqueries = decompose_query_gemini(query, GEMINI_API_KEY, max_sub=4)
        else:
            subqueries = [query]

        # Collect contexts
        candidate_contexts = []
        tfidf_idx = st.session_state.get("tfidf", None)

        with st.spinner("🔍 Performing hybrid search..."):
            for sq in subqueries:
                candidates = hybrid_search(
                    qdrant, sq, embed_model,
                    vector_top_k=10,
                    vector_collection=QDRANT_COLLECTION,
                    vector_weight=0.75,
                    vector_only=False,
                    vector_only_topk=10,
                    tfidf_index=tfidf_idx,
                    chunks=chunks
                )
                for c in candidates[:6]:
                    candidate_contexts.append((c["combined_score"], c["payload"]["text"]))

        # Deduplicate and select top
        seen = set()
        candidate_contexts_sorted = sorted(candidate_contexts, key=lambda x: x[0], reverse=True)
        final_contexts = []
        for score, text in candidate_contexts_sorted:
            h = text[:150]
            if h not in seen:
                seen.add(h)
                final_contexts.append((score, text))
            if len(final_contexts) >= 6:
                break

        # Retrieve relevant memories
        memories = get_relevant_memories(qdrant, query, embed_model, top_k=3, collection_name="memories")
        mem_texts = [m.payload["text"] for m in memories] if memories else []

        # Combine contexts + memory
        context_text = "\n\n".join(mem_texts + [txt for _, txt in final_contexts])

        # Rerank final contexts
        with st.spinner("⚖️ Reranking top results..."):
            reranker = load_reranker()
            pairs = [(query, txt) for _, txt in final_contexts]
            if pairs:
                scores = reranker.predict(pairs)
                ordered = sorted(
                    [(txt, s) for (s, (score, txt)) in zip(scores, final_contexts)],
                    key=lambda x: x[1],
                    reverse=True
                )
            else:
                ordered = [(txt, 0.0) for _, txt in final_contexts]

        context_text = "\n\n".join(mem_texts + [txt for txt, _ in ordered[:5]])

        # Generate answer
        with st.spinner("🧠 Generating multilingual answer with Gemini..."):
            final_answer = generate_answer_with_gemini(context_text, query, lang, GEMINI_API_KEY)

        st.success("✅ Answer generated successfully!")
        st.markdown("### 🗣️ Answer")
        st.markdown(final_answer)

        # Save memory
        try:
            add_memory(qdrant, f"Q: {query}", embed_model, user_id="user", metadata={"lang": lang}, collection_name="memories")
            add_memory(qdrant, f"A: {final_answer}", embed_model, user_id="assistant", metadata={"lang": lang}, collection_name="memories")
        except Exception as e:
            st.warning(f"Memory save failed: {e}")

        # Display retrieved context with scores
        with st.expander("📄 View retrieved context"):
            for i, (ctx, score) in enumerate(ordered[:5], start=1):
                st.markdown(f"**Chunk {i}** — 🔢 *Rerank Score:* `{score:.3f}`")
                st.write(ctx)
                st.markdown("---")
