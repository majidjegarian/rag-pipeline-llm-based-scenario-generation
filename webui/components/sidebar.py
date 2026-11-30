import streamlit as st

from webui.config import (
    DATA_SOURCE_DESCRIPTIONS,
    DATA_SOURCE_OPTIONS,
    DEFAULT_FAISS_TOPN,
    DEFAULT_TOPK,
    DEFAULT_VRSD_ALPHA,
    LLM_OPTIONS,
    RETRIEVER_DESCRIPTIONS,
    RETRIEVER_OPTIONS,
)
from webui.utils import clear_rag_cache


def sidebar_options():
    with st.sidebar:
        st.header("Configuration")
        llm = LLM_OPTIONS[st.selectbox("Language model", list(LLM_OPTIONS))]
        data_source = DATA_SOURCE_OPTIONS[st.selectbox("Chunk set", list(DATA_SOURCE_OPTIONS))]
        st.caption(DATA_SOURCE_DESCRIPTIONS[data_source])
        retriever = RETRIEVER_OPTIONS[
            st.selectbox("Retrieval strategy", list(RETRIEVER_OPTIONS), index=2)
        ]
        st.caption(RETRIEVER_DESCRIPTIONS[retriever])

        topk = st.slider("Context chunks (top-k)", 1, 20, DEFAULT_TOPK)
        candidates = st.slider("FAISS candidates (top-N)", 1, 200, DEFAULT_FAISS_TOPN)
        candidates = max(candidates, topk)
        alpha = DEFAULT_VRSD_ALPHA
        if retriever == "vrsd" or llm == "compare_retrievers":
            alpha = st.slider("VRSD alpha", 0.0, 1.0, alpha, step=0.05)

        with st.expander("Advanced options"):
            trace = st.checkbox("Show execution timings", value=True)
            scores = st.checkbox("Show FAISS scores")
            if st.button("Clear model cache"):
                clear_rag_cache()
                st.success("Model cache cleared.")

    return llm, retriever, data_source, topk, candidates, trace, alpha, scores
