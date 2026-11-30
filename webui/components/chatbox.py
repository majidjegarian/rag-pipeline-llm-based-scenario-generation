from datetime import datetime

import streamlit as st

from llm.corpus import get_data_paths, load_metadata
from webui.components.chat_history import save_chat_session, show_chat_history_manager
from webui.components.chunk_viewer import show_chunk_viewer
from webui.components.trace_viewer import show_trace
from webui.logger import logger
from webui.utils import get_rag_engine


def render_message(role, text, config=None):
    with st.chat_message(role):
        st.markdown(text)
        if config:
            st.caption(config)


def render_chat_turn(turn_index, role, text, chunks_data=None, trace_data=None,
                     metadata=None, config=None, show_timings=True, show_scores=True):
    with st.chat_message(role):
        st.markdown(text)
        if config:
            st.caption(config)
        if role == "assistant" and chunks_data and metadata:
            with st.expander(f"Retrieved chunks ({len(chunks_data)})"):
                show_chunk_viewer(metadata, chunks_data)
        if trace_data and (show_timings or show_scores):
            with st.expander(f"Execution details · turn {turn_index}"):
                show_trace(trace_data, show_timings=show_timings, show_scores=show_scores)


def run_chat(llm_spec, retriever, data_source, topk, faiss_topn, trace_enabled,
             vrsd_alpha=0.2, show_chunk_scores=False):
    st.subheader("Chat")
    st.session_state.setdefault("chat_turns", [])
    st.session_state.current_llm = llm_spec
    st.session_state.current_retriever = retriever
    st.session_state.current_data_source = data_source
    st.session_state.current_topk = topk

    actions, history = st.columns(2)
    if actions.button("New chat"):
        st.session_state.chat_turns = []
        st.session_state.pop("history_name", None)
        st.rerun()
    if history.checkbox("History"):
        show_chat_history_manager()

    try:
        with st.spinner("Loading retrieval model..."):
            rag = get_rag_engine(llm_spec, retriever, data_source, topk, faiss_topn, vrsd_alpha)
    except Exception as error:
        st.error(f"Could not load the retrieval model: {error}")
        logger.error(f"RAG initialization failed: {error}")
        return

    metadata_by_source = {data_source: rag.metadata}
    for index, turn in enumerate(st.session_state.chat_turns, 1):
        source = turn.get("data_source")
        if turn.get("chunks") and source and source not in metadata_by_source:
            try:
                metadata_by_source[source] = load_metadata(get_data_paths(source)["metadata"])
            except (OSError, ValueError):
                metadata_by_source[source] = []
        render_chat_turn(
            turn_index=index,
            role=turn["role"],
            text=turn["text"],
            chunks_data=turn.get("chunks"),
            trace_data=turn.get("trace"),
            metadata=metadata_by_source.get(source),
            config=turn.get("config"),
            show_timings=trace_enabled,
            show_scores=show_chunk_scores,
        )

    question = st.chat_input("Ask about ASAM OpenSCENARIO")
    if not question or not question.strip():
        return
    question = question.strip()
    label = llm_spec.split(":", 1)[-1].upper()
    config = f"{label} · {retriever.upper()} · {data_source.capitalize()}"
    st.session_state.chat_turns.append({"role": "user", "text": question, "config": config})
    render_message("user", question, config)

    trace = None
    try:
        with st.spinner("Retrieving context and generating an answer..."):
            if trace_enabled or show_chunk_scores:
                answer, indices, trace = rag.query_with_trace(question)
            else:
                answer, indices = rag.query(question)
    except Exception as error:
        logger.error(f"Query failed: {error}")
        answer, indices = f"Could not generate an answer: {error}", []

    st.session_state.chat_turns.append({
        "role": "assistant",
        "text": answer,
        "chunks": indices,
        "trace": trace,
        "data_source": data_source,
    })
    if "history_name" not in st.session_state:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        st.session_state.history_name = f"{label}_{retriever}_{timestamp}"
    try:
        save_chat_session(st.session_state.history_name)
    except OSError as error:
        logger.warning(f"Could not save chat history: {error}")

    st.rerun()
