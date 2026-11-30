from time import perf_counter

import streamlit as st

from webui.config import RETRIEVER_OPTIONS
from webui.logger import logger
from webui.utils import get_rag_engine


def run_multi_retriever_comparison(llm_spec, data_source, topk, faiss_topn, vrsd_alpha, question):
    results = []
    rag = get_rag_engine(llm_spec, "mmr05", data_source, topk, faiss_topn, vrsd_alpha)
    for label, retriever in RETRIEVER_OPTIONS.items():
        with st.container(border=True):
            st.subheader(label)
            try:
                start = perf_counter()
                answer, indices = rag.query(question, retriever=retriever)
                elapsed = perf_counter() - start
            except Exception as error:
                logger.error(f"{retriever} failed: {error}")
                st.error(f"Query failed: {error}")
                results.append({"retriever": label, "success": False})
                continue

            st.caption(f"{len(indices)} chunks · {elapsed:.2f}s")
            st.markdown(answer)
            with st.expander("Retrieved chunks"):
                for index in indices:
                    st.caption(rag.metadata[index].get("id", f"Chunk {index}"))
                    st.text(rag.metadata[index]["text"])

            results.append({
                "retriever": label,
                "retriever_key": retriever,
                "answer": answer,
                "chunks": indices,
                "num_chunks": len(indices),
                "time": elapsed,
                "success": True,
            })

    successful = [result for result in results if result["success"]]
    if len(successful) > 1:
        chunk_sets = [set(result["chunks"]) for result in successful]
        with st.expander("Chunk overlap"):
            st.write(f"Shared across all retrievers: {len(set.intersection(*chunk_sets))}")
            for index, result in enumerate(successful):
                other_chunks = set().union(*chunk_sets[:index], *chunk_sets[index + 1:])
                st.write(f"{result['retriever']}: {len(chunk_sets[index] - other_chunks)} unique")

    return results


def show_multi_retriever_ui(llm_spec, data_source, topk, faiss_topn, vrsd_alpha):
    st.subheader("Compare retrieval strategies")
    question = st.text_input("Question", key="multi_retriever_question").strip()
    if not st.button("Compare retrievers", type="primary"):
        return
    if not question:
        st.warning("Enter a question.")
        return

    try:
        with st.spinner("Running comparison..."):
            run_multi_retriever_comparison(llm_spec, data_source, topk, faiss_topn, vrsd_alpha, question)
    except Exception as error:
        logger.error(f"Comparison failed: {error}")
        st.error(f"Comparison failed: {error}")
