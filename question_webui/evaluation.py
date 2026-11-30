import streamlit as st

from webui.config import DATA_SOURCE_OPTIONS, OLLAMA_OPTIONS, RETRIEVER_OPTIONS
from webui.utils import get_evaluator


def show_evaluation_interface():
    """Sidebar form that runs a generated question through the RAG pipeline."""
    questions = st.session_state.generated_questions
    history = st.session_state.setdefault("eval_results", [])
    with st.sidebar:
        st.divider()
        st.subheader("Evaluate a question")
        if not questions:
            st.caption("Generate questions to start an evaluation.")
            return

        question_index = st.selectbox(
            "Question",
            range(len(questions)),
            format_func=lambda index: f"{index + 1}. {questions[index]['question'][:55]}",
        )
        question = questions[question_index]
        model_label = st.selectbox("Answer model", list(OLLAMA_OPTIONS))
        retriever_label = st.selectbox(
            "Retriever", list(RETRIEVER_OPTIONS), index=list(RETRIEVER_OPTIONS.values()).index("mmr05")
        )
        dataset_label = st.selectbox("Chunk set", list(DATA_SOURCE_OPTIONS))
        with st.expander("Retrieval settings"):
            topk = st.slider("Top K", 1, 10, 5)
            faiss_topn = st.slider("FAISS candidates", 10, 50, 20)
            alpha = st.slider("VRSD alpha", 0.0, 1.0, 0.2, 0.1)

        source = question.get("relevant_chunk") or ""
        if not source:
            st.caption("This question has no reference passage.")

        if st.button("Run evaluation"):
            try:
                with st.spinner("Evaluating"):
                    evaluator = get_evaluator(
                        DATA_SOURCE_OPTIONS[dataset_label], OLLAMA_OPTIONS[model_label], topk, faiss_topn, alpha
                    )
                    result = evaluator.evaluate_single_retriever(
                        question["question"], question["answer"], source, RETRIEVER_OPTIONS[retriever_label]
                    )
                if not result["success"]:
                    st.error(result["error"])
                else:
                    history.append({
                        "question": question["question"],
                        "gt_answer": question["answer"],
                        "generated_answer": result["answer"],
                        "chunks": result["chunks"],
                        "faiss_scores": result["faiss_scores"],
                        "metrics": result["metrics"],
                        "config": {
                            "llm": model_label,
                            "retriever": retriever_label,
                            "data_source": DATA_SOURCE_OPTIONS[dataset_label],
                            "topk": topk,
                            "faiss_topn": faiss_topn,
                            "vrsd_alpha": alpha,
                        },
                    })
                    st.session_state.show_eval_report = True
            except Exception as error:
                st.error(f"Evaluation failed: {error}")

        if history and st.button(f"View evaluation report ({len(history)})"):
            st.session_state.show_eval_report = True
