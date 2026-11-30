import pandas as pd
import streamlit as st

from evaluation.metrics import METRIC_LABELS


def show_evaluation_report():
    results = st.session_state.get("eval_results", [])
    if not results:
        st.info("Run an evaluation to see the report.")
        return

    st.header("Evaluation report")
    rows = [
        {
            "question": row["question"],
            "ground_truth_answer": row["gt_answer"],
            "generated_answer": row["generated_answer"],
            **row["config"],
            **row["metrics"],
        }
        for row in results
    ]
    frame = pd.DataFrame(rows)
    summary = frame[["question", "llm", "retriever", "data_source", *METRIC_LABELS.values()]]
    metric_columns = {
        metric: st.column_config.NumberColumn(label, format="percent")
        for label, metric in METRIC_LABELS.items()
    }
    st.dataframe(summary, column_config=metric_columns, hide_index=True)
    averages = frame[list(METRIC_LABELS.values())].mean().to_frame().T
    st.caption("Mean scores")
    st.dataframe(averages, column_config=metric_columns, hide_index=True)

    for index, result in enumerate(results, start=1):
        with st.expander(f"{index}. {result['question']}"):
            st.markdown("**Reference answer**")
            st.write(result["gt_answer"])
            st.markdown("**Generated answer**")
            st.write(result["generated_answer"])
            st.json(result["config"], expanded=False)
            scores = result.get("faiss_scores", [])
            for chunk_index, chunk in enumerate(result["chunks"]):
                if chunk_index < len(scores):
                    st.caption(f"FAISS score {scores[chunk_index]:.3f}")
                st.text(chunk)

    st.download_button(
        "Download CSV",
        frame.to_csv(index=False),
        file_name="evaluation_results.csv",
        mime="text/csv",
    )
    if st.button("Clear evaluation history"):
        st.session_state.eval_results = []
        st.rerun()
