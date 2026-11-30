import streamlit as st


def show_trace(trace, *, show_timings=True, show_scores=True):
    if show_timings and trace.get("steps"):
        st.table([
            {"Step": step["name"], "Milliseconds": round(step["duration_ms"], 1)}
            for step in trace["steps"]
        ])
    if show_scores and trace.get("chunks"):
        st.table([
            {"Chunk": chunk["idx"], "FAISS score": round(chunk["faiss_score"], 4)}
            for chunk in trace["chunks"]
        ])
