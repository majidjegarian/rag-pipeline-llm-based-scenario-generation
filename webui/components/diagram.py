import streamlit as st


def show_retrieval_diagram():
    st.markdown("Question → BGE embedding → FAISS top-N → MMR or VRSD top-k → Ollama answer")
