from collections import deque
from datetime import datetime

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx


class StreamlitLogHandler:
    @staticmethod
    def add_log(level, message):
        # Skip when called outside a Streamlit session (e.g. from scripts).
        if get_script_run_ctx(suppress_warning=True) is None:
            return
        buffer = st.session_state.setdefault("log_buffer", deque(maxlen=100))
        buffer.append(f"{datetime.now():%H:%M:%S} {level} {message}")


def show_logs():
    buffer = st.session_state.setdefault("log_buffer", deque(maxlen=100))
    if st.button("Clear logs"):
        buffer.clear()
    if buffer:
        st.text("\n".join(reversed(buffer)))
    else:
        st.info("No log entries.")
