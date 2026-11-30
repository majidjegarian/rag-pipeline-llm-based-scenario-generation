import json
import re
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st

CHAT_HISTORY_DIR = Path.home() / ".asam_rag" / "chat_history"


def save_chat_session(session_name=None):
    turns = st.session_state.get("chat_turns", [])
    if not turns:
        return None

    name = session_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    path = CHAT_HISTORY_DIR / f"{name}.json"
    data = {
        "timestamp": datetime.now().isoformat(),
        "chat_turns": [{key: value for key, value in turn.items() if key != "trace"} for turn in turns],
        "config": {
            "llm": st.session_state.get("current_llm"),
            "retriever": st.session_state.get("current_retriever"),
            "data_source": st.session_state.get("current_data_source"),
            "topk": st.session_state.get("current_topk"),
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        temporary_path = Path(file.name)
        try:
            json.dump(data, file, indent=2, ensure_ascii=False)
        except Exception:
            file.close()
            temporary_path.unlink(missing_ok=True)
            raise
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return path


def load_chat_session(filepath):
    with Path(filepath).open(encoding="utf-8") as file:
        data = json.load(file)

    turns = data.get("chat_turns", data.get("messages", []))
    source = data.get("config", {}).get("data_source")
    st.session_state.chat_turns = [
        {
            **turn,
            "text": turn.get("text", turn.get("content", "")),
            "data_source": turn.get("data_source", source),
        }
        for turn in turns
        if turn.get("role") in {"assistant", "user"}
    ]
    st.session_state.pop("history_name", None)
    return data


def list_chat_sessions():
    sessions = []
    for path in CHAT_HISTORY_DIR.glob("*.json"):
        try:
            with path.open(encoding="utf-8") as file:
                data = json.load(file)
            turns = data.get("chat_turns", data.get("messages", []))
            sessions.append({
                "name": path.stem,
                "filepath": path,
                "timestamp": data.get("timestamp", ""),
                "message_count": len(turns),
                "config": data.get("config", {}),
            })
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return sorted(sessions, key=lambda session: session["timestamp"], reverse=True)


def show_chat_history_manager():
    with st.expander("Chat history", expanded=True):
        if st.button("Save a copy"):
            try:
                path = save_chat_session()
                if path:
                    st.success(f"Saved {path.name}")
                else:
                    st.info("No messages to save.")
            except OSError as error:
                st.error(f"Could not save chat: {error}")

        sessions = list_chat_sessions()
        if not sessions:
            st.info("No saved chats.")
        for session in sessions[:10]:
            name = session["name"]
            st.caption(f"{name} · {session['message_count']} messages")
            load, delete = st.columns(2)
            try:
                if load.button("Load", key=f"load_{name}"):
                    load_chat_session(session["filepath"])
                    st.rerun()
                if delete.button("Delete", key=f"delete_{name}"):
                    session["filepath"].unlink(missing_ok=True)
                    if st.session_state.get("history_name") == name:
                        st.session_state.pop("history_name")
                    st.rerun()
            except (OSError, ValueError) as error:
                st.error(f"Could not open or delete the saved chat: {error}")
