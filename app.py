import os

import streamlit as st

from agent import chat, new_conversation
from ingest import ingest_pdf
from retrieve import list_sources

os.makedirs("data", exist_ok=True)

st.set_page_config(page_title="PDF Knowledge Assistant", page_icon="📚")
st.title("📚 PDF Knowledge Assistant")
st.caption("Local Llama 3.2 + ChromaDB. Koi API key nahi chahiye.")

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("PDF upload karo", type="pdf", accept_multiple_files=True)
    if st.button("Index karo") and files:
        for f in files:
            path = os.path.join("data", f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            with st.spinner(f"{f.name} index ho raha hai..."):
                n = ingest_pdf(path)
            if n:
                st.success(f"{f.name}: {n} chunks")
            else:
                st.warning(f"{f.name}: text nahi mila (scanned PDF?)")

    st.markdown("**Indexed documents:**")
    for name in list_sources():
        st.write(f"- {name}")

    if st.button("New chat"):
        st.session_state.messages = new_conversation()
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = new_conversation()

for m in st.session_state.messages:
    if m["role"] in ("user", "assistant") and m.get("content") and not m.get("tool_calls"):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

if prompt := st.chat_input("Apne documents se sawal poocho..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.status("Documents mein dhoondh raha hoon...", expanded=False) as status:
            try:
                reply = chat(st.session_state.messages, prompt, on_step=lambda s: st.write(s))
                status.update(label="Done (tool calls dekhne ke liye kholo)", state="complete")
            except Exception as e:
                reply = f"Error aaya: {e}. Check karo ki Ollama chal raha hai."
                status.update(label="Error", state="error")
        st.markdown(reply)