"""Optional Streamlit UI. Run: streamlit run frontend/streamlit_app.py"""

import os

import requests
import streamlit as st

API = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AI Knowledge Assistant", layout="wide")
st.title("AI Knowledge Assistant")
st.caption("RAG over your private documents")

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "token" not in st.session_state:
    st.session_state.token = ""
if "role" not in st.session_state:
    st.session_state.role = ""

def headers():
    return {"Authorization": f"Bearer {st.session_state.token}"}

with st.sidebar:
    st.header("Sign in")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    if st.button("Sign in") and email and password:
        res = requests.post(f"{API}/auth/login", json={"email": email, "password": password}, timeout=30)
        if res.ok:
            body = res.json()
            st.session_state.token = body["token"]
            st.session_state.role = body["user"]["role"]
        else:
            st.error(res.json().get("detail", "Sign in failed"))
    if not st.session_state.token:
        st.stop()
    if st.session_state.role == "admin":
        st.header("Upload")
        files = st.file_uploader("PDF, DOCX, TXT, MD", accept_multiple_files=True)
        if st.button("Index") and files:
            payload = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in files]
            res = requests.post(f"{API}/upload", files=payload, headers=headers(), timeout=120)
            st.write(res.json())
    docs = requests.get(f"{API}/documents", headers=headers(), timeout=30).json()
    st.subheader("Indexed")
    for doc in docs:
        st.write(f"{doc['filename']} ({doc['chunks']} chunks)")

question = st.text_input("Question", "How many remote days are allowed per week?")
if st.button("Ask") and question.strip():
    res = requests.post(
        f"{API}/query",
        json={"question": question, "session_id": st.session_state.session_id, "top_k": 5},
        headers=headers(),
        timeout=120,
    )
    data = res.json()
    if res.ok:
        st.session_state.session_id = data.get("session_id")
        st.markdown(data["answer"])
        for src in data.get("sources", []):
            st.caption(f"{src['document']} p.{src.get('page')} · {src['score']}")
            st.write(src["snippet"])
    else:
        st.error(data.get("detail", "Query failed"))
