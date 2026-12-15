"""Streamlit front end for the AG News classifier (Person 6). It talks to the FastAPI service.

Run (API must be running first):
    pip install -r frontend/requirements.txt
    streamlit run frontend/streamlit_app.py
Use another API address with:  API_URL=http://host:8000 streamlit run frontend/streamlit_app.py
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
ICONS = {"World": "🌍", "Sports": "⚽", "Business": "💼", "Sci/Tech": "🚀"}
EXAMPLES = {
    "Sports": "Manchester United beat Chelsea 2-1 in the Premier League",
    "Sci/Tech": "Apple unveils a new chip that makes laptops faster",
    "Business": "Oil prices surge as company profits fall on Wall Street",
    "World": "UN leaders meet to discuss a ceasefire in the Middle East",
}

st.set_page_config(page_title="AG News Classifier", page_icon="📰", layout="centered")
st.title("📰 AG News Topic Classifier")
st.caption("Type a news headline or article and see which topic the model predicts: World, Sports, Business or Sci/Tech.")


def api_error(resp: requests.Response) -> str:
    """Turn an API error response into a readable message."""
    try:
        body = resp.json()
    except ValueError:
        return f"HTTP {resp.status_code}: {resp.text[:200]}"
    if "problems" in body:
        return "; ".join(f"{p['field']}: {p['message']}" for p in body["problems"])
    detail = body.get("detail", body)
    return detail.get("error", str(detail)) if isinstance(detail, dict) else str(detail)


@st.cache_data(ttl=10, show_spinner=False)
def fetch_models(url: str):
    r = requests.get(f"{url}/models", timeout=5)
    r.raise_for_status()
    return r.json()


with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API address", API_URL).rstrip("/")
    try:
        models = fetch_models(api_url)
        st.success("API connected")
    except requests.RequestException:
        models = []
        st.error("Cannot reach the API. Start it with:\n\n`uvicorn api.app:app --port 8000`")
    available = [m for m in models if m["available"]]
    names = {m["display_name"]: m["name"] for m in available}
    choice = st.selectbox("Model", list(names) or ["(no model available)"], disabled=not names)
    compare_all = st.checkbox("Compare all available models", value=False, disabled=len(names) < 2)
    missing = [m["display_name"] for m in models if not m["available"]]
    if missing:
        st.caption("Not loaded on the server: " + ", ".join(missing))

st.write("**Try an example:**")
cols = st.columns(4)
for col, (topic, sentence) in zip(cols, EXAMPLES.items()):
    if col.button(f"{ICONS[topic]} {topic}"):
        st.session_state["text"] = sentence

text = st.text_area("News text", key="text", height=140, placeholder="Type or paste an English news text here...")

if st.button("Classify", type="primary", disabled=not names):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            if compare_all:
                r = requests.post(f"{api_url}/predict/compare", json={"text": text}, timeout=60)
            else:
                r = requests.post(f"{api_url}/predict", json={"text": text, "model": names[choice]}, timeout=60)
        except requests.RequestException as exc:
            st.error(f"Could not reach the API: {exc}")
        else:
            if r.status_code != 200:
                st.error(api_error(r))
            elif compare_all:
                rows = [{"Model": x["model"], "Topic": f"{ICONS[x['label']]} {x['label']}",
                         "Confidence": f"{x['confidence']:.1%}", "Latency (ms)": x["latency_ms"]}
                        for x in r.json()["results"]]
                st.dataframe(pd.DataFrame(rows), hide_index=True)
            else:
                res = r.json()
                st.subheader(f"{ICONS[res['label']]} {res['label']}")
                st.progress(min(max(res["confidence"], 0.0), 1.0), text=f"Confidence: {res['confidence']:.1%}")
                st.bar_chart(pd.Series(res["probabilities"], name="probability"))
                st.caption(f"Model: {res['model']} · latency {res['latency_ms']} ms")
