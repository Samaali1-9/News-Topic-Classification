import os
import gc
import html
import time

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import HfApi
from transformers import pipeline

# -------------------- Configuration --------------------
st.set_page_config(page_title="NewsPulse", page_icon="⚡", layout="wide")

def get_secret(name, default=""):
    """Read Streamlit Secrets safely, then fall back to environment variables."""
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return value or os.getenv(name, default)

HF_USER = get_secret("HF_USER", "salma456")
HF_TOKEN = get_secret("HF_TOKEN", "")
MAX_ROWS = 1000
MAX_LENGTH = 128

# All six model folders shown in Google Drive.
DISPLAY = {
    "albert": "ALBERT-base-v2",
    "bert": "BERT-base",
    "deberta": "DeBERTa-v3-small",
    "distilbert": "DistilBERT",
    "electra": "ELECTRA-small",
    "roberta": "RoBERTa-base",
}

MODEL_REPOS = {
    name: f"{HF_USER}/newspulse-{name}"
    for name in DISPLAY
}

ID2LABEL = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
STYLE = {
    "World": ("🌍", "#0EA5E9"),
    "Sports": ("⚽", "#2563EB"),
    "Business": ("💼", "#1D4ED8"),
    "Sci/Tech": ("🚀", "#1E40AF"),
}
EXAMPLES = [
    "Manchester United beat Chelsea 2-1 in the Premier League",
    "Apple unveils a new chip that makes laptops faster",
    "Oil prices surge as company profits fall on Wall Street",
    "UN leaders meet to discuss a ceasefire in the Middle East",
]

# -------------------- Styling --------------------
st.markdown("""
<style>
/* NewsPulse dark neon theme — styling only */
:root {
    color-scheme: dark;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background: #08090F !important;
    color: #F2F3FA !important;
}

.block-container {
    max-width: 1200px !important;
    padding-top: 1.65rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

h1, h2, h3, h4, h5, p, label,
.stMarkdown, .stCaption, [data-testid="stWidgetLabel"] {
    color: #E8E9F2 !important;
}

/* Banner: same wide, rounded placement and proportions as the reference */
div[data-testid="stImage"] {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 auto 1.35rem auto !important;
}

div[data-testid="stImage"] img {
    display: block !important;
    width: 100% !important;
    max-width: 100% !important;
    height: auto !important;
    object-fit: contain !important;
    border-radius: 12px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.30) !important;
}

/* Result cards and prediction details */
.result-card {
    background: #111421;
    border: 1px solid var(--accent);
    border-radius: 16px;
    padding: 20px;
    margin: 12px 0;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
    color: #F2F3FA;
}
.result-title {
    text-align: center;
    font-size: 1.8rem;
    font-weight: 800;
    color: var(--accent);
}
.result-icon {text-align:center; font-size:3.5rem;}
.bar-row {
    display:grid;
    grid-template-columns:110px 1fr 65px;
    gap:10px;
    align-items:center;
    margin:12px 0;
    color:#E4E7F2;
}
.bar-track {
    height:12px;
    background:#292D40;
    border-radius:9px;
    overflow:hidden;
}
.bar-fill {height:12px; border-radius:9px;}
.note {
    text-align:center;
    color:#A6ADC4;
    margin-top:14px;
    font-size:.9rem;
}

/* Select boxes, text fields and upload area */
div[data-baseweb="select"] > div,
.stTextArea textarea,
.stTextInput input,
.stFileUploader section {
    background:#1D1D29 !important;
    color:#F2F3FA !important;
    border:1px solid #303143 !important;
    border-radius:11px !important;
}
div[data-baseweb="select"] *,
.stTextArea textarea,
.stTextInput input {
    color:#F2F3FA !important;
}
.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color:#A1A4B6 !important;
}
div[data-baseweb="popover"],
div[data-baseweb="menu"],
ul[role="listbox"] {
    background:#1D1D29 !important;
    color:#F2F3FA !important;
}
li[role="option"] {
    background:#1D1D29 !important;
    color:#F2F3FA !important;
}
li[role="option"]:hover {
    background:#303047 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background:linear-gradient(110deg,#3157D5,#7446D8) !important;
    color:#FFFFFF !important;
    border:1px solid #5368D9 !important;
    border-radius:10px !important;
    font-weight:700 !important;
    box-shadow:0 5px 14px rgba(76, 75, 210, .20) !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    background:linear-gradient(110deg,#416BEE,#8759E8) !important;
    color:#FFFFFF !important;
    border:1px solid #7184F0 !important;
}

/* Tabs: pink active indicator as in the reference */
button[data-baseweb="tab"] {
    color:#D5D7E2 !important;
    font-weight:600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color:#FF4D79 !important;
}
button[data-baseweb="tab"] [data-testid="stMarkdownContainer"] p {
    color:inherit !important;
}
div[data-baseweb="tab-highlight"] {
    background-color:#FF4D79 !important;
}
div[data-baseweb="tab-border"] {
    background-color:#292A36 !important;
}

/* Information and status messages */
div[data-testid="stAlert"] {
    background:#102342 !important;
    border:1px solid #17345F !important;
    border-radius:11px !important;
    color:#9BCBFF !important;
}
div[data-testid="stAlert"] * {
    color:#9BCBFF !important;
}
[data-testid="stCaptionContainer"] {
    color:#A1A7BA !important;
}
hr {
    border-color:#292A36 !important;
}
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background:#111421 !important;
}
[data-testid="stFileUploader"] {
    color:#E8E9F2 !important;
}
</style>
""", unsafe_allow_html=True)

# Keep the banner feature when the image is included in the GitHub repository.
# The app can still start if the banner file has not been uploaded yet.
BANNER_PATH = "newspulse_banner.webp"
if os.path.exists(BANNER_PATH):
    st.image(BANNER_PATH, use_container_width=True)
else:
    st.title("⚡ NewsPulse")
    st.caption("AI-powered News Topic Classification")


# -------------------- Model discovery/loading --------------------
@st.cache_data(ttl=300)
def find_models(username, token):
    """Return accessible model repos and repos that are not accessible yet."""
    found = {}
    missing = {}
    api = HfApi(token=token or None)

    for name in DISPLAY:
        repo_id = f"{username}/newspulse-{name}"
        try:
            api.repo_info(repo_id=repo_id, repo_type="model")
            found[name] = repo_id
        except Exception as exc:
            missing[name] = str(exc).splitlines()[0][:180]

    return found, missing


@st.cache_resource(max_entries=1, show_spinner=False)
def load_model(repo_id, token):
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "text-classification",
        model=repo_id,
        token=token or None,
        device=device,
    )


def clean_label(label):
    if label.startswith("LABEL_"):
        try:
            return ID2LABEL[int(label.split("_")[1])]
        except (ValueError, KeyError, IndexError):
            return label
    return label


def is_english(text):
    letters = [c for c in text if c.isalpha()]
    return not letters or sum(c.isascii() for c in letters) / len(letters) > 0.6


def predict(model_name, text, available):
    clf = load_model(available[model_name], HF_TOKEN)
    start = time.perf_counter()
    scores = clf(text, top_k=None, truncation=True, max_length=MAX_LENGTH)
    elapsed = (time.perf_counter() - start) * 1000
    probs = {clean_label(item["label"]): float(item["score"]) for item in scores}
    return probs, elapsed


def render_result(probs, title, note=""):
    best = max(probs, key=probs.get)
    icon, color = STYLE.get(best, ("📰", "#64748b"))
    parts = [
        f'<div class="result-card" style="--accent:{color}">',
        f'<div class="result-icon">{icon}</div>',
        f'<div class="result-title">{html.escape(best)}</div>',
    ]
    for label, probability in sorted(probs.items(), key=lambda item: -item[1]):
        label_icon = STYLE.get(label, ("", ""))[0]
        label_color = STYLE.get(label, ("", "#64748b"))[1]
        parts.append(
            f'<div class="bar-row"><span>{label_icon} {html.escape(label)}</span>'
            f'<div class="bar-track"><div class="bar-fill" '
            f'style="width:{probability*100:.1f}%;background:{label_color}"></div></div>'
            f'<span>{probability:.1%}</span></div>'
        )
    if note:
        parts.append(f'<div class="note">{html.escape(note)}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def model_label(name):
    return DISPLAY.get(name, name)


# -------------------- Check configuration --------------------
if not HF_USER:
    st.error("HF_USER is missing. Add it in Streamlit app Settings → Secrets.")
    st.stop()

with st.spinner("Checking all six Hugging Face model repositories..."):
    AVAILABLE, MISSING = find_models(HF_USER, HF_TOKEN)

ready_count = len(AVAILABLE)
total_count = len(DISPLAY)

st.subheader("Model availability")
st.progress(ready_count / total_count)
st.caption(f"{ready_count} of {total_count} models are accessible.")

status_cols = st.columns(3)
for index, (model_name, display_name) in enumerate(DISPLAY.items()):
    with status_cols[index % 3]:
        if model_name in AVAILABLE:
            st.success(f"✓ {display_name}")
        else:
            st.warning(f"Not connected: {display_name}")

if MISSING:
    with st.expander("Why are some models not available?"):
        st.write(
            "The app currently loads models from Hugging Face Hub. "
            "A model folder stored only in Google Drive cannot be loaded by "
            "Streamlit Community Cloud automatically."
        )
        st.write("Expected Hugging Face repositories:")
        for model_name in MISSING:
            st.code(MODEL_REPOS[model_name], language=None)
        st.info(
            "Upload the missing model folders to the matching Hugging Face "
            "repositories, or check the repository names and HF_TOKEN access."
        )

if not AVAILABLE:
    st.error(
        "No Hugging Face models are accessible yet. Check HF_USER, HF_TOKEN, "
        "and the repository names shown above."
    )
    st.stop()

st.caption("Ready models: " + " · ".join(model_label(n) for n in AVAILABLE))

if "history" not in st.session_state:
    st.session_state.history = []

# -------------------- Tabs --------------------
live_tab, compare_tab, batch_tab = st.tabs(
    ["📰 Live", "⚖️ Compare all connected models", "📁 Batch (CSV)"]
)

with live_tab:
    left, right = st.columns([1, 1], gap="large")
    with left:
        selected_model = st.selectbox(
            "Model",
            options=list(AVAILABLE.keys()),
            format_func=model_label,
            key="live_model",
        )
        st.caption("Try an example:")
        example = st.selectbox("Examples", ["Choose an example..."] + EXAMPLES, key="live_example")
        if example != "Choose an example...":
            st.session_state.live_headline = example
        headline = st.text_area(
            "News headline",
            height=130,
            placeholder="Type a news headline in English...",
            key="live_headline",
        )

        classify_clicked = st.button("⚡ Classify", type="primary", use_container_width=True)
        save_clicked = st.button("💾 Save to history", use_container_width=True)

    with right:
        if classify_clicked or save_clicked:
            if not headline.strip():
                st.warning("Please enter a headline first.")
            elif not is_english(headline):
                st.warning("Please write the headline in English. These models were trained for English news.")
            else:
                try:
                    with st.spinner(f"Running {model_label(selected_model)}..."):
                        probs, elapsed = predict(selected_model, headline, AVAILABLE)
                    best = max(probs, key=probs.get)
                    confidence = probs[best]
                    certainty = "High confidence" if confidence >= 0.8 else "⚠️ Not sure"
                    render_result(
                        probs,
                        model_label(selected_model),
                        f"{model_label(selected_model)} · {certainty} · {elapsed:.0f} ms · {len(headline.split())} words",
                    )
                    if save_clicked:
                        st.session_state.history.insert(
                            0,
                            {
                                "Headline": headline.strip(),
                                "Model": model_label(selected_model),
                                "Topic": f"{STYLE.get(best, ('📰',))[0]} {best}",
                                "Confidence": f"{confidence:.1%}",
                            },
                        )
                        st.success("Saved to history.")
                except Exception as exc:
                    st.error(f"Could not run this model: {exc}")

    st.subheader("History")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("Your saved predictions will appear here.")

with compare_tab:
    compare_text = st.text_area(
        "News headline",
        height=110,
        placeholder="Enter one English news headline to compare all connected models...",
        key="compare_headline",
    )
    if st.button("⚖️ Compare all connected models", type="primary"):
        if not compare_text.strip():
            st.warning("Please enter a headline first.")
        elif not is_english(compare_text):
            st.warning("Please write the headline in English.")
        else:
            rows = []
            totals = dict.fromkeys(ID2LABEL.values(), 0.0)
            picks = []
            progress = st.progress(0)
            status = st.empty()
            try:
                names = list(AVAILABLE.keys())
                for index, name in enumerate(names):
                    status.write(f"Running {model_label(name)} ({index + 1}/{len(names)})...")
                    probs, elapsed = predict(name, compare_text, AVAILABLE)
                    best = max(probs, key=probs.get)
                    picks.append(best)
                    for label in totals:
                        totals[label] += probs.get(label, 0.0)
                    rows.append({
                        "Model": model_label(name),
                        "Topic": f"{STYLE.get(best, ('📰',))[0]} {best}",
                        "Confidence": f"{probs[best]:.1%}",
                        "Latency (ms)": round(elapsed),
                    })
                    progress.progress((index + 1) / len(names))
                    gc.collect()

                average = {label: value / len(names) for label, value in totals.items()}
                winner = max(average, key=average.get)
                agreement = f"{picks.count(winner)} of {len(names)} models agree"
                if len(set(picks)) > 1:
                    agreement += " · ⚠️ The models disagree"
                render_result(average, "Average prediction", f"Soft voting · {agreement}")
                st.subheader("Every model")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Comparison stopped because a model could not be loaded: {exc}")
            finally:
                status.empty()
                progress.empty()

with batch_tab:
    st.write("Upload a CSV file containing a column named `text`.")
    batch_model = st.selectbox(
        "Model for batch prediction",
        options=list(AVAILABLE.keys()),
        format_func=model_label,
        key="batch_model",
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if "text" not in df.columns:
                st.error("The CSV file needs a column named 'text'.")
            elif not 0 < len(df) <= MAX_ROWS:
                st.error(f"The file must contain between 1 and {MAX_ROWS} rows.")
            elif st.button("Run batch prediction", type="primary"):
                predictions = []
                confidences = []
                progress = st.progress(0)
                try:
                    clf = load_model(AVAILABLE[batch_model], HF_TOKEN)
                    texts = df["text"].fillna("").astype(str).tolist()
                    for i, text_value in enumerate(texts):
                        output = clf(
                            text_value,
                            truncation=True,
                            max_length=MAX_LENGTH,
                        )
                        predictions.append(clean_label(output["label"]))
                        confidences.append(round(float(output["score"]), 4))
                        progress.progress((i + 1) / len(texts))
                    result_df = df.copy()
                    result_df["predicted_topic"] = predictions
                    result_df["confidence"] = confidences
                    st.subheader("Predictions")
                    st.dataframe(result_df.head(50), use_container_width=True, hide_index=True)
                    csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "⬇️ Download all predictions",
                        data=csv_bytes,
                        file_name=f"predictions_{batch_model}.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(f"Batch prediction failed: {exc}")
                finally:
                    progress.empty()
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError):
            st.error("Could not read this CSV. Please save it as UTF-8 CSV.")
