from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from retrieval import precision_at_k, rank, rocchio

ASSETS = Path(__file__).parent / "assets"
CLASSES = ["Glioma", "Meningioma", "Pituitary"]
IMAGES_PER_ROW = 5
CORRECT_COLOR, WRONG_COLOR = "#16a34a", "#dc2626"
MODEL_2 = "Model 2 (triplet loss)"
MODEL_1C = "Model 1c (BiomedCLIP, frozen)"

st.set_page_config(page_title="Similar Brain Tumor MRI Search", layout="wide")

# Clean medical theme: white background with green accents.
st.markdown(
    """
<style>
.stApp { background: #ffffff; color: #12372a; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: #eef8f1;
    border-right: 1px solid #cfe8d8;
}
h1 { color: #0f7a3d; font-weight: 700; }
h2, h3, h4 { color: #12503a; }
[data-testid="stCaptionContainer"], .stCaption { color: #4b6b5c; }
.stTabs [data-baseweb="tab"] { color: #4b6b5c; font-weight: 600; }
.stTabs [aria-selected="true"] { color: #16a34a; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #16a34a; }
.stButton > button {
    border-radius: 10px;
    border: 1px solid #9fd5b3;
    background: #ffffff;
    color: #12503a;
}
.stButton > button:hover { border-color: #16a34a; color: #16a34a; }
.stButton > button[kind="primary"] {
    background: #16a34a;
    border: none;
    color: #ffffff;
}
.stButton > button[kind="primary"]:hover { background: #128a3e; color: #ffffff; }
[data-testid="stImage"] img { border-radius: 10px; }
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* Force readable colors even if .streamlit/config.toml is not picked up */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, label, label p,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stRadio"] div, [data-testid="stCheckbox"] span,
[data-testid="stSlider"] div, [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] {
    color: #12372a !important;
}
[data-testid="stSliderThumbValue"] { color: #0f7a3d !important; font-weight: 600; }
[data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #9fd5b3 !important;
    border-radius: 10px;
}
[data-baseweb="select"] div, [data-baseweb="select"] span, [data-baseweb="select"] svg {
    color: #12372a !important;
    fill: #12372a !important;
}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {
    background: #ffffff !important;
    color: #12372a !important;
}
[data-baseweb="popover"] li:hover { background: #e3f4e9 !important; }
[data-testid="stSlider"] [role="slider"] { background-color: #16a34a !important; box-shadow: none !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stImageCaption"] { color: #4b6b5c !important; }
.stTabs [data-baseweb="tab"] p { color: inherit !important; }
[data-testid="stAlert"] p { color: #12372a !important; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_assets():
    meta = pd.read_csv(ASSETS / "meta.csv")
    embeddings = {MODEL_2: np.load(ASSETS / "emb_model2.npy")}
    if (ASSETS / "emb_model1c.npy").exists():
        embeddings[MODEL_1C] = np.load(ASSETS / "emb_model1c.npy")

    for name, matrix in embeddings.items():
        if len(matrix) != len(meta):
            raise ValueError(f"{name}: {len(matrix)} embeddings, but meta.csv lists {len(meta)} images")
    n_thumbs = len(list((ASSETS / "thumbs").glob("*.jpg")))
    if n_thumbs != len(meta):
        raise ValueError(f"thumbs/ contains {n_thumbs} images, but meta.csv lists {len(meta)} images")
    return meta, embeddings


@st.cache_data
def load_thumbnail(index, border_color=None):
    image = Image.open(ASSETS / "thumbs" / f"{index}.jpg").convert("RGB")
    return ImageOps.expand(image, border=6, fill=border_color) if border_color else image


def reset_feedback(query_vector):
    st.session_state.update(query=query_vector.copy(), relevant=[], non_relevant=[], round=0)


def sidebar_controls(model_names):
    with st.sidebar:
        settings = {
            "model": st.selectbox("Embedding model", model_names),
            "k": st.slider("Number of results (K)", 5, 20, 10),
        }
        st.markdown("**Relevance feedback (Rocchio)**")
        settings["beta"] = st.slider("β (relevant examples)", 0.0, 1.5, 1.0, 0.05)
        settings["gamma"] = st.slider("γ (non-relevant examples)", 0.0, 1.0, 0.5, 0.05)
        settings["manual"] = st.radio(
            "Judgment", ["Automatic (from class labels)", "Manual (tick the relevant ones)"]
        ).startswith("Manual")
        settings["show_labels"] = st.checkbox("Show ground-truth labels on results", True)
        settings["class_filter"] = st.selectbox("Query class", ["All"] + CLASSES)
    return settings


def pick_query(meta, class_filter):
    labels, pids = meta.label.values, meta.pid.values
    candidates = np.arange(len(meta)) if class_filter == "All" else np.where(labels == CLASSES.index(class_filter))[0]
    return int(st.selectbox(
        "Query image", candidates,
        format_func=lambda i: f"#{i} - {CLASSES[labels[i]]} - patient {pids[i]}",
    ))


def show_results(top, is_correct, labels, settings, round_number):
    columns = st.columns(IMAGES_PER_ROW)
    manual_picks = {}
    for position, index in enumerate(top):
        with columns[position % IMAGES_PER_ROW]:
            border = None
            if settings["show_labels"]:
                border = CORRECT_COLOR if is_correct[position] else WRONG_COLOR
            caption = CLASSES[labels[index]] if settings["show_labels"] else f"#{index}"
            st.image(load_thumbnail(int(index), border), caption=caption, width="stretch")
            if settings["manual"]:
                manual_picks[int(index)] = st.checkbox("relevant", key=f"rel_{round_number}_{index}")
    return manual_picks


def apply_feedback(top, is_correct, manual_picks, embeddings, query_idx, settings):
    state = st.session_state
    if settings["manual"]:
        relevant = [i for i, picked in manual_picks.items() if picked]
        non_relevant = [i for i, picked in manual_picks.items() if not picked]
    else:
        relevant = [int(i) for i in top[is_correct]]
        non_relevant = [int(i) for i in top[~is_correct]]
    state.relevant += relevant
    state.non_relevant += non_relevant
    state.query = rocchio(embeddings[query_idx], embeddings, state.relevant, state.non_relevant,
                          1.0, settings["beta"], settings["gamma"])
    state.round += 1


def demo_tab(meta, all_embeddings):
    st.title("Similar Brain Tumor MRI Case Retrieval")
    st.caption("Research demo, not a diagnostic tool. Collection: test-patient images (split 0) of the Cheng dataset.")
    settings = sidebar_controls(list(all_embeddings))
    embeddings = all_embeddings[settings["model"]]
    labels, pids = meta.label.values, meta.pid.values
    query_idx = pick_query(meta, settings["class_filter"])

    if st.session_state.get("query_key") != (settings["model"], query_idx):
        st.session_state.query_key = (settings["model"], query_idx)
        reset_feedback(embeddings[query_idx])
    state = st.session_state

    judged = set(state.relevant) | set(state.non_relevant)
    top = rank(state.query, embeddings, pids, query_idx, judged)[: settings["k"]]
    is_correct = labels[top] == labels[query_idx]

    query_col, results_col = st.columns([1, 4])
    with query_col:
        st.image(load_thumbnail(query_idx), caption=f"Query: {CLASSES[labels[query_idx]]}", width="stretch")
        st.write(f"Feedback round: **{state.round}**")
    with results_col:
        precision = precision_at_k(labels[top], labels[query_idx]) * 100
        note = "  (residual collection: already-judged images are hidden)" if state.round else ""
        st.markdown(f"**Top-{settings['k']}** | Precision@{settings['k']} = **{precision:.0f}%**{note}")
        manual_picks = show_results(top, is_correct, labels, settings, state.round)
        apply_col, reset_col = st.columns(2)
        if apply_col.button("Apply feedback", type="primary"):
            apply_feedback(top, is_correct, manual_picks, embeddings, query_idx, settings)
            st.rerun()
        if reset_col.button("Reset"):
            reset_feedback(embeddings[query_idx])
            st.rerun()


def mean_of_cell(cell):
    """'88,4 ± 5,6' -> 88.4"""
    return float(str(cell).split(" ± ")[0].replace(",", "."))


def results_tab():
    st.subheader("Experiment results (5 patient-level splits)")
    table_path = ASSETS / "Tabel2_performa_model.csv"
    if not table_path.exists():
        st.info("Tabel2_performa_model.csv is not in assets/ yet.")
        return
    table = pd.read_csv(table_path).rename(columns={"Skenario": "Scenario"})
    st.dataframe(table, width="stretch", hide_index=True)
    table["mAP"] = table["mAP (%)"].map(mean_of_cell)
    st.bar_chart(table.pivot(index="Model", columns="Scenario", values="mAP"))
    st.caption("Model 3 is compared with Model 2 on the same residual collection.")


def about_tab():
    st.markdown("""
**Method** 
- Model 1: frozen features (ResNet-50, DINOv2, BiomedCLIP) + cosine similarity
- Model 2: ResNet-50 fine-tuned with triplet loss (128-D embedding)
- Model 3: Model 2 + Rocchio relevance feedback. Relevance is defined per tumor class

**Protocol** 
- Patient-level split (60/20/20); images from the same patient as the query are excluded from the ranking.
- The demo uses test-patient images from split 0, so the model never saw them during training.

**Dataset** Cheng, J. Brain tumor dataset, figshare, doi:10.6084/m9.figshare.1512427.v5.

Nafhilal Akbiratul Firmansyah (202210370311099), Informatics, UMM. 

Supervisor: Dr. Ir. Agus Eko Minarno.

Not a medical device; for research and learning purposes only.
""")


def main():
    try:
        meta, embeddings = load_assets()
    except FileNotFoundError as error:
        st.error(f"Assets are incomplete ({error.filename}). Run prepare_demo_assets.py first.")
        st.stop()
    except ValueError as error:
        st.error(f"Inconsistent assets: {error}")
        st.stop()

    demo, results, about = st.tabs(["Search Feature Demonstration", "Experiment Results", "About"])
    with demo:
        demo_tab(meta, embeddings)
    with results:
        results_tab()
    with about:
        about_tab()


main()