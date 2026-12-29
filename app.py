"""Streamlit demo: paste a source and an answer, see which words are not supported."""

import html
import time

import streamlit as st

from halludetect.data import load
from halludetect.detector import Detector

st.set_page_config(page_title="RAG Hallucination Detector", page_icon="🔍", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 2rem; max-width: 1080px}
    h1 {font-size: 2.2rem !important}
    .answer {font-size: 1.1rem; line-height: 1.9; border: 0; border-left: 4px double #9a3412;
             padding: 14px 18px}
    mark {background: linear-gradient(transparent 12%, #ffe14d 12%, #ffe14d 88%, transparent 88%);
          color: #29241c; padding: 2px 3px}
    mark sup {font-weight: 700; margin-left: 3px}
    </style>""",
    unsafe_allow_html=True,
)

# Test-split answers picked to show two hits, one clean answer and one mistake.
EXAMPLES = {
    "Write your own": None,
    "An invented average temperature": "12458",
    "A fire reported as out": "729",
    "A clean summary": "147",
    "A mistake the detector misses": "1604",
}


@st.cache_resource(show_spinner="Loading the detector...")
def load_detector() -> Detector:
    detector = Detector()
    detector.detect("The first call is slow on a GPU.", "So it runs before any timing.")
    return detector


@st.cache_data
def load_examples() -> dict:
    return {e.id: e for e in load("test")}


def highlight(text: str, found) -> str:
    parts, position = [], 0
    for (start, end), confidence in found:
        parts.append(html.escape(text[position:start]))
        parts.append(f"<mark>{html.escape(text[start:end])}<sup>{confidence:.0%}</sup></mark>")
        position = end
    return "".join([*parts, html.escape(text[position:])]).replace("\n", "<br>")


detector = load_detector()
st.title("RAG Hallucination Detector")
st.caption("Marks the words in an answer that the source does not support. Runs locally.")

name = st.selectbox("Example", list(EXAMPLES))
example = load_examples()[EXAMPLES[name]] if EXAMPLES[name] else None

left, right = st.columns(2)
source = left.text_area("Source", example.prompt if example else "", height=170, key=f"s{name}")
answer = right.text_area("Answer", example.response if example else "", height=170, key=f"a{name}")

if st.button("Check the answer", type="primary") and source.strip() and answer.strip():
    start = time.perf_counter()
    found = detector.detect(source, answer)
    elapsed = (time.perf_counter() - start) * 1000
    if found:
        st.error(f"{len(found)} unsupported passage(s), checked in {elapsed:.0f} ms")
    else:
        st.success(f"Nothing unsupported found, checked in {elapsed:.0f} ms")
    st.markdown(f'<div class="answer">{highlight(answer, found)}</div>', unsafe_allow_html=True)
    if example:
        marked = [example.response[s:e] for s, e in example.spans]
        st.caption("Human annotators marked: " + ("; ".join(marked) if marked else "nothing"))
