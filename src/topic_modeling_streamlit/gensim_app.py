import os
import socket
import sys
from html import escape
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
import xxhash

from topic_modeling_streamlit.cache_locks import device_compute_lock
from topic_modeling_streamlit.course_ui import course_run_button, passage_text
from topic_modeling_streamlit.data_lib import create_chunked_data, get_metadata
from topic_modeling_streamlit.gensim_lib import (
    colorize_topics,
    create_dtm,
    create_dtm_heatmap,
    get_tagger,
    infer_text,
    load_or_train_lda,
    parse_topic_labels,
    pyldavis_html,
)
from topic_modeling_streamlit.public_analyses import public_view, publish_button
from topic_modeling_streamlit.security import (
    MAX_LABEL_CHARS,
    MAX_TEXT_CHARS,
    csv_bytes,
    require_compute_access,
    validate_upload,
)

st.set_page_config(layout="wide", initial_sidebar_state="collapsed")
public_view("gensim")
st.title("Gensim (LDA) トピックモデル")

DEFAULTS: dict[str, Any] = {
    "Random state": 42,
    "Topics": 40,
    "Iterations": 2000,
    "Training batch size": 4000,
    "Passes": 15,
    "Chunk size (tokens)": 2000,
    "Min chunk size (tokens)": 20,
    "Chunks per work (0 = all)": 0,
    "Min document frequency": 5,
    "Max document frequency": 0.5,
    "Dictionary": "NOVEL",
    "Token form": "lemma",
    "Remove proper nouns": True,
    "Exclude parts of speech": [],
}
PRESETS = {
    "Full corpus": DEFAULTS,
    "Quick exploration": {
        **DEFAULTS,
        "Topics": 20,
        "Iterations": 100,
        "Passes": 2,
        "Chunk size (tokens)": 250,
        "Chunks per work (0 = all)": 5,
        "Min document frequency": 2,
        "Max document frequency": 0.9,
    },
}
CORPUS_NAME = "Aozora Bunko fiction"
COURSE_PRESET = "Quick exploration"

course_run = course_run_button()
st.markdown(f"{CORPUS_NAME} · {COURSE_PRESET} preset")

st.sidebar.header("Advanced settings")
for name, default in DEFAULTS.items():
    st.session_state.setdefault(f"lda_{name}", default)
preset = st.sidebar.selectbox("Settings preset", list(PRESETS))
if st.sidebar.button("Apply preset"):
    st.session_state.update(
        {f"lda_{name}": value for name, value in PRESETS[preset].items()}
    )


SETTING_LIMITS = {
    "Random state": 2**32 - 1,
    "Topics": 200,
    "Iterations": 2000,
    "Training batch size": 4000,
    "Passes": 20,
    "Chunk size (tokens)": 8000,
    "Min chunk size (tokens)": 8000,
    "Chunks per work (0 = all)": 1000,
    "Min document frequency": 50000,
}


def setting(name, minimum):
    return st.number_input(
        name, min_value=minimum, max_value=SETTING_LIMITS[name], key=f"lda_{name}"
    )


with st.sidebar.form("lda_settings"):
    st.subheader("LDA settings")
    setting("Random state", 0)
    setting("Topics", 2)
    setting("Iterations", 1)
    setting("Training batch size", 10)
    setting("Passes", 1)
    st.subheader("Corpus settings")
    setting("Chunk size (tokens)", 10)
    setting("Min chunk size (tokens)", 1)
    setting("Chunks per work (0 = all)", 0)
    setting("Min document frequency", 1)
    st.number_input(
        "Max document frequency",
        min_value=0.01,
        max_value=1.0,
        key="lda_Max document frequency",
    )
    st.selectbox(
        "Dictionary",
        ["NOVEL", "CWJ", "CSJ"],
        key="lda_Dictionary",
        format_func=lambda name: {
            "NOVEL": "UniDic-Novel",
            "CWJ": "UniDic-CWJ",
            "CSJ": "UniDic-CSJ",
        }[name],
    )
    st.selectbox("Token form", ["lemma", "surface"], key="lda_Token form")
    st.checkbox("Remove proper nouns", key="lda_Remove proper nouns")
    st.multiselect(
        "Exclude parts of speech",
        [
            "名詞",
            "動詞",
            "形容詞",
            "副詞",
            "助詞",
            "助動詞",
            "記号",
            "補助記号",
            "空白",
        ],
        key="lda_Exclude parts of speech",
    )
    custom_run = st.form_submit_button("Run custom analysis")
st.sidebar.caption(f"Running on {socket.gethostname()}")
with st.sidebar.expander("LDA model"):
    st.image("https://upload.wikimedia.org/wikipedia/commons/4/4d/Smoothed_LDA.png")
    st.markdown(
        "$\\theta$ is each document's topic distribution; $\\varphi$ is each topic's word distribution."
    )


def source_revision(dictionary_name) -> tuple[tuple[str, int, int], ...]:
    corpus_dir = Path("Aozora-Bunko-Fiction-Selection-2022-05-30")
    source_files = [
        corpus_dir / "groups.csv",
        *sorted((corpus_dir / "Plain").glob("*.txt")),
    ]
    dictionary_dir = os.environ.get(f"MECAB_DICDIR_{dictionary_name}")
    if dictionary_dir:
        source_files.extend(
            Path(dictionary_dir) / name
            for name in ("sys.dic", "unk.dic", "matrix.bin", "char.bin", "dicrc")
        )
    return tuple(
        (str(path), path.stat().st_size, path.stat().st_mtime_ns)
        for path in source_files
        if path.exists()
    )


@st.cache_data(max_entries=5, show_spinner="Preparing corpus…")
def create_cached_chunked_data(
    revision,
    tokenizer_version,
    chunk_size,
    min_chunk_size,
    chunks_per_work,
    preprocessing,
):
    with device_compute_lock("cpu"):
        return create_chunked_data(
            get_metadata(), chunk_size, min_chunk_size, chunks_per_work, **preprocessing
        )


@st.cache_data(max_entries=5, show_spinner="Loading or training LDA…")
def create_lda_model(
    cache_key,
    _docs,
    min_df,
    max_df,
    random_state,
    num_topics,
    chunksize,
    passes,
    iterations,
):
    return load_or_train_lda(
        cache_key,
        _docs,
        min_df=min_df,
        max_df=max_df,
        random_state=random_state,
        num_topics=num_topics,
        chunksize=chunksize,
        passes=passes,
        iterations=iterations,
    )


if course_run or custom_run:
    settings = (
        PRESETS[COURSE_PRESET].copy()
        if course_run
        else {name: st.session_state[f"lda_{name}"] for name in DEFAULTS}
    )
    run_preset = next(
        (name for name, values in PRESETS.items() if values == settings),
        "Custom settings",
    )
    random_state = settings["Random state"]
    num_topics = settings["Topics"]
    iterations = settings["Iterations"]
    chunksize = settings["Training batch size"]
    passes = settings["Passes"]
    chunk_size = settings["Chunk size (tokens)"]
    min_chunk_size = settings["Min chunk size (tokens)"]
    chunks_per_work = settings["Chunks per work (0 = all)"]
    min_df = settings["Min document frequency"]
    max_df = settings["Max document frequency"]
    dictionary_name = settings["Dictionary"]
    try:
        require_compute_access()
        if min_chunk_size > chunk_size:
            raise ValueError("Min chunk size must not exceed chunk size.")
        revision = source_revision(dictionary_name)
        preprocessing = {
            "dictionary": dictionary_name,
            "lemma": settings["Token form"] == "lemma",
            "remove_proper_nouns": settings["Remove proper nouns"],
            "pos_filter": tuple(settings["Exclude parts of speech"]),
        }
        tokenizer_version = version("fugashi-plus")
        corpus_key = xxhash.xxh3_64_hexdigest(
            repr(
                (
                    revision,
                    tokenizer_version,
                    preprocessing,
                    chunk_size,
                    min_chunk_size,
                    chunks_per_work,
                )
            ).encode()
        )
        analysis_key = xxhash.xxh3_64_hexdigest(
            repr(
                (
                    "lda-cache-v1",
                    sys.version_info[:2],
                    version("gensim"),
                    version("numpy"),
                    corpus_key,
                    min_df,
                    max_df,
                    random_state,
                    num_topics,
                    chunksize,
                    passes,
                    iterations,
                )
            ).encode()
        )
        metadata, docs, original_docs = create_cached_chunked_data(
            revision,
            tokenizer_version,
            chunk_size,
            min_chunk_size,
            chunks_per_work,
            preprocessing,
        )
        if not docs:
            raise ValueError(
                "No document chunks were produced. Check the corpus and chunk settings."
            )
        model, dictionary, corpus = create_lda_model(
            analysis_key,
            docs,
            min_df,
            max_df,
            random_state,
            num_topics,
            chunksize,
            passes,
            iterations,
        )
        previous_key = st.session_state.get("lda_result", (None,))[0]
        st.session_state["lda_result"] = (
            analysis_key,
            model,
            dictionary,
            corpus,
            metadata,
            docs,
            original_docs,
        )
        st.session_state["lda_preprocessing"] = preprocessing
        st.session_state["lda_run_preset"] = run_preset
        st.session_state["lda_run_settings"] = settings
        if previous_key != analysis_key:
            st.session_state["lda_labels"] = {}
            st.session_state["lda_label_revision"] = 0
    except (OSError, ValueError) as exc:
        st.error(str(exc))

if "lda_result" not in st.session_state:
    st.stop()

analysis_key, model, dictionary, corpus, metadata, docs, original_docs = (
    st.session_state["lda_result"]
)
metadata_df = metadata.to_pandas()
labels = st.session_state["lda_labels"]
result_view = st.radio(
    "Result view",
    ["Overview", "Explore"],
    horizontal=True,
    key="lda_result_view",
    label_visibility="collapsed",
)
topic_key = f"selected_topic_{analysis_key}"
if topic_key in st.session_state:
    st.session_state[topic_key] = st.session_state[topic_key]

if result_view == "Explore":
    with st.expander("Restore or reset topic labels"):
        uploaded_labels = st.file_uploader(
            "Topic labels CSV", type=["csv"], key=f"labels_upload_{analysis_key}"
        )
        if (
            st.button("Import labels", disabled=uploaded_labels is None)
            and uploaded_labels is not None
        ):
            try:
                labels = parse_topic_labels(
                    uploaded_labels.getvalue(), model.num_topics
                )
                st.session_state["lda_labels"] = labels
                st.session_state["lda_label_revision"] += 1
            except (ValueError, UnicodeDecodeError) as exc:
                st.error(str(exc))
        if st.button("Reset labels"):
            labels.clear()
            st.session_state["lda_label_revision"] += 1
topic_words = [model.show_topic(topic, topn=20) for topic in range(model.num_topics)]
top_words = [", ".join(word for word, _ in words[:3]) for words in topic_words]
topic_names = [
    f"{topic}: {labels.get(topic) or words}" for topic, words in enumerate(top_words)
]

probabilities = create_dtm(
    analysis_key,
    model,
    model.num_topics,
    corpus,
    metadata_df.author.tolist(),
    collapsed=False,
).reset_index(drop=True)
probabilities.columns = topic_names
known = np.array([bool(bow) for bow in corpus])
word_rows = [
    (topic, labels.get(topic, ""), word, probability)
    for topic, words in enumerate(topic_words)
    for word, probability in words
]
word_table = pd.DataFrame(
    word_rows, columns=["topic_id", "label", "word", "probability"]
)

if result_view == "Overview":
    st.header("Corpus overview")
    completed_preset = st.session_state.get("lda_run_preset")
    st.markdown(
        f"{CORPUS_NAME} · **{completed_preset}**" if completed_preset else CORPUS_NAME
    )
    works = metadata_df[["author", "title"]].drop_duplicates().shape[0]
    st.markdown(
        f"**{works:,} works** · **{len(docs):,} passages** · **{model.num_topics:,} topics**"
    )

    st.subheader("Topics")
    topic_summary = pd.DataFrame(
        {
            "Topic": range(model.num_topics),
            "Label": [labels.get(topic, "") for topic in range(model.num_topics)],
            "Top words": top_words,
            "Mean topic share": probabilities.loc[known].mean().to_numpy(),
        }
    )
    st.dataframe(
        topic_summary,
        hide_index=True,
        column_config={
            "Mean topic share": st.column_config.NumberColumn(format="percent")
        },
    )
    st.markdown(
        "Each passage with vocabulary matches contributes equally to the mean topic shares."
    )

    st.subheader("Explore a topic")
    topic_id = st.selectbox(
        "Select topic",
        range(model.num_topics),
        key=topic_key,
        format_func=lambda topic: topic_names[topic],
    )
    st.dataframe(
        word_table.loc[word_table.topic_id == topic_id],
        hide_index=True,
        column_order=["word", "probability"],
        column_config={
            "word": "Topic word",
            "probability": st.column_config.NumberColumn(
                "Word probability", format="percent"
            ),
        },
    )
    with st.form("topic_label"):
        label = st.text_input(
            "Topic label",
            max_chars=MAX_LABEL_CHARS,
            value=labels.get(topic_id, ""),
            key=f"label_{analysis_key}_{st.session_state['lda_label_revision']}_{topic_id}",
        )
        if st.form_submit_button("Save label"):
            labels[topic_id] = label.strip()
            st.rerun()
    st.subheader("Representative passages")
    count = st.number_input(
        "Number of representative passages", min_value=1, max_value=20, value=5
    )
    ranking = probabilities.loc[known].iloc[:, topic_id].nlargest(int(count))
    for row, probability in ranking.items():
        document = metadata_df.loc[row]
        st.markdown(
            f"**{document['author']} — {document['title']} — passage {document['docid']} ({probability:.1%})**"
        )
        passage_text("".join(original_docs[int(document["docid"])]), "ja")

    st.stop()

st.header("Explore")
author_topics = (
    probabilities.loc[known].groupby(metadata_df.loc[known, "author"]).mean()
)
genre_topics = probabilities.loc[known].groupby(metadata_df.loc[known, "genre"]).mean()

st.subheader("Author and genre topic distributions")
author_tab, genre_tab = st.tabs(["Authors", "Genres"])
with author_tab:
    st.plotly_chart(create_dtm_heatmap(author_topics))
with genre_tab:
    st.caption(
        "Mean topic probabilities across chunks with vocabulary matches; each chunk has equal weight."
    )
    st.plotly_chart(create_dtm_heatmap(genre_topics))

st.subheader("Downloads")
document_table = pd.concat([metadata_df, probabilities], axis=1)
document_table["vocabulary_tokens"] = [sum(count for _, count in bow) for bow in corpus]
label_table = pd.DataFrame(
    {
        "topic_id": range(model.num_topics),
        "label": [labels.get(topic, "") for topic in range(model.num_topics)],
    }
)
exports = {}
for name, table, include_index in [
    ("Topic words", word_table, False),
    ("Document topics", document_table, False),
    ("Author topics", author_topics, True),
    ("Genre topics", genre_topics, True),
    ("Topic labels", label_table, False),
]:
    data = csv_bytes(table, index=include_index)
    exports[name.lower().replace(" ", "-")] = data
    st.download_button(
        f"Download {name.lower()}",
        data,
        file_name=f"lda-{name.lower().replace(' ', '-')}.csv",
        mime="text/csv",
        on_click="ignore",
    )

publish_button("gensim", exports["topic-words"], exports)

with st.expander("Topic similarity"):
    from sklearn.metrics.pairwise import cosine_similarity

    st.caption("Cosine similarity between topic-word distributions.")
    st.plotly_chart(
        px.imshow(
            cosine_similarity(model.get_topics()),
            x=topic_names,
            y=topic_names,
            zmin=0,
            zmax=1,
            aspect="auto",
        )
    )


def embed_visualization(markup: str, title: str, height: int) -> None:
    content = (
        f"<title>{escape(title)}</title>{markup}"
        "<script>if (window.frameElement) window.frameElement.title = document.title;</script>"
    )
    if hasattr(st, "iframe"):
        st.iframe(content, height=height)
    else:
        components.html(content, height=height, scrolling=True)


if st.toggle("Show PyLDAvis"):
    visualization = pyldavis_html(analysis_key, model, corpus, dictionary)
    st.download_button(
        "Download interactive PyLDAvis",
        visualization,
        file_name="lda-visualization.html",
        mime="text/html",
        on_click="ignore",
    )
    embed_visualization(visualization, "PyLDAvis topic map and term relevance", 875)

st.subheader("文章の可視化")
author = st.selectbox("著者", sorted(metadata_df.author.unique()))
works = metadata_df.loc[metadata_df.author == author, "title"].unique()
work = st.selectbox("作品", sorted(works))
work_docids = metadata_df.loc[
    (metadata_df.author == author) & (metadata_df.title == work), "docid"
].tolist()
doc_id = st.selectbox("作品チャンク", work_docids)
colorized_passage = colorize_topics(
    doc_id, dictionary, model, corpus, docs, original_docs, metadata_df.label.tolist()
)
embed_visualization(
    f'<div lang="ja">{colorized_passage}</div>',
    "Topic annotations for the selected passage",
    500,
)
with st.expander("Document statistics"):
    st.markdown(
        f"**{metadata_df.author.nunique():,} authors** · **{metadata_df.genre.nunique():,} genres**"
    )
    st.plotly_chart(
        px.box(
            metadata_df,
            x="author",
            y="length",
            points="all",
            hover_data=["label", "docid"],
        )
    )
    st.plotly_chart(
        px.box(metadata_df, x="genre", y="length", hover_data=["label", "docid"])
    )
with st.expander("Run settings"):
    st.json(st.session_state.get("lda_run_settings", {}))


def show_inference(text, name):
    preprocessing = st.session_state["lda_preprocessing"].copy()
    dictionary_name = preprocessing.pop("dictionary")
    tagger = get_tagger(dictionary_name)
    processed, surfaces, bow = infer_text(text, tagger, dictionary, **preprocessing)
    if not bow:
        st.warning(
            "No vocabulary matches were found. Try a longer text related to this corpus."
        )
        return
    inferred = model.get_document_topics(bow, minimum_probability=0)
    inferred_table = pd.DataFrame(
        [(topic_names[topic], probability) for topic, probability in inferred],
        columns=["Topic", "Probability"],
    ).sort_values("Probability", ascending=False)
    st.dataframe(inferred_table, hide_index=True)
    embed_visualization(
        colorize_topics(0, dictionary, model, [bow], [processed], [surfaces], [name]),
        "Topic annotations for the analyzed text",
        500,
    )


st.subheader("入力テキストのトピック推定")
with st.form("lda_inference"):
    query = st.text_area(
        "Text to infer topics",
        max_chars=MAX_TEXT_CHARS,
        value="昔あるところに、美しい一人娘をお持ちの王さまとお妃さまがおりました。",
    )
    infer = st.form_submit_button("Infer topics")
if infer:
    try:
        show_inference(query, "Input text")
    except ValueError as exc:
        st.error(str(exc))

st.subheader("テキストファイルのトピック推定")
upload = st.file_uploader("UTF-8 text file", type=["txt"])
if upload is not None:
    try:
        validate_upload(upload.getvalue())
        show_inference(upload.getvalue().decode("utf-8"), upload.name)
    except UnicodeDecodeError:
        st.error("The file must be UTF-8 encoded text.")
    except ValueError as exc:
        st.error(str(exc))
