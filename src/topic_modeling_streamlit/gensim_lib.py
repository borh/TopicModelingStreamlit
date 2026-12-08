import logging
import os
import tempfile
from colorsys import hsv_to_rgb, rgb_to_hsv
from html import escape
from operator import itemgetter
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import pyLDAvis
import streamlit as st
from fugashi import Tagger
from IPython.display import HTML, display
from pyLDAvis import gensim_models
from safetensors import SafetensorError
from safetensors.numpy import load_file, save_file

from topic_modeling_streamlit.cache_locks import device_compute_lock, model_cache_lock
from topic_modeling_streamlit.security import (
    MAX_DOCUMENTS,
    MAX_LABEL_CHARS,
    check_cache_capacity,
    require_compute_access,
    validate_text,
    validate_upload,
)

logging.basicConfig(
    format="%(asctime)s : %(levelname)s : %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)


# # @st.cache_resource
# # _pickle.PicklingError: Can't pickle <function japanese_tokenizer at 0x7fc725705b20>: it's not the same object as __main__.japanese_tokenizer
# # MeCab is not picklable:
# # https://github.com/polm/fugashi/issues/54
# def get_tagger(flags="-r ./65_novel/dicrc -d ./65_novel/"):
#     tagger = GenericTagger(flags)
#     return tagger
#
#
# def get_lemma(token):
#     if len(token.feature) > 6:
#         return token.feature[7]
#     else:  # 未知語
#         return token.surface
#
#
# def tokenize(text, tagger, lemma=False, remove_proper_nouns=False):
#     tokens = []
#     for token in tagger(text):
#         if remove_proper_nouns and token.feature[1] == "固有名詞":
#             tokens.append("")
#             continue
#         if token == "<EOS>":
#             continue
#
#         tokens.append(get_lemma(token) if lemma else token.surface)
#     return tokens
#
#
@st.cache_data(max_entries=5, ttl=3600)
def get_metadata():
    metadata_df = pl.read_csv(
        "Aozora-Bunko-Fiction-Selection-2022-05-30/groups.csv", separator="\t"
    )
    return metadata_df


MECAB_DICDIR_NOVEL = os.environ.get("MECAB_DICDIR_NOVEL")


@st.cache_resource
def get_tagger(dictionary="NOVEL"):
    directory = os.environ.get(f"MECAB_DICDIR_{dictionary}")
    if not directory:
        raise ValueError(f"MECAB_DICDIR_{dictionary} is not configured.")
    flags = f"-d {directory} -r {directory}/dicrc"
    return Tagger(flags)


def get_lemma(token):
    return token.feature.lemma or token.surface  # 未知語


def tokenize(text, tagger, lemma=False, remove_proper_nouns=False, pos_filter=()):
    tokens = []
    for token in tagger(text):
        if (remove_proper_nouns and token.feature.pos2 == "固有名詞") or (
            getattr(token.feature, "pos1", "") in pos_filter
        ):
            tokens.append("")
            continue
        if token == "<EOS>":
            continue

        tokens.append(get_lemma(token) if lemma else token.surface)
    return tokens


def infer_text(
    text, tagger, dictionary, lemma=True, remove_proper_nouns=True, pos_filter=()
):
    validate_text(text)
    with device_compute_lock("cpu"):
        processed = tokenize(text, tagger, lemma, remove_proper_nouns, pos_filter)
        surfaces = tokenize(text, tagger)
    return processed, surfaces, dictionary.doc2bow(processed)


def chunk_tokens(
    file, tagger, metadata, lemma=False, remove_proper_nouns=False, chunk_size=2000
):
    """
    文章を約2,000形態素のチャンクに分割する。
    分割方法として，文を2つのチャンクに区分されないように，まとまった文をのみチャンクに割り当てる。
    そのため，それぞれのチャンクは2,000形態素以上になる。
    """

    with open(file, encoding="utf-8") as f:
        filename = Path(file).stem

        text = f.read()
        text = text.replace("。", "。\n")
        text = text.replace("\n\n", "\n")
        sentences = text.splitlines()

        labels: list[str] = []
        authors: list[str] = []
        chunks: list[list[str]] = [[]]

        author = (
            metadata.filter(pl.col("filename") == Path(file).name)
            .select(pl.col("author_ja"))
            .head(1)[0]
        )

        current_chunk = 0
        for sentence in sentences:
            tokens = tokenize(
                sentence, tagger, lemma=lemma, remove_proper_nouns=remove_proper_nouns
            )
            chunks[current_chunk].extend(tokens)
            if len(chunks[current_chunk]) >= chunk_size:
                labels.append(filename + "_" + str(current_chunk))
                # authors.append(
                #     metadata.query(f'filename == "{Path(file).name}"')
                #     .iloc[0, :]
                #     .author_ja
                # )
                authors.append(author)
                current_chunk += 1
                chunks.append([])
        if len(chunks[-1]) < chunk_size:
            chunks.pop()
        return labels, authors, chunks


@st.cache_data(max_entries=5, ttl=3600)
def create_chunked_data(_all_metadata, chunksize=2000, tagger=None):
    if tagger is None:
        tagger = get_tagger()
    labels = []
    filenames = []
    authors = []
    docs = []
    original_docs = []

    for file in Path("./Aozora-Bunko-Fiction-Selection-2022-05-30/Plain/").glob(
        "*.txt"
    ):
        chunk_labels, chunk_authors, chunks = chunk_tokens(
            file,
            tagger,
            _all_metadata,
            lemma=True,
            remove_proper_nouns=True,
            chunk_size=chunksize,
        )

        labels.extend(chunk_labels)
        filenames.extend([file.name for _ in range(len(chunk_labels))])
        authors.extend(chunk_authors)
        docs.extend(chunks)

        _, _, original_chunks = chunk_tokens(
            file, tagger, _all_metadata, lemma=False, chunk_size=chunksize
        )
        original_docs.extend(original_chunks)
    metadata = pl.DataFrame(
        {
            "author": authors,
            "label": labels,
            "filename": filenames,
            "length": [len(d) for d in docs],
            "docid": range(len(docs)),
        }
    )
    metadata = _all_metadata.select(
        pl.col("filename", "genre", "year"),
        pl.col("author_ja").alias("author"),
        pl.col("title_ja").alias("title"),
    ).join(
        metadata.select(pl.col("filename", "label", "docid", "length")), on="filename"
    )

    return metadata, docs, original_docs


# avg_topic_coherence = sum([t[1] for t in top_topics]) / num_topics
# print('Average topic coherence: %.4f.' % avg_topic_coherence)
#
# from pprint import pprint
# pprint(top_topics[:2])
# pyLDAvis.disable_notebook()


# @st.cache_resource
@st.cache_data(max_entries=5, ttl=3600, show_spinner=True)
def pyldavis_html(cache_key, _model, corpus, _dictionary) -> str:
    _ = cache_key
    data = gensim_models.prepare(
        _model,
        corpus,
        _dictionary,
        start_index=0,
        sort_topics=False,
        mds="mmds",
        n_jobs=1,
    )
    controls = """
    <style>
    @media (max-width: 1225px) {
        #lda_view { overflow-x: auto; }
        #lda_view > svg { display: block; }
        #lda_view-top {
            position: sticky;
            left: 0;
            width: 100% !important;
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }
        #lda_view-top > div {
            box-sizing: border-box;
            max-width: 100%;
            height: auto !important;
            margin-right: 0 !important;
        }
        #lda_view-lambdaInput {
            display: flex !important;
            flex-direction: column;
            gap: 4px;
        }
        #lda_view-lambdaZero {
            height: auto !important;
            padding: 0 !important;
        }
        #lda_view-sliderdiv {
            box-sizing: border-box;
            max-width: 100%;
            height: auto !important;
            float: none !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        #lda_view-lambda, #lda_view-sliderdiv svg { max-width: 100%; }
        #lda_view-lamlabel { margin: 0 !important; }
        #lda_view-top button { min-height: 28px; margin-block: 3px; }
    }
    </style>
    """
    return controls + pyLDAvis.prepared_data_to_html(data, visid="lda_view")


@st.cache_data(max_entries=5, ttl=3600)
def create_topic_df(_model):
    ttm = pd.DataFrame(
        _model.get_topics(),
        columns=_model.id2word.values(),
        index=[f"{i}" for i in range(_model.num_topics)],
    )
    return ttm


def topic2dense(topic_probs, num_topics):
    d = {topic: prob for topic, prob in topic_probs}
    return [d.get(i, 0.0) for i in range(num_topics)]


@st.cache_data(max_entries=5, ttl=3600)
def create_dtm(cache_key, _model, num_topics, corpus, authors, collapsed=True):
    _ = cache_key
    dt = [
        topic2dense(
            _model.get_document_topics(d, minimum_probability=0), _model.num_topics
        )
        for d in corpus
    ]
    dtm = pd.DataFrame(dt, columns=range(_model.num_topics), index=authors)
    if collapsed:
        return dtm.groupby(level=0).mean()
    else:
        return dtm


def create_dtm_heatmap(dtm):
    return px.imshow(dtm, text_auto=".2f", aspect="auto")


def complementary(hex):
    """returns RGB components of complementary color"""
    r, g, b = mcolors.to_rgb(hex)
    hsv = rgb_to_hsv(r, g, b)
    return mcolors.to_hex(
        hsv_to_rgb((hsv[0] + 0.5) % 1, (hsv[1] - 0.5) % 1, (hsv[2] - 0.5) % 1)
    )


# def invert_color(hex):
#     rgb = mcolors.to_rgb(hex)
#     inverted_rgb = (1 - rgb[0], 1 - rgb[1], 1 - rgb[2])
#     return mcolors.to_hex(inverted_rgb)


def generate_topic_colormap(n):
    colormaps = ["tab20b", "tab20c", "tab10", "Set3", "Paired"]
    colors: list[str] = []

    while len(colors) < n:
        for cmap_name in colormaps:
            cmap = plt.get_cmap(cmap_name)
            num_colors = cmap.N
            colors += [
                mcolors.rgb2hex(cmap(1.0 * i / num_colors)) for i in range(num_colors)
            ]
            if len(colors) >= n:
                break

    colors = colors[:n]

    # Add complementary colors if more than base colors are needed
    full_colors = [[color, None] for color in colors]
    if n > len(full_colors):
        full_colors += [
            [color, complementary(color)] for color in colors[: n - len(full_colors)]
        ]

    return full_colors[:n]


def colorize(s, fg, topicid=None, border=None):
    border = f"border:1px solid {border};" if border else ""
    token = (
        f"<ruby>{escape(str(s))}<rp>(</rp><rt>{topicid}</rt><rp>)</rp></ruby>"
        if topicid is not None
        else escape(str(s))
    )
    return f"<span style='color:{fg};background-color:white;{border}'>{token}</span>"


def show_topic_colors(model, num_topics):
    topic2color = generate_topic_colormap(num_topics)
    for topic, terms in model.show_topics(num_topics):
        c = topic2color[topic]
        display(
            HTML(colorize(str(topic) + ": " + terms, c[0], topicid=topic, border=c[1]))
        )


def colorize_topics(
    docid, dictionary, model, corpus, docs, original_docs, labels, assigned_only=True
):
    """
    docidに対応する文章の単語別トピック配属情報を色で表示する。トピックIDはルビで記述する。
    トピックは多い場合は，1文章のみに限定し，その文のトピックのみに色を配分することによって
    見やすくなるかもしれない。
    """
    topic2color = generate_topic_colormap(model.num_topics)
    sample = corpus[docid]
    inferred_topics = sorted(model[sample], key=itemgetter(1), reverse=True)
    inferred_topic_ids = {topic_id for topic_id, _ in inferred_topics}
    o = "<div style='background-color:white;'>"
    o += f"<p>{escape(str(labels[docid]))}: {inferred_topics}</p>"
    for position, token in enumerate(docs[docid]):
        if token in dictionary.token2id:
            top_token_topics = sorted(
                model.get_term_topics(
                    dictionary.token2id[token], minimum_probability=0.0
                ),
                key=itemgetter(1),
                reverse=True,
            )
            # collect the list of candidate topics for this token
            top_token_topics_list: list[int] = [
                topic_id for topic_id, _prob in top_token_topics
            ]
            if assigned_only:
                filtered_topics = [
                    topic_id
                    for topic_id in top_token_topics_list
                    if topic_id in inferred_topic_ids
                ]
                if filtered_topics:
                    top_token_topic = filtered_topics[0]
                    color = topic2color[top_token_topic]
                else:
                    top_token_topic = None
                    color = ["black", "white"]
            else:
                # unfiltered: just pick the topmost topic
                top_token_topic = top_token_topics_list[0]
                color = topic2color[top_token_topic]
        else:
            top_token_topic = None  # No assigned topics as OOV
            color = ["black", "white"]
        o += colorize(
            original_docs[docid][position], color[0], top_token_topic, color[1]
        )
    return o + "</div>"


def load_or_train_lda(cache_key, docs, **settings):
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel

    require_compute_access()
    if len(docs) > MAX_DOCUMENTS:
        raise ValueError(
            f"Use larger chunks or fewer chunks per work (maximum {MAX_DOCUMENTS:,} documents)."
        )
    for name, maximum in {
        "num_topics": 200,
        "iterations": 2000,
        "passes": 20,
        "chunksize": 4000,
    }.items():
        if name in settings and not 1 <= settings[name] <= maximum:
            raise ValueError(f"{name} must be between 1 and {maximum}.")
    directory = Path("cache/lda")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{cache_key}.safetensors"
    min_df = settings.pop("min_df")
    max_df = settings.pop("max_df")
    with model_cache_lock(path.with_suffix(".lock")):
        dictionary = Dictionary([[token for token in doc if token] for doc in docs])
        dictionary.filter_extremes(no_below=min_df, no_above=max_df)
        if not dictionary:
            raise ValueError(
                "No vocabulary remains. Lower min document frequency or raise max document frequency."
            )
        corpus = [dictionary.doc2bow(doc) for doc in docs]
        model_settings = dict(
            id2word=dictionary, alpha="auto", eta="auto", eval_every=None, **settings
        )
        if path.exists():
            try:
                snapshot = load_file(path)
                model = LdaModel(**model_settings)
                model.eta = model.eta.copy()
                for name, target in (
                    ("alpha", model.alpha),
                    ("eta", model.eta),
                    ("state_eta", model.state.eta),
                    ("sstats", model.state.sstats),
                ):
                    stored = snapshot[name]
                    if stored.shape != target.shape or stored.dtype != target.dtype:
                        raise ValueError(f"Invalid cached LDA array: {name}")
                    target[:] = stored
                model.state.numdocs, model.num_updates = map(int, snapshot["counts"])
                position, has_gauss = map(int, snapshot["random_position"])
                keys = snapshot["random_keys"]
                if (
                    keys.shape != (624,)
                    or keys.dtype != np.uint32
                    or not 0 <= position <= 624
                    or has_gauss not in (0, 1)
                ):
                    raise ValueError("Invalid cached LDA random state.")
                model.random_state.set_state(
                    (
                        "MT19937",
                        keys,
                        position,
                        has_gauss,
                        float(snapshot["random_gaussian"].item()),
                    )
                )
                model.sync_state()
                return model, dictionary, corpus
            except (OSError, SafetensorError, KeyError, TypeError, ValueError) as exc:
                logger.warning("Rebuilding unreadable LDA cache %s: %s", path, exc)
        check_cache_capacity()
        with device_compute_lock("cpu"):
            model = LdaModel(corpus=corpus, **model_settings)
        _, keys, position, has_gauss, cached_gaussian = model.random_state.get_state()
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
                temporary = Path(file.name)
            save_file(
                {
                    "alpha": model.alpha,
                    "eta": model.eta,
                    "state_eta": model.state.eta,
                    "sstats": model.state.sstats,
                    "counts": np.array([model.state.numdocs, model.num_updates]),
                    "random_keys": keys,
                    "random_position": np.array([position, has_gauss]),
                    "random_gaussian": np.array(cached_gaussian),
                },
                temporary,
            )
            check_cache_capacity()
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return model, dictionary, corpus


def parse_topic_labels(data, num_topics):
    from io import BytesIO

    validate_upload(data)
    table = pd.read_csv(BytesIO(data), keep_default_na=False)
    if list(table.columns) != ["topic_id", "label"]:
        raise ValueError("Expected CSV columns: topic_id,label.")
    ids = pd.to_numeric(table.topic_id, errors="coerce")
    if (
        ids.isna().any()
        or (ids % 1 != 0).any()
        or ids.duplicated().any()
        or not ids.between(0, num_topics - 1).all()
    ):
        raise ValueError(
            "Topic IDs must be unique integers within this model's topic range."
        )
    for label in table.label:
        validate_text(str(label), MAX_LABEL_CHARS)
    return {int(topic): str(label).strip() for topic, label in zip(ids, table.label)}
