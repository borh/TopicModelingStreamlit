import collections
import logging
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import altair as alt
import litellm.exceptions
import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st
import torch
import xxhash
from bertopic import BERTopic
from plotly.graph_objs._figure import Figure  # type: ignore[import-not-found]
from streamlit.delta_generator import DeltaGenerator
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_delay,
    wait_exponential,
)

from topic_modeling_streamlit.course_ui import course_run_button, passage_text
from topic_modeling_streamlit.data_lib import create_corpus_core
from topic_modeling_streamlit.nlp_utils import (
    UD_POS_TAGS,
    LanguageProcessor,
    apply_first_aspect_labels_core,
    ensure_aspect_core,
    get_default_prompt,
    get_embedding_model_options,
    llm_topic_suggestion,
    load_and_persist_model,
    tokenizer_revision,
    topic_info_with_custom_names,
)
from topic_modeling_streamlit.plotting import (
    chunksizes_by_author_plot,
    visualize_documents_altair,
)
from topic_modeling_streamlit.presets import (
    COURSE_PRESET,
    LLM_REPRESENTATION_OPTIONS,
    NON_LLM_REPRESENTATION_OPTIONS,
    PRESETS,
)
from topic_modeling_streamlit.public_analyses import public_view, publish_button
from topic_modeling_streamlit.security import (
    MAX_LABEL_CHARS,
    MAX_PROMPT_CHARS,
    MAX_TEXT_CHARS,
    csv_bytes,
    require_compute_access,
    validate_text,
    validate_upload,
)
from topic_modeling_streamlit.soranoha import SORANOHA_DIR, load_soranoha_corpus
from topic_modeling_streamlit.streamlit_caches import find_topics as find_topics_cached
from topic_modeling_streamlit.streamlit_caches import (
    topics_per_class,
    visualize_text,
)
from topic_modeling_streamlit.utils import (
    apply_ui_options,
    build_device_choices,
    get_metadata_df,
    sample_representative_indices,
    strip_topic_prefix,
    validate_chunking_settings,
)

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


@retry(
    retry=retry_if_exception_type(litellm.exceptions.RateLimitError),
    wait=wait_exponential(multiplier=1, min=1, max=30),  # 1s → 2s → … → 30s
    stop=stop_after_delay(60),  # bail out after 60 s
)
def _retry_extract_topics(rep, model, docs_df, c_tf_idf, topics):
    """
    Wrap rep.extract_topics so that litellm RateLimitErrors back off + retry.
    """
    return rep.extract_topics(model, docs_df, c_tf_idf, topics)


@st.cache_data(max_entries=5, ttl=3600, show_spinner=False)
def cached_llm_topic_suggestion(
    cache_key: str,
    aspect: str,
    prompt: str,
    topic_id: int,
    _model: BERTopic,
    reps_docs: list[str],
    device: str,
) -> str:
    _ = cache_key
    require_compute_access()
    validate_text(prompt, MAX_PROMPT_CHARS)
    return llm_topic_suggestion(aspect, prompt, topic_id, _model, reps_docs, device)


def apply_selected_preset() -> None:
    preset_name = st.session_state.get("preset_selector")
    if preset_name in PRESETS:
        st.session_state.update(PRESETS[preset_name])


def start_course_run() -> None:
    st.session_state.update(
        PRESETS[COURSE_PRESET],
        preset_selector=COURSE_PRESET,
        nr_label_words_option=3,
        prompt_option=get_default_prompt("Japanese"),
        device_option=build_device_choices()[0],
    )


def corpus_name(language: str) -> str:
    if language == "English":
        return "Standard Ebooks fiction selection"
    return (
        "Soranoha fiction selection"
        if SORANOHA_DIR.exists()
        else "Aozora Bunko fiction selection"
    )


st.set_page_config(layout="wide", initial_sidebar_state="collapsed")
public_view("bertopic")


st.title("BERTopic Playground")
course_run = course_run_button(start_course_run)
st.write("DH B 授業9 / Class 9 · Soranoha fiction selection")

st.sidebar.header("Advanced settings")

draft_language = st.session_state.get("language_option", "Japanese")
previous_language = st.session_state.get("draft_language")
if previous_language and previous_language != draft_language and not course_run:
    st.session_state["preset_selector"] = "None"
    previous_prompt = get_default_prompt(previous_language)
    if st.session_state.get("prompt_option") == previous_prompt:
        st.session_state["prompt_option"] = get_default_prompt(draft_language)
    st.session_state["tokenizer_pos_filter_option"] = []
st.session_state["draft_language"] = draft_language
embedding_choices = get_embedding_model_options(draft_language)
if st.session_state.get("embedding_model_option") not in embedding_choices:
    st.session_state["embedding_model_option"] = embedding_choices[0]
draft_tokenizer = st.session_state.get("tokenizer_dictionary_option", "")
if draft_language == "English" and draft_tokenizer not in {
    "spaCy/en_core_web_sm",
    "spaCy/en_core_web_trf",
}:
    st.session_state["tokenizer_dictionary_option"] = "spaCy/en_core_web_sm"
elif draft_language == "Japanese" and draft_tokenizer.startswith("spaCy/en_"):
    st.session_state["tokenizer_dictionary_option"] = "MeCab/近現代口語小説UniDic"

st.sidebar.radio(
    "Language",
    ("Japanese", "English"),
    index=0,
    horizontal=True,
    key="language_option",
)

with st.sidebar:
    lang_presets = [
        name
        for name, cfg in PRESETS.items()
        if cfg.get("language_option") == draft_language
    ]
    preset_name = st.selectbox(
        "Load recommended options",
        options=["None"] + lang_presets,
        index=0,
        key="preset_selector",
        help="Selecting a preset fills the sidebar options. Click Compute! to run.",
        on_change=apply_selected_preset,
    )
    if preset_name != "None":
        st.write("Review the settings, then press **Compute!** to run.")


def apply_first_aspect_labels(topic_model: BERTopic, options: dict) -> None:
    representation = options["applied_representation_model"]
    if not representation:
        topic_model.custom_labels_ = None
        return
    first_aspect = representation[0]
    nr_words = (
        1 if first_aspect in LLM_REPRESENTATION_OPTIONS else options["nr_label_words"]
    )
    apply_first_aspect_labels_core(
        topic_model,
        first_aspect,
        nr_words,
        options["applied_prompt"],
        options["device"],
    )


def ensure_aspect(
    topic_model: BERTopic, aspect: str, docs: list[str], options: dict
) -> None:
    """
    Delegate aspect computation to core function.
    """

    # Cheap short‑circuit for LLM aspects: if we already have entries for all non‑outlier topics, skip
    if aspect in LLM_REPRESENTATION_OPTIONS:
        info = topic_model.get_topic_info().reset_index(drop=True)
        tids = [int(t) for t in info["Topic"].tolist() if int(t) != -1]
        amap = topic_model.topic_aspects_.get(aspect, {})
        if amap and all(t in amap and amap[t] for t in tids):
            return
    ensure_aspect_core(
        topic_model,
        aspect,
        options["applied_prompt"],
        options["language"],
        docs,
        options["device"],
    )
    return


def rep_settings_fragment() -> None:
    """
    Render representation and prompt controls without callbacks.
    Values are applied when the main 'Compute!' form is submitted.
    """
    lang = st.session_state.get("language_option", "Japanese")
    opts = NON_LLM_REPRESENTATION_OPTIONS + LLM_REPRESENTATION_OPTIONS
    # Multiselect for representation set. Do not mutate applied_* here.
    # Seed the form key on first load so the UI shows a sensible default
    st.session_state.setdefault("representation_model_option", ["KeyBERTInspired"])
    st.multiselect(
        "Topic representation",
        opts,
        key="representation_model_option",
        help="Select one or more methods to generate topic labels/representations.",
    )
    # Prompt editor (collapsible), no side effects; value stored in prompt_option
    default_prompt = get_default_prompt(lang)
    st.session_state.setdefault("prompt_option", default_prompt)
    with st.expander("Prompt", expanded=False):
        st.text_area(
            "Prompt",
            max_chars=MAX_PROMPT_CHARS,
            key="prompt_option",
            label_visibility="collapsed",
            help="Custom prompt for topic labeling. Use [DOCUMENTS] and [KEYWORDS] as placeholders.",
        )


def create_settings_form() -> DeltaGenerator:
    """Create the settings form in the sidebar, with clearer section grouping."""
    # fall back to Japanese if this hasn’t been initialized yet
    lang = st.session_state.get("language_option", "Japanese")

    settings = st.sidebar.form("settings")

    with settings:
        st.markdown("### Topic Model Settings")
        settings.selectbox(
            "Embedding model",
            embedding_choices,
            key="embedding_model_option",
            help="""Choose the sentence-embedding model used to vectorize your documents.
    
**Key considerations:**
- Models trained on target language data (e.g., Japanese models for Japanese text) typically perform better
- Larger models generally produce better embeddings but require more compute/memory
- Multilingual models offer versatility but may sacrifice some language-specific performance
- JMTEB/MTEB leaderboard scores can guide selection but real-world performance varies by domain

The embedding model transforms each document into a dense vector representation that captures semantic meaning.""",
        )
        # Topic representation controls live inside the form; applied on Compute!
        st.markdown("#### Topic representation")
        rep_settings_fragment()

        # Resume the form for the rest of the settings
        # Number of words to use in each topic label (non-LLM representations only)
        settings.number_input(
            "Label word count",
            min_value=1,
            max_value=10,
            value=None if "nr_label_words_option" in st.session_state else 3,
            key="nr_label_words_option",
            help="Number of words for each generated topic label (non-LLM reps). LLM-based labels always use 1 word.",
        )

        # If any "/" model was chosen, allow a custom prompt
        settings.number_input(
            "Reduce to n topics (0 = auto)",
            min_value=0,
            max_value=200,
            step=1,
            key="nr_topics_option",
            help="""Fix the number of topics (0 = let BERTopic decide automatically).

**Topic reduction strategies:**
- **0 (auto)**: Uses HDBSCAN's natural cluster detection - recommended for exploratory analysis
- **Fixed number**: Forces model to merge similar topics until target is reached
- Topics are merged based on c-TF-IDF similarity, preserving the most distinctive topics
- Reduction happens after initial clustering, so setting this too low may merge meaningful distinctions""",
        )
        settings.number_input(
            "Minimum cluster size (HDBSCAN)",
            min_value=2,
            max_value=1000,
            value=None if "min_cluster_size_option" in st.session_state else 10,
            step=1,
            key="min_cluster_size_option",
            help="""Smallest group of documents that HDBSCAN keeps as a topic (BERTopic's `min_topic_size`, default 10).

- **Smaller values**: more, smaller topics
- **Larger values**: fewer, larger topics and usually more documents in the outlier topic -1""",
        )
        settings.number_input(
            "UMAP random seed",
            min_value=0,
            max_value=2**31 - 1,
            value=None if "umap_random_state_option" in st.session_state else 1,
            step=1,
            key="umap_random_state_option",
            help="""Seed for the UMAP reduction (15 neighbours, 5 dimensions) that HDBSCAN clusters.

The same seed and settings give the same topics. Change only the seed to see how much the topics vary between runs.""",
        )
        device_choices = build_device_choices()
        settings.radio(
            "Hardware",
            device_choices,
            key="device_option",
            help="Select compute device: CPU (universal), CUDA (NVIDIA GPUs), or MPS (Apple Silicon M-series).",
        )

        st.divider()

        st.markdown("### Tokenizer Settings")
        if lang == "Japanese":
            tokenizer_dictionary_options = {
                "MeCab": ["近現代口語小説UniDic", "UniDic-CWJ", "UniDic-CSJ"],
                "Sudachi": [
                    "SudachiDict-full/A",
                    "SudachiDict-full/B",
                    "SudachiDict-full/C",
                ],
                "spaCy": ["ja_core_news_sm"],
                "Juman++": ["Jumandict"],
                "lingrep": ["UniDic-CWJ-vibrato"],
            }
        else:
            tokenizer_dictionary_options = {
                "spaCy": ["en_core_web_sm", "en_core_web_trf"],
            }
        settings.selectbox(
            "Tokenizer / Dictionary",
            [
                f"{tokenizer}/{dictionary}"
                for tokenizer, dictionaries in tokenizer_dictionary_options.items()
                for dictionary in dictionaries
            ],
            key="tokenizer_dictionary_option",
            help="""Choose tokenizer engine and dictionary for text segmentation.

**Japanese tokenizers:**
- **MeCab + UniDic**: Excellent for modern/contemporary texts, especially fiction
- **Sudachi**: Highly customizable with A/B/C split modes for different granularities (A is euqivalent to Short Unit Words, and C similar to Long Unit Words in UniDic)
- **spaCy**: Mostly equivalent with Sudachi, but using a smaller dictionary
- **Juman++**: Different POS hierarchy and token sizes ("である" is one token)
- **lingrep**: UniDic-CWJ through Vibrato, with Universal Dependencies POS tags (NOUN, VERB, AUX…), as in the DH B course data

**Dictionary selection impacts:**
- Vocabulary coverage (OOV handling)
- Morphological analysis accuracy
- Domain-specific terminology recognition""",
        )
        settings.multiselect(
            "Token features",
            ["orth", "lemma", "pos1"],
            default=None
            if "tokenizer_features_option" in st.session_state
            else ["orth"],
            key="tokenizer_features_option",
            help="""Which attributes to extract per token.

**Feature types:**
- **orth**: Surface form (exact text as it appears)
- **lemma**: Dictionary/base form (e.g., 食べた → 食べる)
- **pos1**: Part-of-speech tag (noun, verb, etc.)

**Combinations:**
- Multiple features are concatenated with '/' (e.g., "食べる/動詞")
- Lemmatization helps group inflected forms but may lose nuance
- POS tags can help distinguish homographs but increase vocabulary size""",
        )
        # Decide which POS tags can be removed
        if lang == "Japanese":
            dict_type = st.session_state.get(
                "tokenizer_dictionary_option", ""
            ).partition("/")[2]
            if st.session_state.get("tokenizer_dictionary_option", "").startswith(
                "lingrep/"
            ):
                pos_choices = UD_POS_TAGS
            elif dict_type == "Jumandict":
                # Juman++ specific tags
                pos_choices = [
                    "名詞",
                    "指示詞",
                    "動詞",
                    "形容詞",
                    "判定詞",
                    "助動詞",
                    "副詞",
                    "助詞",
                    "接続詞",
                    "連体詞",
                    "感動詞",
                    "接頭辞",
                    "接尾辞",
                    "特殊",
                    "未定義語",
                ]
            else:
                # Default Japanese POS tags
                pos_choices = [
                    "名詞",
                    "代名詞",
                    "形状詞",
                    "連体詞",
                    "副詞",
                    "接続詞",
                    "感動詞",
                    "動詞",
                    "形容詞",
                    "助動詞",
                    "助詞",
                    "接頭辞",
                    "接尾辞",
                    "記号",
                    "補助記号",
                    "空白",
                ]
        else:
            pos_choices = UD_POS_TAGS
        settings.multiselect(
            "Remove POS tags",
            pos_choices,
            default=None,
            key="tokenizer_pos_filter_option",
            help="""Exclude tokens matching these part-of-speech tags.

**Common filtering strategies:**

- Remove symbols (記号) and whitespace (空白) to reduce noise
- Remove particles (助詞) and auxiliary verbs (助動詞) for content-focused analysis
- Keep only nouns (名詞) and verbs (動詞) for topic modeling
- Filter affects both vocabulary size and topic interpretability

**Note**: Over-filtering may remove important contextual information.""",
        )
        # Ensure the session state key is initialized before creating the widget
        if "surface_filter_option" not in st.session_state:
            st.session_state["surface_filter_option"] = ""

        settings.text_input(
            "Filter tokens (regex)",
            max_chars=500,
            key="surface_filter_option",
            help="Enter a regex pattern; any token matching it will be excluded. Use `(a|b)` etc. to specify multiple patterns.\nIn order to strip all punctuation character tokens, you can try: `^[\\u3000-\\u303f\\uff00-\\uffef\\p{P}]+$`",
        )
        settings.select_slider(
            "N-gram range",
            options=range(1, 5),
            value=None if "ngram_range_option" in st.session_state else (1, 1),
            key="ngram_range_option",
            help="""Min and max n-gram length for feature extraction.

**N-gram considerations:**
- **(1,1)**: Unigrams only - captures individual words/tokens
- **(1,2)**: Unigrams + bigrams - captures common phrases
- **(2,2)**: Bigrams only - focuses on word pairs
- Higher n-grams capture longer phrases but exponentially increase vocabulary

**Trade-offs:**
- Larger n-grams better capture multi-word concepts (e.g., "machine learning")
- But increase sparsity and computational cost
- Japanese often benefits from bigrams due to compound words, but using the SudachiDict-full/C dictionary is often preferrable""",
        )
        settings.number_input(
            "Max document frequency",
            min_value=0.0,
            max_value=1.0,
            value=None if "max_df_option" in st.session_state else 0.9,
            step=0.05,
            key="max_df_option",
            help="Ignore tokens that appear in more than this fraction of topics. Topic words are computed from one joined document per topic, so 1.0 keeps every token.",
        )

        st.divider()

        st.markdown("### Corpus Settings")
        settings.number_input(
            "Chunk size (tokens)",
            min_value=10,
            max_value=8000,
            value=None if "chunksize_option" in st.session_state else 100,
            step=10,
            key="chunksize_option",
            help="""Number of tokens per text chunk.

**Chunking considerations:**
- **Small chunks (50-100)**: Better topic granularity, more documents for clustering
- **Large chunks (200-500)**: More context per document, fewer but richer documents
- **Very large (500+)**: Risk mixing multiple topics in one document

**Note**: The chunks size should not be greater than what the selected SentenceTransformer model can support. For many models, this used to be 512 (subword) tokens, but modern models often support up to 8k tokens.

**Domain-specific guidance:**
- Fiction/narrative: 100-200 tokens captures scene-level topics
- Academic/technical: 200-300 tokens preserves argument structure
- Social media/short texts: May not need chunking

Chunks respect sentence boundaries when possible.""",
        )
        settings.number_input(
            "Min chunk size (tokens)",
            min_value=1,
            value=None if "min_chunksize_option" in st.session_state else 20,
            max_value=8000,
            step=1,
            key="min_chunksize_option",
            help="Drop any chunk smaller than this number of tokens.",
        )
        settings.number_input(
            "Chunks per document (0 = all)",
            min_value=0,
            max_value=1000,
            value=None if "chunks_option" in st.session_state else 50,
            step=1,
            key="chunks_option",
            help="Limit how many chunks to extract per document (0 = take all).",
        )

    return settings


@st.cache_data(max_entries=5, ttl=3600, show_spinner=True, show_time=True)
def create_corpus(
    all_metadata: pl.DataFrame | None,
    language: str,
    chunksize: int,
    min_chunksize: int,
    chunks: int,
    tokenizer_type: str,
    dictionary_type: str,
    source_revision: tuple[tuple[str, int, int], ...],
    tokenizer_version: tuple[str, ...],
    text_dir: Path | None,
) -> tuple[list[str], pl.DataFrame]:
    """
    Cached wrapper around data_lib.create_corpus_core. Keeps Streamlit cache and UI intact.
    """

    return create_corpus_core(
        all_metadata,
        language,
        chunksize,
        min_chunksize,
        chunks,
        tokenizer_type,
        dictionary_type,
        tokenizer_factory=lambda **kw: LanguageProcessor(**kw),
        text_dir=text_dir,
    )


def build_analysis(options: dict) -> dict:
    require_compute_access()
    validate_chunking_settings(options["chunksize"], options["min_chunksize"])

    language = options["language"]
    corpus = corpus_name(language)
    if language == "Japanese" and SORANOHA_DIR.exists():
        all_metadata, corpus_identity = load_soranoha_corpus()
        text_dir = SORANOHA_DIR / "texts"
        release = all_metadata["release"][0]
    else:
        corpus_identity = None
        release = None
        if language == "Japanese":
            text_dir = Path("Aozora-Bunko-Fiction-Selection-2022-05-30/Plain")
        else:
            text_dir = Path("standard-ebooks-selection")
        if not text_dir.is_dir():
            raise ValueError(
                f"Missing {corpus} texts. Place the text files in {text_dir}."
            )
        all_metadata = get_metadata_df(language, ui_warn=True)
        if all_metadata is None and language == "Japanese":
            raise ValueError(f"Restore the {corpus} metadata before running again.")

    if not text_dir.is_dir():
        raise ValueError(f"Missing {corpus} texts. Place the text files in {text_dir}.")
    docs, metadata = create_corpus(
        all_metadata,
        language,
        options["chunksize"],
        options["min_chunksize"],
        options["chunks"],
        options["tokenizer_type"],
        options["dictionary_type"],
        tuple(
            (str(path), path.stat().st_size, path.stat().st_mtime_ns)
            for path in sorted(text_dir.glob("*.txt"))
        ),
        tokenizer_revision(options["tokenizer_type"], options["dictionary_type"]),
        text_dir if corpus_identity else None,
    )
    if not docs:
        raise ValueError("No passages were found. Check the corpus and chunk settings.")

    with st.spinner(
        "Fitting the topic model. When several people compute at once, runs take turns."
    ):
        path, model, embeddings, reduced_embeddings, topics, probs = (
            load_and_persist_model(
                docs,
                language,
                options["embedding_model"],
                options["applied_representation_model"],
                options["applied_prompt"],
                options["nr_topics"],
                options["tokenizer_type"],
                options["dictionary_type"],
                options["ngram_range"],
                options["max_df"],
                options["tokenizer_features"],
                options["tokenizer_pos_filter"],
                surface_filter=options["surface_filter"],
                device=options["device"],
                model_kwargs={
                    "dtype": torch.bfloat16,
                    "attn_implementation": "sdpa",
                },
                corpus_identity=corpus_identity,
                min_cluster_size=options["min_cluster_size"],
                umap_random_state=options["umap_random_state"],
            )
        )

    representations = options["applied_representation_model"]
    for aspect in representations:
        try:
            with st.spinner(f"Computing representation for {aspect}…"):
                ensure_aspect(model, aspect, docs, options)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Unable to compute topic representation %s: %s", aspect, exc)
            st.warning(f"Skipped the {aspect} topic representation.")
    if representations:
        with st.spinner(f"Generating topic labels with {representations[0]}…"):
            apply_first_aspect_labels(model, options)

    return {
        "topic_model_path": path,
        "topic_model": model,
        "embeddings": embeddings,
        "reduced_embeddings": reduced_embeddings,
        "topics": topics,
        "probs": probs,
        "docs_full": docs,
        "metadata_full": metadata,
        "corpus_name": corpus,
        "corpus_release": release,
    }


settings = create_settings_form()
custom_run = settings.form_submit_button("Compute!")
with st.sidebar.expander("References"):
    st.markdown(
        """
- [BERTopic documentation](https://maartengr.github.io/BERTopic/index.html)
- [BERTopic paper](https://arxiv.org/abs/2203.05794)
- [Application code](https://github.com/borh/TopicModelingStreamlit)
"""
    )

draft_options = {
    key: value
    for key, value in st.session_state.items()
    if isinstance(key, str)
    and key.endswith("_option")
    and key != "show_outliers_option"
}
st.session_state.setdefault("unique_id", "")
reload_requested = st.session_state.pop("reload", False)
if (
    course_run
    or custom_run
    or reload_requested
    or (
        st.session_state.get("computed", False)
        and "topic_model" not in st.session_state
    )
):
    apply_ui_options(draft_options, reload=True)
    run_label = "Custom settings"
    if course_run:
        run_label = COURSE_PRESET
    elif (
        preset_name is not None
        and preset_name in PRESETS
        and all(
            draft_options.get(key) == value
            for key, value in PRESETS[preset_name].items()
        )
    ):
        run_label = preset_name

    try:
        with st.spinner("Preparing the passages and topic model…", show_time=True):
            if run_label == COURSE_PRESET and not SORANOHA_DIR.is_dir():
                raise ValueError(
                    "The Class 9 run requires the Soranoha fiction selection. "
                    "Ask the administrator to restore the course corpus and try again."
                )
            completed_analysis = build_analysis(draft_options)
    except torch.OutOfMemoryError:
        st.error(
            "The model ran out of memory. Choose CPU under Hardware if you used a GPU, "
            "or reduce Chunks per document in Advanced settings. Press Compute! to retry."
        )
    except RetryError:
        st.error(
            "The label provider is busy. Wait a moment or choose another model in Advanced settings, then run again."
        )
    except (ValueError, OSError) as exc:
        st.error(f"Unable to run the analysis. {exc}")
    except Exception:
        logger.exception("Unable to run the analysis")
        st.error(
            "Unable to run the analysis. Try again or choose a different model in Advanced settings."
        )
    else:
        applied_options = {
            key: value
            for key, value in draft_options.items()
            if not key.endswith("_option") and key != "reload"
        }
        st.session_state.update(
            applied_options,
            **completed_analysis,
            analysis_profile=run_label,
        )
        st.session_state["analysis_options"] = applied_options
        st.session_state["analysis_run_number"] = (
            st.session_state.get("analysis_run_number", 0) + 1
        )
        st.session_state["labels_version"] = 0
        st.session_state["result_view"] = "Overview"
        for key in (
            "topic_detail",
            "author",
            "work",
            "last_work",
            "doc_id",
            "slider_doc_id",
            "input_doc_id",
            "sugg_prompt_override",
        ):
            st.session_state.pop(key, None)
    finally:
        st.session_state["computed"] = "topic_model" in st.session_state

if "analysis_options" not in st.session_state:
    st.stop()

applied_options = st.session_state["analysis_options"]
language = applied_options["language"]
topic_model_path = st.session_state["topic_model_path"]
topic_model = st.session_state["topic_model"]
embeddings = st.session_state["embeddings"]
reduced_embeddings = st.session_state["reduced_embeddings"]
topics = st.session_state["topics"]
probs = st.session_state["probs"]
docs = st.session_state["docs_full"]
metadata = st.session_state["metadata_full"]
authors = sorted(metadata["author"].unique().to_list())

result_view = st.radio(
    "Result view",
    ["Overview", "Explore"],
    horizontal=True,
    key="result_view",
    label_visibility="collapsed",
)
assigned = sum(topic != -1 for topic in topic_model.topic_sizes_)
unassigned = topic_model.topic_sizes_.get(-1, 0)


def render_topic_details(tid: int, current: str) -> None:
    st.subheader(f"Topic {tid}" if tid != -1 else "Unassigned passages")
    words = topic_model.get_topic(tid)
    if words:
        terms = ", ".join(word for word, _ in words[:10] if word)
        st.write(f"**Top terms** · {terms}")
    n_docs = st.number_input(
        "Number of representative passages",
        min_value=1,
        max_value=20,
        value=3,
        key=f"repr_docs_n_{tid}",
    )
    weights = probs if probs is not None and tid >= 0 else np.ones(len(docs))
    reps_idx = sample_representative_indices(
        docs, metadata, topics, weights, tid, n_docs
    )
    scored = probs is not None and probs.ndim == 2 and tid >= 0
    if scored:
        reps_idx.sort(key=lambda index: float(probs[index, tid]), reverse=True)
    if not reps_idx:
        st.info("No representative passages are available for this topic.")
    for idx in reps_idx:
        chunk_id = metadata["docid"][idx]
        author = metadata["author"][idx]
        work = metadata["title"][idx]
        score = f" · Topic score {probs[idx, tid]:.3f}" if scored else ""
        st.markdown(f"**{author} · {work} · Passage {chunk_id}{score}**")
        passage_text(docs[idx], "ja" if language == "Japanese" else "en")

    with st.expander("Edit topic label"):
        edit_label(tid, current)


def edit_label(tid: int, current: str) -> None:
    label_key = (
        f"lbl_input_{tid}_{st.session_state['analysis_run_number']}"
        f"_{st.session_state['labels_version']}"
    )
    st.session_state.setdefault(label_key, current)
    new_label = st.text_input("Edit label", max_chars=MAX_LABEL_CHARS, key=label_key)
    if st.button("Update Label", key=f"update_label_{tid}"):
        value = new_label.strip()
        default = topic_model.topic_labels_[tid]
        topic_model.set_topic_labels({tid: f"{tid}: {value}" if value else default})
        st.session_state["labels_version"] += 1
        st.session_state["updated_topic_label"] = tid
        st.rerun()
    if st.session_state.pop("updated_topic_label", None) == tid:
        st.success("Label updated.")

    llm_choices = LLM_REPRESENTATION_OPTIONS
    llm_options = ["None"] + llm_choices

    def _suggest_label(key: str, topic_id: int):
        # always fetch the latest dropdown choice
        llm_key = f"llm_sugg_{topic_id}"
        sel = st.session_state.get(llm_key, "None")
        aspect = None if sel == "None" else sel
        prompt_override = st.session_state.get(
            "sugg_prompt_override", st.session_state.prompt
        )

        # LLM-based label suggestion for single topic
        if aspect and aspect in LLM_REPRESENTATION_OPTIONS:
            with st.spinner(f"Generating label suggestion with {aspect}..."):
                nr_samples = st.session_state.get(f"sugg_nr_docs_{topic_id}", 8)
                reps_idx = sample_representative_indices(
                    st.session_state["docs_full"],
                    st.session_state["metadata_full"],
                    topic_model.topics_,
                    probs,
                    topic_id,
                    nr_samples,
                )
                reps = [st.session_state["docs_full"][i] for i in reps_idx]
                topic_keywords = topic_model.get_topic(topic_id)

                cache_key = xxhash.xxh3_64_hexdigest(
                    f"{topic_model_path}|{aspect}|{prompt_override}|{topic_id}|{st.session_state.device}".encode()
                )
                try:
                    suggestion = cached_llm_topic_suggestion(
                        cache_key,
                        aspect,
                        prompt_override,
                        topic_id,
                        topic_model,
                        reps,
                        st.session_state.device,
                    ) or "_".join(w for w, _ in topic_keywords[:3])
                except RetryError:
                    st.error(
                        "The selected LLM provider hit its rate limit. "
                        "Please pick a different model or try again shortly."
                    )
                    return

        # else if it's a non-LLM aspect that actually exists
        elif aspect and aspect in getattr(topic_model, "topic_aspects_", {}):
            rep = topic_model.representation_model.get(aspect)
            if rep and hasattr(rep, "prompt"):
                orig = rep.prompt
                rep.prompt = prompt_override or orig

            nr = st.session_state.nr_label_words
            try:
                labels_all = topic_model.generate_topic_labels(
                    nr_words=nr,
                    topic_prefix=False,
                    separator="_",
                    aspect=aspect,
                )
                # Map to the requested topic_id
                info = topic_model.get_topic_info().reset_index(drop=True)
                tids = info["Topic"].tolist()
                try:
                    idx = tids.index(topic_id)
                    lbl = labels_all[idx]
                except ValueError:
                    lbl = "_".join(w for w, _ in topic_model.get_topic(topic_id)[:3])
                suggestion = lbl
            except (KeyError, IndexError):
                suggestion = "_".join(w for w, _ in topic_model.get_topic(topic_id)[:3])

            if rep and hasattr(rep, "prompt"):
                rep.prompt = orig

        # otherwise default to top 3 words
        else:
            suggestion = "_".join(w for w, _ in topic_model.get_topic(topic_id)[:3])

        st.session_state[key] = suggestion
        # No need to set tab index or rerun - suggestion appears immediately in the text input

    with st.form(key=f"label_suggestion_form_{tid}"):
        st.selectbox(
            "Suggestion model",
            options=llm_options,
            index=min(1, len(llm_options) - 1),
            key=f"llm_sugg_{tid}",
            help="If you select a model, the Prompt below will be used. [DOCUMENTS] and [KEYWORDS] are placeholders.",
        )

        st.number_input(
            "Number of representative docs for suggestion",
            min_value=1,
            max_value=20,
            value=8,
            key=f"sugg_nr_docs_{tid}",
        )

        default_prompt = get_default_prompt(st.session_state["language"])
        initial_prompt = (
            st.session_state.get("sugg_prompt_override")
            or (
                st.session_state.get("applied_prompt") or st.session_state.get("prompt")
            )
            or default_prompt
        )
        with st.expander("Suggestion Prompt", expanded=False):
            st.text_area(
                "Suggestion Prompt",
                max_chars=MAX_PROMPT_CHARS,
                value=initial_prompt,
                key="sugg_prompt_override",
                label_visibility="collapsed",
            )

        # Only suggest button inside the form
        st.form_submit_button(
            "Suggest Label",
            on_click=_suggest_label,
            args=(label_key, tid),
        )


def render_label_files() -> None:
    topic_info = topic_info_with_custom_names(
        topic_model.get_topic_info(), topic_model.custom_labels_
    )
    actual_topic_ids = topic_info["Topic"].tolist()
    clean_labels = strip_topic_prefix(
        topic_info["CustomName"].tolist(), actual_topic_ids
    )
    label_table = pd.DataFrame(
        {"topic_id": actual_topic_ids, "custom_label": clean_labels}
    )
    st.download_button(
        "Download labels CSV",
        csv_bytes(label_table),
        file_name="custom_topic_labels.csv",
        mime="text/csv",
    )
    run_number = st.session_state["analysis_run_number"]
    up = st.file_uploader(
        "Upload labels CSV", type="csv", key=f"upload_labels_{run_number}"
    )
    if up:
        data = up.getvalue()
        upload_key = f"processed_upload_{run_number}_{xxhash.xxh3_64_hexdigest(data)}"
        if upload_key not in st.session_state:
            try:
                validate_upload(data)
                df_up = pl.read_csv(data)
                if set(df_up.columns) != {"topic_id", "custom_label"}:
                    raise ValueError("CSV must contain 'topic_id' and 'custom_label'.")
                imported = {}
                for row in df_up.to_dicts():
                    topic_id = row["topic_id"]
                    label = str(row["custom_label"] or "")
                    if (
                        not isinstance(topic_id, int)
                        or topic_id not in actual_topic_ids
                        or topic_id in imported
                    ):
                        raise ValueError(
                            "Topic IDs must be unique integers within this model's topic range."
                        )
                    validate_text(label, MAX_LABEL_CHARS)
                    imported[topic_id] = (
                        f"{topic_id}: {label}"
                        if label
                        else topic_model.topic_labels_[topic_id]
                    )
                topic_model.set_topic_labels(imported)
                st.session_state["labels_version"] += 1
                st.session_state[upload_key] = True
                st.session_state["label_file_message"] = "Labels imported."
                st.rerun()
            except (ValueError, pl.exceptions.PolarsError) as exc:
                st.error(f"Unable to import labels. {exc}")
    if st.button("Reset to defaults"):
        try:
            apply_first_aspect_labels(topic_model, applied_options)
        except Exception:
            logger.exception("Unable to restore default topic labels")
            st.warning("Failed to regenerate labels. Try again shortly.")
        else:
            st.session_state["labels_version"] += 1
            st.session_state["label_file_message"] = "Default labels restored."
            st.rerun()
    if message := st.session_state.pop("label_file_message", None):
        st.success(message)


def render_exports() -> None:
    publication_topics = topic_info_with_custom_names(
        topic_model.get_topic_info(), topic_model.custom_labels_
    )[["Topic", "Count", "CustomName"]]
    document_topics = metadata.to_pandas()
    document_topics["topic"] = topics
    document_topics["text"] = docs
    publication_downloads = {
        "topics": csv_bytes(publication_topics),
        "documents": csv_bytes(document_topics),
    }
    st.download_button(
        "Download passages, topics and sources",
        publication_downloads["documents"],
        file_name="bertopic-documents.csv",
        mime="text/csv",
    )
    publish_button(
        "bertopic",
        publication_downloads["topics"],
        publication_downloads,
    )


if result_view == "Overview":
    st.header("Overview")
    st.write(
        f"**{st.session_state['corpus_name']}** · {st.session_state['analysis_profile']}"
    )
    works = metadata.select(pl.struct("author", "title").n_unique()).item()
    counts = ((works, "work"), (len(docs), "passage"), (assigned, "topic"))
    st.write(
        " · ".join(
            f"**{count:,} {noun}{'' if count == 1 else 's'}**" for count, noun in counts
        )
    )
    passage_label = "passage" if unassigned == 1 else "passages"
    st.write(f"{unassigned:,} unassigned {passage_label}")

    if not assigned:
        st.warning(
            "Every passage is unassigned. Lower Minimum cluster size in Advanced settings "
            "and press Compute! to try again."
        )
    else:
        info = topic_info_with_custom_names(
            topic_model.get_topic_info(), topic_model.custom_labels_
        )
        ids = info["Topic"].tolist()
        names = [
            label if label != default else ""
            for label, default in zip(info["CustomName"], info["Name"], strict=True)
        ]
        custom_labels = dict(zip(ids, strip_topic_prefix(names, ids), strict=True))
        top_terms = {
            tid: ", ".join(word for word, _ in topic_model.get_topic(tid)[:3] if word)
            for tid in ids
        }
        summary = pd.DataFrame(
            [
                {
                    "Topic": tid,
                    "Label": custom_labels[tid],
                    "Top terms": top_terms[tid],
                    "Passages": topic_model.topic_sizes_[tid],
                }
                for tid in ids
                if tid != -1
            ]
        ).sort_values("Passages", ascending=False, kind="stable")
        st.subheader("Topics")
        st.dataframe(
            summary,
            hide_index=True,
            height=min(260, 35 * (len(summary) + 1) + 3),
            column_config={
                "Topic": st.column_config.NumberColumn(width="small"),
                "Passages": st.column_config.NumberColumn(width="small"),
            },
        )
        topic_id = st.selectbox(
            "Explore a topic",
            summary["Topic"].tolist() + ([-1] if unassigned else []),
            index=None,
            placeholder="Choose a topic",
            format_func=lambda tid: (
                "Unassigned passages"
                if tid == -1
                else f"{tid} · {custom_labels[tid] or top_terms[tid]}"
            ),
            key="topic_detail",
        )
        if topic_id is not None:
            render_topic_details(topic_id, custom_labels[topic_id])
        if applied_options["applied_representation_model"]:
            with st.expander("Topic representations"):
                st.dataframe(
                    info.drop(columns=["Representative_Docs"], errors="ignore"),
                    hide_index=True,
                    use_container_width=True,
                )

    with st.expander("Run details"):
        st.write(f"{len(authors)} authors · {metadata['genre'].n_unique()} genres")
        st.write(f"Embedding model · {applied_options['embedding_model']}")
        st.write(
            f"Tokenizer and dictionary · {applied_options['tokenizer_dictionary']}"
        )
        st.write(f"Minimum cluster size · {applied_options['min_cluster_size']}")
        st.write(f"Passage size · {applied_options['chunksize']} tokens")
        if release := st.session_state["corpus_release"]:
            st.code(release, language=None)
            st.write(
                "NDC is the bibliographic classification. The inherited high/low selection labels are recorded separately."
            )

    with st.expander("Downloads and sharing"):
        render_exports()
        render_label_files()
    st.stop()

st.header("Explore")
if not assigned:
    st.info(
        "Run an analysis that finds at least one topic to explore maps and comparisons."
    )
    st.stop()

model_creation_time = datetime.fromtimestamp(
    topic_model_path.stat().st_mtime, tz=UTC
).astimezone(timezone(timedelta(hours=9)))

if not metadata.is_empty():
    with st.expander("Open to see basic document stats"):
        st.write(chunksizes_by_author_plot(metadata))
        # Author distribution
        st.write(
            px.histogram(
                x=metadata.get_column("author").to_list(),
                title="Author document distribution",
                labels={"x": "author"},
            )
        )
        # Genre length distribution
        st.write(
            px.box(
                x=metadata.get_column("genre").to_list(),
                y=metadata.get_column("length").to_list(),
                hover_data={
                    "label": metadata.get_column("label").to_list(),
                    "docid": metadata.get_column("docid").to_list(),
                },
                title="Genre document length (characters) distribution",
                labels={"x": "genre", "y": "characters"},
            )
        )
        # Genre counts
        st.write(
            px.histogram(
                x=metadata.get_column("genre").to_list(),
                title="Genre document distribution",
                labels={"x": "genre"},
            )
        )

if not st.session_state.applied_representation_model:
    st.markdown("## Topic word browser")

    c01, c02 = st.columns(2)

    with c01:
        top_n_topics = st.number_input(
            "Top n topics", min_value=1, max_value=200, value=10
        )
    with c02:
        n_words = st.number_input("n words", min_value=1, max_value=50, value=8)

    st.write(
        topic_model.visualize_barchart(
            top_n_topics=top_n_topics,
            n_words=n_words,
            custom_labels=True,
        )
    )
    with st.expander("Explanation"):
        st.markdown(
            """
            ### Topic Word Browser

            This visualization presents the most important words for each topic based on **c-TF-IDF scores** (class-based Term Frequency-Inverse Document Frequency).

            **How to interpret:**
            - **Bar length** indicates the word's importance to that topic (c-TF-IDF score)
            - **Words** are ranked by how distinctive they are to each topic vs. other topics
            - Topics are labeled with either auto-generated IDs or custom labels if representation models were used

            **c-TF-IDF scoring:**
            - Combines frequency of word in topic (TF) with its uniqueness across topics (IDF)
            - High scores = words that are frequent in this topic but rare in others
            - This identifies the most discriminative vocabulary for each topic

            **Analysis tips:**
            - Look for semantic coherence within each topic's top words
            - Check if topics are too similar (overlapping vocabulary) - may indicate need for topic reduction
            - Very generic words across all topics suggest need for better preprocessing or stop word removal
            """
        )


"## Document and topic 2D plot (UMAP)"


@st.cache_data(max_entries=5, ttl=3600, show_spinner=True, show_time=True)
def visualize_docs(
    cache_key: str,
    color_by: str,
    docs: list[str],
    embeddings: np.ndarray,
    reduced_embeddings: np.ndarray,
    _model: BERTopic,
    metadata_for_plot: pl.DataFrame,
    topics_for_plot: list[int],
    device: str,
    selectable: bool = False,
    show_outliers: bool = True,
) -> alt.Chart:
    """
    2D scatter of documents. We pass both the full embeddings and
    their 2D UMAP reduction so BERTopic can color each point by topic.
    """
    # Build an explicit label_map from the current topic model so labels are keyed by topic id
    _ = cache_key
    topic_info = _model.get_topic_info().reset_index(drop=True)
    label_map = {
        int(r["Topic"]): (r.get("CustomName") or r.get("Name") or "")
        for r in topic_info.to_dict(orient="records")
    }

    chart = visualize_documents_altair(
        docs=docs,
        topic_model=_model,
        embeddings=embeddings,
        reduced_embeddings=reduced_embeddings,
        sample=1.0,
        custom_labels=True,
        hide_annotations=False,
        width=800,
        height=600,
        authors=metadata_for_plot.get_column("author").to_list(),
        works=metadata_for_plot.get_column("title").to_list(),
        chunk_ids=metadata_for_plot.get_column("docid").to_list(),
        color_by=color_by,
        selectable=selectable,
        show_outliers=show_outliers,
        topics_per_doc=topics_for_plot,
        label_map=label_map,
        device=device,
    )
    return chart


st.checkbox(
    "Show outlier topic -1?",
    value=False,
    key="show_outliers_option",
    help="Outliers are documents assigned to topic -1 by HDBSCAN. Hide to declutter plots.",
)
color_by = st.radio(
    "Color points by",
    ["Topic", "Author", "Work"],
    index=0,
    horizontal=True,
)

# Document and topic 2D plot (UMAP)
# Include custom labels in cache key to update when labels change
labels_hash = xxhash.xxh3_64_hexdigest(
    str(getattr(topic_model, "custom_labels_", [])).encode()
)
cache_key = (
    f"{topic_model_path}_{labels_hash}_{st.session_state.get('labels_version', 0)}"
)

try:
    st.altair_chart(
        visualize_docs(
            cache_key,
            color_by,
            docs,
            embeddings,
            reduced_embeddings,
            topic_model,
            metadata,
            topics,
            st.session_state.device,
            # selectable=False # This is not yet supported by Streamlit
            show_outliers=bool(st.session_state.get("show_outliers_option", False)),
        ),
        theme="streamlit",
        use_container_width=True,
        key="umap_plot",
    )
except Exception as e:  # noqa: BLE001
    st.error(f"Error rendering document/topic plot: {e}")
with st.expander("Explanation"):
    st.markdown(
        """
        ### Document and Topic 2D Plot (UMAP)
        
        This scatter plot shows all document chunks projected into 2D space using **UMAP** (Uniform Manifold Approximation and Projection) dimensionality reduction.
        
        **Understanding the visualization:**
        - **Position**: Documents close together have similar content/embeddings
        - **Colors**: Indicate topic assignment (or author/work based on selection)
        - **Clusters**: Dense regions represent coherent topics; scattered points may be outliers
        - **Topic labels**: Positioned at cluster centroids
        
        **UMAP algorithm properties:**
        - Preserves both local and global structure of high-dimensional data
        - Distance between clusters is meaningful (unlike t-SNE)
        - Parameters: n_neighbors=10 (local vs global structure), min_dist=0.0 (cluster tightness)
        
        **Analysis guidance:**
        - Well-separated clusters indicate distinct topics
        - Overlapping regions suggest related or transitional content
        - Outliers (isolated points) may represent unique documents or noise
        - Color by different attributes to discover patterns (topic structure vs. authorship vs. work)
        
        **Interactive features:**
        - Hover over points to see document content and metadata
        - Zoom and pan to explore dense regions
        - Use color-by options to reveal different document relationships
        """
    )

"## Corpus topic browser"


@st.cache_data(max_entries=5, ttl=3600, show_spinner=True)
def get_author_works(metadata: pl.DataFrame, author: str | None) -> list[str]:
    return (
        metadata.filter(pl.col("author") == author)
        .select(pl.col("title"))
        .unique()
        .sort(pl.col("title"))
        .get_column("title")
        .to_list()
    )


selection_col1, selection_col2 = st.columns(2)


def set_navigation_to_doc(docid: int):
    """
    Centralized navigation update: sets doc_id, slider_doc_id, input_doc_id,
    and updates author, work, last_work from metadata for the given docid.
    """
    docid = min(max(0, docid), len(docs) - 1)
    st.session_state["doc_id"] = docid
    st.session_state["slider_doc_id"] = docid
    st.session_state["input_doc_id"] = docid
    sel = metadata.filter(pl.col("docid") == docid)
    if not sel.is_empty():
        st.session_state["author"] = sel["author"][0]
        st.session_state["work"] = sel["title"][0]
        st.session_state["last_work"] = st.session_state["work"]


def _update_for_work():
    selected_work_now = st.session_state.get("work")
    work_docids_local = (
        st.session_state["metadata_full"]
        .filter(pl.col("title") == selected_work_now)
        .select(pl.col("docid"))
        .to_series()
        .to_list()
    )
    if work_docids_local:
        set_navigation_to_doc(min(work_docids_local))


def _on_author_change():
    new_author = st.session_state.get("author")
    works_for_author = get_author_works(st.session_state["metadata_full"], new_author)
    if works_for_author and st.session_state.get("work") not in works_for_author:
        st.session_state["work"] = works_for_author[0]
    _update_for_work()


with selection_col1:
    selected_author = st.selectbox(
        "Author",
        options=authors,
        key="author",
        on_change=_on_author_change,
    )

author_works = get_author_works(
    st.session_state["metadata_full"], st.session_state.get("author")
)
if st.session_state.get("work") not in author_works:
    st.session_state["work"] = author_works[0]

with selection_col2:
    selected_work = st.selectbox(
        "Work",
        options=author_works or [],
        key="work",
        on_change=_update_for_work,
    )

work_docids = (
    st.session_state["metadata_full"]
    .filter(pl.col("title") == selected_work)
    .select(pl.col("docid"))
    .to_series()
    .to_list()
)


if work_docids:
    lo, hi = min(work_docids), max(work_docids)

    st.session_state.setdefault("doc_id", lo)
    st.session_state.setdefault("slider_doc_id", lo)
    st.session_state.setdefault("input_doc_id", lo)

    def _on_slider_change():
        v = st.session_state["slider_doc_id"]
        set_navigation_to_doc(v)
        print(
            f"[slider-change] slider_doc_id={v} doc_id={st.session_state.get('doc_id')} "
            f"input_doc_id={st.session_state.get('input_doc_id')} author={st.session_state.get('author')!r} "
            f"work={st.session_state.get('work')!r} last_work={st.session_state.get('last_work')!r}"
        )

    def _on_input_change():
        v = st.session_state["input_doc_id"]
        set_navigation_to_doc(v)
        print(
            f"[input-change] input_doc_id={v} doc_id={st.session_state.get('doc_id')} "
            f"slider_doc_id={st.session_state.get('slider_doc_id')} author={st.session_state.get('author')!r} "
            f"work={st.session_state.get('work')!r} last_work={st.session_state.get('last_work')!r}"
        )

    col_slider, col_input = st.columns([3, 1])
    with col_slider:
        st.slider(
            "Work chunk",
            min_value=lo,
            max_value=hi,
            key="slider_doc_id",
            on_change=_on_slider_change,
        )
    with col_input:
        st.number_input(
            "Go to chunk id",
            min_value=0,
            max_value=len(docs) - 1,
            key="input_doc_id",
            on_change=_on_input_change,
            help="Navigate to any chunk ID in the entire corpus. Author and work will update automatically.",
        )

    # Clamp current doc_id to within bounds for docs list
    doc_id = st.session_state.get("doc_id", 0) or 0
    if doc_id >= len(docs):
        doc_id = max(0, len(docs) - 1)
        st.session_state["doc_id"] = doc_id
    passage_text(docs[doc_id], "ja" if language == "Japanese" else "en")
    st.write(topic_model.visualize_distribution(probs[doc_id], min_probability=0.0))


"## Topic information"

ttab1, ttab2, ttab3, ttab4, ttab5 = st.tabs(
    [
        "Hierarchical cluster analysis",
        "Similarity matrix heatmap",
        "Intertopic distance map",
        "Per-genre topic distribution",
        "DataMapPlot",
    ]
)


@st.cache_data(max_entries=5, ttl=3600, show_spinner=True, show_time=True)
def visualize_datamap(
    cache_key: str,
    docs: list[str],
    embeddings,
    reduced_embeddings,
    hover_text: list[str],
    _model: BERTopic,
    language: str,
    embedding_model: str,
) -> str:
    """
    Generate interactive DataMap HTML with error handling for empty sectors and minimum doc count.
    """
    _ = cache_key
    title = f"{language} Document DataMap ({embedding_model})"
    subtitle = (
        f"A 2D preview of {len(docs)} {language.lower()} documents clustered by topic"
    )

    # Add validation before attempting to plot
    if len(docs) < 10:
        return "<div>DataMap requires at least 10 documents</div>"

    try:
        fig = _model.visualize_document_datamap(
            docs=hover_text,  # This is passed on as-is to the underlying datamapplot and used as hover text
            embeddings=embeddings,
            reduced_embeddings=reduced_embeddings,
            custom_labels=True,
            title=title,
            sub_title=subtitle,
            interactive=True,
            enable_search=True,
            topic_prefix=True,
        )
        return fig._repr_html_()
    except ValueError as e:
        if "array of sample points is empty" in str(e):
            logger.error(f"DataMap plot failed: {e}")
            return "<div>DataMap visualization unavailable: insufficient data distribution</div>"
        else:
            raise


@st.cache_data(max_entries=5, ttl=3600, show_spinner=True, show_time=True)
def cached_visualize_hierarchy(cache_key: str, _model: BERTopic):
    _ = cache_key
    return _model.visualize_hierarchy(custom_labels=True)


@st.cache_data(max_entries=5, ttl=3600, show_spinner=True, show_time=True)
def cached_visualize_heatmap(cache_key: str, _model: BERTopic):
    _ = cache_key
    return _model.visualize_heatmap(custom_labels=True)


with ttab1:
    if sum(topic != -1 for topic in topic_model.get_topics()) < 2:
        st.info("The hierarchy requires at least two topics.")
    else:
        st.plotly_chart(
            cached_visualize_hierarchy(
                f"{topic_model_path}:{labels_hash}",
                topic_model,
            ),
            key="hierarchy_plot",
        )
    st.markdown(
        """
        **Hierarchical Clustering Interpretation:**
        
        This dendrogram shows how topics are related based on their c-TF-IDF representations:
        - **Vertical axis**: Distance/dissimilarity between topics (lower = more similar)
        - **Horizontal axis**: Individual topics at the leaves
        - **Branches**: Show merge order - topics connected lower are more similar
        - **Applications**: Identify topic groups, find appropriate number of topics, discover topic taxonomies
        """
    )

with ttab2:
    if sum(topic != -1 for topic in topic_model.get_topics()) < 1:
        st.info("No topics are available for the similarity matrix.")
    else:
        st.plotly_chart(
            cached_visualize_heatmap(
                f"{topic_model_path}:{labels_hash}",
                topic_model,
            ),
            key="heatmap_plot",
        )
    st.markdown(
        """
        **Topic Similarity Matrix:**
        
        This heatmap shows pairwise cosine similarities between all topics:
        - **Color intensity**: Darker = more similar (scale 0-1; here implemented as min-max seen values)
        - **Diagonal**: Always 1.0 (topic similarity with itself)
        - **Patterns**: Block structures indicate topic clusters
        - **Use cases**: Identify redundant topics, find topic relationships, validate clustering quality
        """
    )


@st.cache_data(max_entries=5, ttl=3600, show_spinner=True, show_time=True)
def cached_visualize_topics(cache_key: str, _model: BERTopic):
    _ = cache_key
    return _model.visualize_topics(custom_labels=True)


@st.cache_data(max_entries=5, ttl=3600, show_spinner=True, show_time=True)
def cached_visualize_topics_per_class_from_precomputed(
    cache_key: str, topics_per_class_data: pd.DataFrame, top_n: int, _model: BERTopic
) -> Figure:
    """Plot the current genre counts without rebuilding the corpus."""
    _ = cache_key
    return _model.visualize_topics_per_class(
        topics_per_class_data,
        top_n_topics=top_n,
        custom_labels=True,
    )


with ttab3:
    if sum(topic != -1 for topic in topic_model.get_topics()) < 3:
        st.info("The distance map requires at least three topics.")
    else:
        st.write(
            cached_visualize_topics(
                f"{topic_model_path}:{labels_hash}",
                topic_model,
            )
        )
    st.markdown(
        """
        **Intertopic Distance Map:**
        
        2D visualization of topic relationships using multidimensional scaling:
        - **Circle size**: Represents topic prevalence (number of documents)
        - **Distance**: Approximate semantic distance between topics
        - **Overlaps**: Indicate topics with shared vocabulary/concepts
        - **Interpretation**: Similar to PCA/MDS of topic vectors, preserves relative distances
        """
    )

with ttab4:
    if metadata.is_empty() or len(docs) == 0:
        st.info("No metadata available for genre analysis.")
    else:
        doc_count = len(docs)
        if doc_count >= 5000:
            st.warning(
                f"**Genre-topic distribution analysis disabled for large corpora**\n\n"
                f"Current corpus size: {doc_count:,} documents\n\n"
                f"This analysis requires computing topic distributions across all genre-document "
                f"combinations, which becomes computationally expensive with large corpora. "
                f"The analysis is disabled when document count ≥ 5,000 to maintain UI responsiveness.\n\n"
                f"**Alternative approaches:**\n"
                f"- Use document sampling in corpus settings (reduce 'Chunks per document')\n"
                f"- Filter to specific authors/works of interest\n"
                f"- Use the 2D document plot colored by genre for similar insights"
            )
        else:
            topics_per_class_data = topics_per_class(
                str(topic_model_path),
                topic_model,
                docs,
                metadata.get_column("genre").to_list(),
            )
            st.plotly_chart(
                cached_visualize_topics_per_class_from_precomputed(
                    f"{topic_model_path}:{labels_hash}",
                    topics_per_class_data,
                    len(topic_model.topic_sizes_),
                    topic_model,
                )
            )

            st.markdown(
                """
                **Genre-Topic Distribution Analysis:**
                
                This visualization shows how topics are distributed across different genres:
                - **Bar length**: Number of genre documents assigned to each topic
                - **Patterns**: Reveals genre-specific themes and cross-genre topics
                - **Statistical note**: Based on hard topic assignments, not probabilistic distributions
                - **Applications**: Literary analysis, genre characterization, corpus balance assessment

                Note that the keywords for the same topic **differ** between the classes (genres).
                While describing the same topic, they use different vocabulary to express it.
                """
            )

with ttab5:
    authors_list = metadata.get_column("author").to_list()
    titles_list = metadata.get_column("title").to_list()
    filenames_list = metadata.get_column("filename").to_list()

    total_chunks = collections.Counter(filenames_list)

    # Build hover_text with "chunk current/total"
    seen: collections.defaultdict[str, int] = collections.defaultdict(int)
    hover_text: list[str] = []
    for idx, text in enumerate(docs):
        fname = filenames_list[idx]
        seen[fname] += 1
        curr = seen[fname]
        total = total_chunks[fname]
        hover_text.append(
            f"{authors_list[idx]} | {titles_list[idx]} | chunk {curr}/{total}\n{text}"
        )

    # Generate the HTML with custom hover_text
    html_str = visualize_datamap(
        f"{topic_model_path}:{labels_hash}",
        docs,
        embeddings,
        reduced_embeddings,
        hover_text,
        topic_model,
        language,
        st.session_state.embedding_model,
    )

    st.markdown("### Download the interactive DataMap as an HTML file")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.download_button(
            label="Download DataMap HTML",
            data=html_str,
            file_name=f"document_datamap_{language}_{model_creation_time}.html",
            mime="text/html",
        )

st.markdown("# Topic query")

topic_query = st.text_input("Find topics", max_chars=MAX_TEXT_CHARS, key="topic_query")

if topic_query:
    try:
        qtopics, qsim = find_topics_cached(
            str(topic_model_path),
            topic_model,
            topic_query,
            st.session_state.device,
        )
    except Exception as e:
        logger.exception("Topic search failed")
        st.error(f"Unable to search topics: {e}")
    else:
        if qtopics:
            info_df = topic_info_with_custom_names(
                topic_model.get_topic_info(), topic_model.custom_labels_
            )
            label_map = dict(zip(info_df["Topic"], info_df["CustomName"], strict=True))
            st.dataframe(
                pl.DataFrame(
                    {
                        "Topic": qtopics,
                        "Label": [label_map.get(tid, "") for tid in qtopics],
                        "Similarity": qsim,
                    }
                )
            )
        else:
            st.info("No matching topics found.")
    with st.expander("Explanation"):
        st.markdown(
            """
            ### Topic Query
            
            This search functionality finds topics most semantically similar to your query text.
            
            **How it works:**
            1. Query is embedded using the same sentence transformer as documents
            2. Cosine similarity is calculated between query embedding and topic embeddings
            3. Topics are ranked by similarity score (0-1 scale)
            
            **Similarity scores:**
            - **0.8-1.0**: Very high similarity - query closely matches topic content
            - **0.6-0.8**: Good similarity - query relates to topic themes
            - **0.4-0.6**: Moderate similarity - some conceptual overlap
            - **<0.4**: Low similarity - minimal relationship
            
            **Use cases:**
            - Find topics related to specific concepts or themes
            - Validate topic coherence by querying with expected terms
            - Discover unexpected topic associations
            - Bridge between human interpretation and model representation
            
            **Tips:**
            - Use multiple related terms for more robust results
            - Try both specific and general queries
            - Low scores for obvious queries may indicate preprocessing issues
            """
        )

"## Topic inference"


use_embedding_model_option = st.checkbox("Use embedding model", False)

example_text = st.text_area(
    f"Token topic approximation using {'embedding' if use_embedding_model_option else 'c-tf-idf'} model. Sample text from {'https://www.aozora.gr.jp/cards/002231/files/62105_76819.html' if language == 'Japanese' else 'https://mysterytribune.com/suspense-novel-excerpt-the-echo-killing-by-christi-daugherty/'}",
    max_chars=MAX_TEXT_CHARS,
    value=(
        """金の羽根
昔あるところに、月にもお日さまにも増して美しい一人娘をお持ちの王さまとお妃さまがおりました。娘はたいそうおてんばで、宮殿中の物をひっくり返しては大騒ぎをしていました。"""
        if st.session_state["language"] == "Japanese"
        else """It was one of those nights.
Early on there was a flicker of hope— a couple of stabbings, a car wreck with potential. But the wounds weren’t serious and the accident was routine. After that it fell quiet."""
    ),
)


if example_text.strip():
    try:
        st.write(
            visualize_text(
                str(topic_model_path),
                topic_model,
                example_text,
                use_embedding_model_option,
                language,
                st.session_state.device,
            )
        )
    except ValueError as e:
        st.warning(f"Unable to analyze text: {e}")
with st.expander("Explanation"):
    st.markdown(
        """
        ### Topic Inference
        
        This visualization shows **token-level topic assignment** for new text, revealing how topics are distributed across individual words/tokens.
        
        **Visualization components:**
        - **Colored tokens**: Each token is colored by its most probable topic
        - **Color intensity**: Represents assignment confidence (darker = more confident)
        - **Topic legend**: Maps colors to topic labels
        
        **Two inference modes:**
        
        **1. c-TF-IDF based (default):**
        - Uses term frequency patterns learned during training
        - Fast but **limited to vocabulary seen during training**
        - Good for texts similar to training corpus
        
        **2. Embedding model based:**
        - Uses semantic similarity via sentence transformer
        - Handles out-of-vocabulary terms better
        - More computationally intensive but more flexible
        - Better for texts with different vocabulary but similar concepts
        
        **Analysis applications:**
        - Understand which words/phrases drive topic assignment
        - Identify topic transitions within text
        - Validate model's topic coherence at token level
        - Debug unexpected document-level classifications
        
        **Interpretation notes:**
        - Frequent topic switches may indicate overlapping topics
        - Consistent coloring suggests strong topical coherence
        - Gray/uncolored tokens are not strongly associated with any topic
        """
    )
