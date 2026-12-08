import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
from bertopic._bertopic import TopicMapper
from bertopic.backend import BaseEmbedder
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from topic_modeling_streamlit import nlp_utils


@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cache").mkdir()
    processors = []

    class Processor:
        def __init__(self, **kwargs):
            processors.append(kwargs)
            self.vectorizer = CountVectorizer(vocabulary=kwargs.get("vocabulary"))

    computations = []

    def compute(*args, **kwargs):
        computations.append(args)
        model = nlp_utils.BERTopic(vectorizer_model=args[1])
        model.vectorizer_model.fit(["kept token"])
        model.topics_ = [0, 0]
        model.topic_sizes_ = {0: 2}
        model.topic_embeddings_ = np.ones((1, 3))
        model.topic_representations_ = {0: [("kept", 1.0)]}
        model.topic_mapper_ = TopicMapper(model.topics_)
        model.probabilities_ = np.ones((2, 1))
        model.topic_aspects_ = {"Main": {0: [("kept", 1.0)]}}
        model.custom_labels_ = ["0: kept"]
        model.c_tf_idf_ = model.ctfidf_model.fit_transform(csr_matrix([[2, 1]]))
        return (
            model,
            np.ones((2, 3)),
            np.ones((2, 2)),
            model.topics_,
            model.probabilities_,
        )

    monkeypatch.setattr(nlp_utils, "LanguageProcessor", Processor)
    monkeypatch.setattr(nlp_utils, "calculate_model", compute)
    monkeypatch.setattr(nlp_utils, "load_embedding_model", lambda *args: BaseEmbedder())

    def load(**kwargs):
        settings = {
            "docs": ["first document", "second document"],
            "language": "English",
            "embedding_model": "cl-nagoya/ruri-v3-30m",
            "representation_model": ["KeyBERTInspired"],
            "prompt": None,
            "nr_topics": 0,
            "tokenizer_type": "spaCy",
            "dictionary_type": "en_core_web_sm",
            "ngram_range": (1, 1),
            "max_df": 0.9,
            "tokenizer_features": ["orth"],
            "tokenizer_pos_filter": None,
            "surface_filter": "drop",
        }
        settings.update(kwargs)
        return nlp_utils.load_and_persist_model(**settings)

    return load, processors, computations


def test_model_cache_round_trip_preserves_tokenizer_and_arrays(
    model_cache, monkeypatch
):
    load, processors, computations = model_cache
    first = load()

    def reject_legacy_load(*args, **kwargs):
        pytest.fail("BERTopic cache loads must use safetensors and JSON")

    monkeypatch.setattr(nlp_utils.BERTopic, "load", reject_legacy_load)
    monkeypatch.setattr("pickle.load", reject_legacy_load)
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", reject_legacy_load)
    config = first[0] / "config.json"
    params = json.loads(config.read_text())
    assert "embedding_model" not in params
    params["embedding_model"] = "ignored-cache-supplied-repository"
    config.write_text(json.dumps(params))
    second = load()

    assert first[0] == second[0]
    assert len(computations) == 1
    assert processors[-1]["surface_filter"] == "drop"
    assert processors[-1]["vocabulary"] == {"kept": 0, "token": 1}
    assert second[1].custom_labels_ == ["0: kept"]
    assert second[1].topic_aspects_ == first[1].topic_aspects_
    for before, after in zip(first[2:], second[2:], strict=True):
        np.testing.assert_array_equal(before, after)


def test_failed_save_preserves_previous_completed_cache(model_cache, monkeypatch):
    load, _, computations = model_cache
    path, model, embeddings, reduced_embeddings, _, _ = load()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    model.custom_labels_ = ["changed"]
    monkeypatch.setattr(nlp_utils, "save_file", fail)
    with pytest.raises(OSError, match="disk full"):
        load(
            topic_model=model,
            embeddings=embeddings,
            reduced_embeddings=reduced_embeddings,
        )

    assert (path / ".finished").exists()
    assert load()[1].custom_labels_ == ["0: kept"]
    assert len(computations) == 1


def test_missing_safetensors_rebuilds_without_loading_legacy_weights(
    model_cache, monkeypatch
):
    load, _, computations = model_cache
    path, *_ = load()
    (path / "topic_embeddings.safetensors").unlink()
    (path / "topic_embeddings.bin").write_bytes(b"legacy model")
    (path.parent / f"{path.name}-topics.pickle").write_bytes(b"legacy topics")

    def reject_legacy_load(*args, **kwargs):
        pytest.fail("Must rebuild instead of opening a legacy cache")

    monkeypatch.setattr(nlp_utils.BERTopic, "load", reject_legacy_load)
    monkeypatch.setattr("torch.load", reject_legacy_load)
    monkeypatch.setattr("pickle.load", reject_legacy_load)
    assert load()[0] == path
    assert len(computations) == 2
    assert (path / "topic_embeddings.safetensors").exists()


def test_cache_distinguishes_representation_order(model_cache):
    load, _, computations = model_cache
    first = load(representation_model=["KeyBERTInspired", "MaximalMarginalRelevance"])
    second = load(representation_model=["MaximalMarginalRelevance", "KeyBERTInspired"])

    assert first[0] != second[0]
    assert len(computations) == 2


def test_eight_sessions_share_computation_and_keep_labels_separate(model_cache):
    load, _, computations = model_cache
    ready = Barrier(8)

    def session(user):
        ready.wait(timeout=5)
        result = load()
        result[1].custom_labels_[0] = f"user {user}"
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(session, range(8)))

    assert len(computations) == 1
    assert len({result[0] for result in results}) == 1
    assert [result[1].custom_labels_ for result in results] == [
        [f"user {user}"] for user in range(8)
    ]


def test_dictionary_revision_invalidates_persisted_model(model_cache, monkeypatch):
    load, _, computations = model_cache
    monkeypatch.setattr(nlp_utils, "tokenizer_revision", lambda *args: ("first",))
    first = load()
    monkeypatch.setattr(nlp_utils, "tokenizer_revision", lambda *args: ("updated",))
    second = load()
    assert first[0] != second[0]
    assert len(computations) == 2


def test_corpus_identity_separates_saved_models_for_identical_passages(model_cache):
    load, _, computations = model_cache
    first = load(corpus_identity="soranoha-release-a")
    same = load(corpus_identity="soranoha-release-a")
    other = load(corpus_identity="soranoha-release-b")
    assert first[0] == same[0]
    assert first[0] != other[0]
    assert len(computations) == 2
