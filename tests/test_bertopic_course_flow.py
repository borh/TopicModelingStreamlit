from pathlib import Path

import numpy as np
import polars as pl
import torch
from bertopic import BERTopic
from streamlit.testing.v1 import AppTest

from topic_modeling_streamlit import data_lib, nlp_utils, soranoha

APP = (
    Path(__file__).resolve().parents[1] / "src/topic_modeling_streamlit/bertopic_app.py"
)


def test_course_results_stay_active_until_another_run_succeeds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "soranoha-selection" / "texts").mkdir(parents=True)
    passages = ["山の向こうへ", "川辺を歩く", "星を見る"]
    metadata = pl.DataFrame(
        {
            "docid": [0, 1, 2],
            "author": ["著者"] * 3,
            "title": ["作品"] * 3,
            "genre": ["小説"] * 3,
            "release": ["course-release"] * 3,
        }
    )
    corpus_requests = []
    fit_requests = []

    def create_corpus(_, language, chunksize, min_chunksize, chunks, *args, **kwargs):
        corpus_requests.append((language, chunksize, min_chunksize, chunks))
        return passages, metadata

    def fit_model(
        docs,
        language,
        embedding,
        representations,
        _,
        nr_topics,
        tokenizer,
        dictionary,
        ngram_range,
        max_df,
        features,
        pos_filter,
        **kwargs,
    ):
        if kwargs["min_cluster_size"] == 31:
            raise torch.OutOfMemoryError("Device memory exhausted")
        fit_requests.append(
            (language, embedding, representations, tokenizer, dictionary, features)
        )
        model = BERTopic()
        model.topics_ = [0, 0, -1]
        model.topic_sizes_ = {-1: 1, 0: 2}
        model.topic_representations_ = {
            -1: [("星", 1.0)],
            0: [("山", 0.6), ("川", 0.4)],
        }
        path = tmp_path / f"course-model-{kwargs['min_cluster_size']}"
        path.touch()
        return (
            path,
            model,
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            model.topics_,
            np.ones((3, 1)),
        )

    monkeypatch.setattr(
        soranoha, "load_soranoha_corpus", lambda: (metadata, "course-corpus")
    )
    monkeypatch.setattr(data_lib, "create_corpus_core", create_corpus)
    monkeypatch.setattr(nlp_utils, "load_and_persist_model", fit_model)

    app = AppTest.from_file(APP).run()
    assert not app.exception
    assert not fit_requests
    course_button = next(
        (button for button in app.main.button if button.label == "Run course analysis"),
        None,
    )
    assert course_button is not None
    course_button.click().run()
    assert not app.exception
    assert corpus_requests == [("Japanese", 500, 100, 20)]
    assert fit_requests == [
        (
            "Japanese",
            "cl-nagoya/ruri-v3-130m",
            [],
            "lingrep",
            "UniDic-CWJ-vibrato",
            ["lemma"],
        )
    ]
    assert any(
        "Soranoha fiction selection" in line.value and "Class 9" in line.value
        for line in app.markdown
    )
    assert any(
        line.value == "**1 work** · **3 passages** · **1 topic**"
        for line in app.markdown
    )
    assert any(line.value == "1 unassigned passage" for line in app.markdown)
    overview = app.dataframe[0].value
    assert overview["Topic"].tolist() == [0]
    assert overview["Passages"].tolist() == [2]
    app.selectbox(key="topic_detail").select(0).run()
    assert not app.exception
    assert any(
        'lang="ja"' in line.proto.body and "山の向こうへ" in line.proto.body
        for line in app.get("html")
    )
    next(widget for widget in app.text_input if widget.label == "Edit label").set_value(
        "山歩き"
    )
    app.button(key="update_label_0").click().run()
    assert not app.exception
    overview = app.dataframe[0].value
    assert overview["Label"].tolist() == ["山歩き"]
    next(
        button for button in app.button if button.label == "Reset to defaults"
    ).click().run()
    assert app.dataframe[0].value["Label"].tolist() == [""]
    assert (
        next(widget for widget in app.text_input if widget.label == "Edit label").value
        == ""
    )
    app.file_uploader[0].upload(
        "labels.csv", b"topic_id,custom_label\n0,Imported label\n", "text/csv"
    ).run()
    assert app.dataframe[0].value["Label"].tolist() == ["Imported label"]
    assert (
        next(widget for widget in app.text_input if widget.label == "Edit label").value
        == "Imported label"
    )

    app.number_input(key="min_cluster_size_option").set_value(30)
    next(
        button for button in app.sidebar.button if button.label == "Compute!"
    ).click().run()
    assert not app.exception
    assert len(fit_requests) == 2
    assert (tmp_path / "course-model-30").is_file()
    assert app.dataframe[0].value["Label"].tolist() == [""]
    overview = app.dataframe[0].value

    app.number_input(key="min_cluster_size_option").set_value(31)
    next(
        button for button in app.sidebar.button if button.label == "Compute!"
    ).click().run()
    assert any("Choose CPU under Hardware" in error.value for error in app.error)
    assert app.dataframe[0].value.equals(overview)

    app.selectbox(key="preset_selector").select("Japanese (fast, no-LLM)").run()
    app.radio(key="language_option").set_value("English").run()
    assert len(fit_requests) == 2
    assert len(corpus_requests) == 1
    assert app.dataframe[0].value.equals(overview)

    next(
        button for button in app.sidebar.button if button.label == "Compute!"
    ).click().run()
    assert app.error
    assert not app.exception
    assert app.dataframe[0].value.equals(overview)
