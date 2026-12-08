from html import escape
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from topic_modeling_streamlit import gensim_lib

APP = Path(__file__).resolve().parents[1] / "src/topic_modeling_streamlit/gensim_app.py"


@pytest.fixture
def lda_app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "Aozora-Bunko-Fiction-Selection-2022-05-30"
    (root / "Plain").mkdir(parents=True)
    rows = []
    for i in range(4):
        word = "cat" if i < 2 else "dog"
        (root / "Plain" / f"book-{i}.txt").write_text(
            (f"{word} pet animal home family garden。\n" * 4), encoding="utf-8"
        )
        rows.append(
            {
                "filename": f"book-{i}.txt",
                "author_ja": f"Author {i // 2}",
                "title_ja": f"Book {i}",
                "genre": word,
                "year": 2000,
            }
        )
    pd.DataFrame(rows[::-1]).to_csv(root / "groups.csv", sep="\t", index=False)

    def tagger(text):
        return [
            SimpleNamespace(
                surface=word, feature=SimpleNamespace(lemma=word.lower(), pos2="一般")
            )
            for word in text.split()
        ]

    monkeypatch.setattr(gensim_lib, "get_tagger", lambda dictionary="NOVEL": tagger)
    return AppTest.from_file(str(APP), default_timeout=30).run()


def number(app, label):
    return next(widget for widget in app.number_input if widget.label == label)


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def train(app):
    for label, value in [
        ("Topics", 3),
        ("Passes", 1),
        ("Iterations", 10),
        ("Chunk size (tokens)", 10),
        ("Min chunk size (tokens)", 1),
        ("Min document frequency", 1),
        ("Max document frequency", 1.0),
    ]:
        number(app, label).set_value(value)
    return button(app, "Run custom analysis").click().run()


def test_course_button_runs_preset_and_keeps_advanced_edits_as_draft(lda_app):
    number(lda_app, "Topics").set_value(3)
    app = button(lda_app, "Run course analysis").click().run()
    assert not app.exception
    assert app.session_state["lda_result"][1].num_topics == 20
    completed_run = app.markdown[1].value
    assert "Quick exploration" in completed_run
    assert app.dataframe[0].value["Mean topic share"].sum() == pytest.approx(1)

    old_key = app.session_state["lda_result"][0]
    next(
        widget for widget in app.selectbox if widget.label == "Settings preset"
    ).select("Full corpus")
    button(app, "Apply preset").click().run()
    assert app.session_state["lda_result"][0] == old_key
    assert app.markdown[1].value == completed_run


def test_training_is_explicit_and_labels_survive_navigation(lda_app):
    assert not lda_app.exception
    assert "lda_result" not in lda_app.session_state
    app = train(lda_app)
    assert not app.exception
    assert not app.get("plotly_chart")
    assert not app.get("download_button")
    key, model, _, corpus, metadata, _, originals = app.session_state["lda_result"]
    assert model.num_topics == 3
    assert metadata["docid"].to_list() == list(range(len(corpus)))
    np.testing.assert_allclose(
        app.dataframe[1].value.groupby("topic_id").probability.sum(), 1, atol=1e-5
    )
    rendered_passages = [
        el.proto.body
        for el in app.get("html")
        if 'class="corpus-passage"' in el.proto.body
    ]
    assert len(rendered_passages) == 5
    probabilities = gensim_lib.create_dtm(
        key, model, 3, corpus, metadata["author"].to_list(), collapsed=False
    ).reset_index(drop=True)
    expected = probabilities[0].nlargest(5).index.tolist()
    assert rendered_passages == [
        f'<p lang="ja" class="corpus-passage">{escape("".join(originals[i]))}</p>'
        for i in expected
    ]
    number(app, "Topics").set_value(4).run()
    assert app.session_state["lda_result"][1].num_topics == 3
    app.text_input[0].set_value("Pets")
    button(app, "Save label").click().run()
    assert app.session_state["lda_labels"] == {0: "Pets"}
    assert app.dataframe[0].value.loc[0, "Label"] == "Pets"
    next(widget for widget in app.selectbox if widget.label == "Select topic").select(
        1
    ).run()
    assert app.session_state["lda_labels"] == {0: "Pets"}
    assert set(app.dataframe[1].value.topic_id) == {1}
    app.radio(key="lda_result_view").set_value("Explore").run()
    assert app.get("plotly_chart")
    downloads = app.get("download_button")
    assert {download.proto.label for download in downloads} == {
        "Download topic words",
        "Download document topics",
        "Download author topics",
        "Download genre topics",
        "Download topic labels",
    }
    assert all(download.proto.ignore_rerun for download in downloads)
    next(toggle for toggle in app.toggle if toggle.label == "Show PyLDAvis").set_value(
        True
    ).run()
    assert any(
        download.proto.label == "Download interactive PyLDAvis"
        for download in app.get("download_button")
    )
    app.text_area[0].set_value("CAT CAT CAT")
    button(app, "Infer topics").click().run()
    assert not app.exception
    inference = app.dataframe[-1].value
    assert list(inference.columns) == ["Topic", "Probability"]
    assert inference.Probability.sum() == pytest.approx(1, abs=1e-6)
    app.text_area[0].set_value("unknownword")
    button(app, "Infer topics").click().run()
    assert any("No vocabulary matches" in warning.value for warning in app.warning)
    assert not app.exception
    app.radio(key="lda_result_view").set_value("Overview").run()
    assert set(app.dataframe[1].value.topic_id) == {1}
    assert app.dataframe[0].value.loc[0, "Label"] == "Pets"


def test_failed_training_preserves_previous_model_and_sessions_are_isolated(lda_app):
    first = train(lda_app)
    first.text_input[0].set_value("Private label")
    button(first, "Save label").click().run()
    second = train(AppTest.from_file(str(APP), default_timeout=30).run())
    assert second.session_state["lda_labels"] == {}
    assert (
        second.session_state["lda_result"][1]
        is not first.session_state["lda_result"][1]
    )
    old_key = first.session_state["lda_result"][0]
    number(first, "Min document frequency").set_value(100)
    button(first, "Run custom analysis").click().run()
    assert not first.exception
    assert any("No vocabulary remains" in error.value for error in first.error)
    assert first.session_state["lda_result"][0] == old_key
    assert first.session_state["lda_labels"][0] == "Private label"


def test_presets_reset_labels_and_active_preprocessing(lda_app):
    app = lda_app
    next(
        widget for widget in app.selectbox if widget.label == "Settings preset"
    ).select("Quick exploration").run()
    button(app, "Apply preset").click().run()
    assert number(app, "Passes").value == 2
    assert "lda_result" not in app.session_state
    app = train(app)
    app.text_input[0].set_value("Pets")
    button(app, "Save label").click().run()
    button(app, "Run custom analysis").click().run()
    assert app.session_state["lda_labels"] == {0: "Pets"}
    app.radio(key="lda_result_view").set_value("Explore").run()
    button(app, "Reset labels").click().run()
    assert app.session_state["lda_labels"] == {}
    app.radio(key="lda_result_view").set_value("Overview").run()
    assert app.text_input[0].value == ""
    next(widget for widget in app.selectbox if widget.label == "Token form").select(
        "surface"
    )
    assert app.session_state["lda_preprocessing"]["lemma"] is True
    button(app, "Run custom analysis").click().run()
    assert app.session_state["lda_preprocessing"]["lemma"] is False
    assert not app.exception
