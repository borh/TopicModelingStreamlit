import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from topic_modeling_streamlit import cache_locks, public_analyses, security

APP_DIR = Path(__file__).resolve().parents[1] / "src/topic_modeling_streamlit"


@pytest.mark.parametrize(
    "headers,allowed",
    [
        ({}, False),
        ({"X-Topic-Client-IP": "133.1.0.0"}, True),
        ({"X-Topic-Client-IP": "133.1.255.255"}, True),
        ({"X-Topic-Client-IP": "133.2.0.1"}, False),
        ({"X-Topic-Client-IP": "::1"}, False),
        ({"X-Topic-Client-IP": "133.1.2.3, 203.0.113.1"}, False),
        ({"X-Forwarded-For": "133.1.2.3"}, False),
        ({"X-Topic-Client-IP": "203.0.113.1", "X-Forwarded-For": "133.1.2.3"}, False),
    ],
)
def test_public_access_requires_proxy_supplied_university_address(
    monkeypatch, headers, allowed
):
    monkeypatch.setenv("TOPIC_MODELING_PUBLIC", "1")
    monkeypatch.setattr(st, "context", SimpleNamespace(headers=headers))
    assert security.full_access() is allowed


def test_local_development_does_not_require_proxy(monkeypatch):
    monkeypatch.delenv("TOPIC_MODELING_PUBLIC", raising=False)
    assert security.full_access()


@pytest.mark.parametrize("app", ["bertopic", "gensim"])
def test_outside_visitors_see_published_results_without_compute_or_uploads(
    tmp_path, monkeypatch, app
):
    monkeypatch.chdir(tmp_path)
    topics = b"topic_id,label\n0,example\n"
    public_analyses.publish_analysis(app, "a" * 16, topics, {"topics": topics})
    monkeypatch.setenv("TOPIC_MODELING_PUBLIC", "1")
    at = AppTest.from_file(str(APP_DIR / f"{app}_app.py"), default_timeout=30).run()
    assert not at.exception
    assert at.dataframe[0].value.label.tolist() == ["example"]
    assert not at.get("file_uploader")
    assert not at.text_input
    assert not at.text_area
    assert not at.button
    assert len(at.get("download_button")) == 1
    assert list((tmp_path / "cache").glob("**/*")) == []


def test_public_cache_misses_never_compute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TOPIC_MODELING_PUBLIC", "1")
    at = AppTest.from_file(str(APP_DIR / "gensim_app.py"), default_timeout=30).run()
    assert not at.exception
    assert "No analyses" in at.info[-1].value
    assert not at.button
    for lock in (
        cache_locks.model_cache_lock(tmp_path / "model.lock"),
        cache_locks.device_compute_lock("cpu"),
    ):
        with pytest.raises(PermissionError), lock:
            pytest.fail("Public computation must not start")
    assert not (tmp_path / "model.lock").exists()


def test_publishing_is_explicit_bounded_and_atomic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    topics = b"topic_id,label\n0,example\n"
    public_analyses.publish_analysis("gensim", "a" * 16, topics, {"topics": topics})
    path = tmp_path / "published/gensim" / f"{'a' * 16}.json"
    assert path.stat().st_mode & 0o777 == 0o640
    original = path.read_bytes()
    public_analyses.publish_analysis("gensim", "a" * 16, topics, {"topics": topics})
    with pytest.raises(ValueError, match="already exists"):
        public_analyses.publish_analysis(
            "gensim", "a" * 16, topics, {"topics": b"changed"}
        )
    assert path.read_bytes() == original
    monkeypatch.setattr(public_analyses, "MAX_ANALYSIS_BYTES", 1)
    with pytest.raises(ValueError, match="10 MB"):
        public_analyses.publish_analysis("gensim", "a" * 16, topics, {})
    assert path.read_bytes() == original
    monkeypatch.setattr(public_analyses, "MAX_ANALYSIS_BYTES", 10000)
    monkeypatch.setattr(public_analyses, "MAX_ANALYSES", 1)
    with pytest.raises(ValueError, match="publication limit"):
        public_analyses.publish_analysis("gensim", "b" * 16, topics, {})
    with pytest.raises(ValueError, match="identifier"):
        public_analyses.publish_analysis("gensim", "../private", topics, {})
    monkeypatch.setenv("TOPIC_MODELING_PUBLIC", "1")
    with pytest.raises(PermissionError):
        public_analyses.publish_analysis("gensim", "a" * 16, topics, {})
    assert path.read_bytes() == original


def test_publishing_changed_labels_creates_a_separate_snapshot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = b"topic_id,label\n0,first\n"
    second = b"topic_id,label\n0,second\n"
    key = public_analyses.publish_analysis("bertopic", None, first, {"topics": first})
    other = public_analyses.publish_analysis(
        "bertopic", None, second, {"topics": second}
    )
    assert key != other
    assert (
        public_analyses.publish_analysis("bertopic", None, first, {"topics": first})
        == key
    )
    assert {path.stem for path in (tmp_path / "published/bertopic").glob("*.json")} == {
        key,
        other,
    }


def test_publication_never_replaces_a_target_created_during_commit(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    link = public_analyses.os.link

    def create_target_first(source, target):
        target.write_bytes(b"existing snapshot")
        link(source, target)

    monkeypatch.setattr(public_analyses.os, "link", create_target_first)
    key = "a" * 16
    with pytest.raises(ValueError, match="already exists"):
        public_analyses.publish_analysis("gensim", key, b"new snapshot", {})
    assert (
        tmp_path / "published/gensim" / f"{key}.json"
    ).read_bytes() == b"existing snapshot"


def test_ninth_request_waits_for_a_free_slot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    admitted = Barrier(9)
    release = Event()
    running = 0
    peak = 0

    def compute(user):
        nonlocal running, peak
        with cache_locks.model_cache_lock(tmp_path / f"{user}.lock"):
            running += 1
            peak = max(peak, running)
            if user < 8:
                admitted.wait(timeout=5)
                assert release.wait(timeout=5)
            running -= 1
        return user

    with ThreadPoolExecutor(max_workers=9) as pool:
        futures = [pool.submit(compute, user) for user in range(8)]
        admitted.wait(timeout=5)
        ninth = pool.submit(compute, 8)
        assert not ninth.done()
        release.set()
        assert [f.result(timeout=5) for f in [*futures, ninth]] == list(range(9))
    assert peak == 8


def test_ninth_request_is_refused_after_the_wait(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cache_locks, "SLOT_WAIT_SECONDS", 0.1)
    admitted = Barrier(9)
    release = Event()

    def compute(user):
        with (
            cache_locks.model_cache_lock(tmp_path / f"{user}.lock"),
            cache_locks.model_cache_lock(tmp_path / f"nested-{user}.lock"),
        ):
            admitted.wait(timeout=5)
            assert release.wait(timeout=5)
        return user

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(compute, user) for user in range(8)]
        try:
            admitted.wait(timeout=5)
            with (
                pytest.raises(ValueError, match="eight computation slots"),
                cache_locks.device_compute_lock("cpu"),
            ):
                pytest.fail("Ninth request must not start")
        finally:
            release.set()
        assert [future.result(timeout=5) for future in futures] == list(range(8))
    with cache_locks.device_compute_lock("cpu"):
        pass


def test_input_and_disk_limits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    security.validate_text("x" * security.MAX_TEXT_CHARS)
    with pytest.raises(ValueError, match="characters"):
        security.validate_text("x" * (security.MAX_TEXT_CHARS + 1))
    with pytest.raises(ValueError, match="bytes"):
        security.validate_upload(b"x" * (security.MAX_UPLOAD_BYTES + 1))
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/model").write_bytes(b"x" * 10)
    monkeypatch.setattr(security, "MAX_CACHE_BYTES", 10)
    with pytest.raises(ValueError, match="cache is full"):
        security.check_cache_capacity(1)


def test_csv_exports_escape_formulas_without_changing_numeric_values():
    table = pd.DataFrame(
        {
            "=header": [
                '=HYPERLINK("https://example.invalid")',
                " +1",
                "@SUM(1)",
                "normal",
            ],
            "value": [-1, 0, 0.25, 1],
        }
    )
    rows = list(csv.reader(io.StringIO(security.csv_bytes(table).decode())))
    assert rows[0][0] == "'=header"
    assert [row[0] for row in rows[1:]] == [
        '\'=HYPERLINK("https://example.invalid")',
        "' +1",
        "'@SUM(1)",
        "normal",
    ]
    assert [row[1] for row in rows[1:]] == ["-1.0", "0.0", "0.25", "1.0"]


def test_read_only_viewer_denies_computation_even_for_campus_clients(monkeypatch):
    monkeypatch.setenv("TOPIC_MODELING_READ_ONLY", "1")
    monkeypatch.setattr(
        st, "context", SimpleNamespace(headers={"X-Topic-Client-IP": "133.1.2.3"})
    )
    assert not security.full_access()
    with pytest.raises(PermissionError):
        security.require_compute_access()


def test_lightweight_viewer_does_not_import_model_libraries(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    monkeypatch.chdir(tmp_path)
    topics = b"topic_id,label\n0,NA\n"
    public_analyses.publish_analysis("gensim", "a" * 16, topics, {"topics": topics})
    code = """
import sys
from streamlit.testing.v1 import AppTest
app = AppTest.from_file(sys.argv[1], default_timeout=20).run()
assert not app.exception
assert app.dataframe[0].value.label.tolist() == ['NA']
assert 'torch' not in sys.modules
assert 'gensim' not in sys.modules
assert 'bertopic' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code, str(APP_DIR / "public_analyses.py")],
        check=True,
        env={
            **os.environ,
            "TOPIC_MODELING_READ_ONLY": "1",
            "TOPIC_MODELING_APP": "gensim",
        },
    )
