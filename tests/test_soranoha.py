import csv
import hashlib

import pytest

from topic_modeling_streamlit import data_lib


def corpus(root):
    texts = root / "texts"
    texts.mkdir(parents=True)
    text = "坂を上る。海を見る。\n坂を下る。"
    (texts / "work.txt").write_text(text, encoding="utf-8")
    row = {
        "filename": "work.txt",
        "author_ja": "作者",
        "title_ja": "作品",
        "selection_label": "high",
        "year_as_recorded": "",
        "ndc": "NDC 913",
        "source_url": "https://soranoha.org/works/000001_000001/",
        "reader": "https://soranoha.org/works/000001_000001/read",
        "identifier": "000001_000001",
        "release": "a" * 64,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    with (root / "works.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    return row


def test_soranoha_chunks_preserve_work_provenance_and_selection(tmp_path):
    from topic_modeling_streamlit.soranoha import load_soranoha_corpus

    class Characters:
        def __init__(self, **kwargs):
            self.tokenizer = self

        def tokenize(self, text):
            return list(text)

    root = tmp_path / "soranoha-selection"
    row = corpus(root)
    (root / "texts" / "unselected.txt").write_text("選択外の作品。")
    metadata, identity = load_soranoha_corpus(root)
    docs, chunks = data_lib.create_corpus_core(
        metadata,
        "Japanese",
        7,
        1,
        0,
        "test",
        "test",
        Characters,
        text_dir=root / "texts",
    )
    assert docs == ["坂を上る。海を", "見る。", "坂を下る。"]
    assert chunks["identifier"].to_list() == [row["identifier"]] * 3
    assert chunks["plaintext_sha256"].to_list() == [row["sha256"]] * 3
    assert chunks["selection_label"].to_list() == ["high"] * 3
    assert chunks["genre"].to_list() == ["NDC 913"] * 3
    assert chunks["year"].to_list() == [None] * 3
    assert chunks["chunk_index"].to_list() == [0, 1, 2]
    assert chunks["reader"].to_list() == [row["reader"]] * 3
    assert len(identity) == 64
    path = root / "works.csv"
    path.write_text(path.read_text().replace("high", "low"))
    assert load_soranoha_corpus(root)[1] != identity


@pytest.mark.parametrize("change", ["text", "missing", "duplicate", "path"])
def test_soranoha_rejects_changed_or_ambiguous_sources(tmp_path, change):
    from topic_modeling_streamlit.soranoha import load_soranoha_corpus

    corpus(tmp_path)
    manifest = tmp_path / "works.csv"
    if change == "text":
        (tmp_path / "texts/work.txt").write_text("改変した本文。")
    elif change == "missing":
        (tmp_path / "texts/work.txt").unlink()
    elif change == "duplicate":
        with manifest.open("a") as f:
            f.write(manifest.read_text().splitlines()[1] + "\n")
    else:
        manifest.write_text(manifest.read_text().replace("work.txt", "../work.txt"))
    with pytest.raises(ValueError):
        load_soranoha_corpus(tmp_path)
