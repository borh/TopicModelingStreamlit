import hashlib
import re
from pathlib import Path

import polars as pl

SORANOHA_DIR = Path("soranoha-selection")


def load_soranoha_corpus(root: Path = SORANOHA_DIR) -> tuple[pl.DataFrame, str]:
    manifest = root / "works.csv"
    try:
        data = manifest.read_bytes()
        metadata = pl.read_csv(data, infer_schema=False)
        required = {
            "filename",
            "author_ja",
            "title_ja",
            "year_as_recorded",
            "identifier",
            "release",
            "sha256",
            "source_url",
            "reader",
            "selection_label",
        }
        if not required.issubset(metadata.columns) or metadata.is_empty():
            raise ValueError("Soranoha works.csv is empty or missing required columns.")
        if (
            metadata["filename"].n_unique() != metadata.height
            or metadata["identifier"].n_unique() != metadata.height
            or metadata["release"].n_unique() != 1
        ):
            raise ValueError(
                "Soranoha works.csv must identify unique works from one release."
            )
        for row in metadata.iter_rows(named=True):
            name = row["filename"]
            if (
                not name
                or Path(name).name != name
                or "/" in name
                or "\\" in name
                or not name.endswith(".txt")
                or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"] or "")
                or not re.fullmatch(r"[a-f0-9]{64}", row["release"] or "")
                or not row["identifier"]
            ):
                raise ValueError("Invalid Soranoha filename, work ID or hash.")
            text = (root / "texts" / name).read_bytes()
            if hashlib.sha256(text).hexdigest() != row["sha256"]:
                raise ValueError(
                    f"Soranoha text differs from its recorded hash: {name}"
                )
            text.decode("utf-8")
    except (OSError, UnicodeError, pl.exceptions.PolarsError) as error:
        raise ValueError(f"Unable to read the Soranoha selection: {error}") from error
    metadata = metadata.rename(
        {
            "author_ja": "author",
            "title_ja": "title",
            "year_as_recorded": "year",
            "sha256": "plaintext_sha256",
            "source_url": "source",
        }
    )
    metadata = metadata.with_columns(
        pl.col("year").cast(pl.Int64, strict=False),
        (
            pl.col("ndc").fill_null("unclassified")
            if "ndc" in metadata.columns
            else pl.lit("unclassified")
        ).alias("genre"),
    )
    return metadata, hashlib.sha256(data).hexdigest()
