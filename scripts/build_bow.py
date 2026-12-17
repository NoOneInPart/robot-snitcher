"""Download and export wizard-boxer's Bag-of-Words model for the browser extension.

What this script does:
  1. Downloads `v3_r1_bow.joblib` (~40.8 MB) and its metadata into `../data/` (gitignored).
  2. Verifies the SHA-256 checksum so the downloaded pickle is authentic.
  3. Extracts the word (1-2 gram) and char_wb (3-5 gram) TF-IDF vocabularies + LogisticRegression weights.
  4. Prunes tiny weights below `--min-weight` (default 0.15) to keep the extension bundle small & fast.
  5. Writes a gzipped JSON file to `../extension/model/bow_v3.json.gz` that Chrome/Edge can stream-decompress natively.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DEFAULT_OUT = ROOT / "extension" / "model" / "bow_v3.json.gz"

MODEL_URL = "https://github.com/benjamin-recht/wizard-boxer/releases/download/v0.3.1/v3_r1_bow.joblib"
META_URL = "https://github.com/benjamin-recht/wizard-boxer/releases/download/v0.3.1/v3_r1_bow_meta.json"
MODEL_SHA256 = "85ad46cb66fbc3cfad0ab6621d52c327cf7075da9c0e3b154835efaa19306ee0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    if dest.exists():
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            print(f"Using cached {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
            return
        print(f"Checksum mismatch for {dest.name}; re-downloading...")

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    if expected_sha256:
        actual = sha256_file(dest)
        if actual != expected_sha256:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}: {actual} != {expected_sha256}")
    print(f"Saved {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")


def extract_block(vectorizer, weights: np.ndarray, min_weight: float) -> tuple[list[str], list[float], list[float]]:
    """Invert a sklearn vocabulary dict and keep only features with |weight| >= min_weight."""
    vocab_size = len(vectorizer.vocabulary_)
    terms_by_index = [""] * vocab_size
    for term, idx in vectorizer.vocabulary_.items():
        terms_by_index[idx] = term

    kept_indices = np.flatnonzero(np.abs(weights) >= min_weight)
    idf = vectorizer.idf_

    terms = [terms_by_index[i] for i in kept_indices]
    idfs = [round(float(idf[i]), 4) for i in kept_indices]
    coefs = [round(float(weights[i]), 4) for i in kept_indices]
    return terms, idfs, coefs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build browser-ready BoW weights from wizard-boxer.")
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.15,
        help="Drop features with |weight| below this threshold (default: 0.15).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output gzipped JSON path (default: {DEFAULT_OUT}).",
    )
    args = parser.parse_args()

    model_path = DATA_DIR / "v3_r1_bow.joblib"
    meta_path = DATA_DIR / "v3_r1_bow_meta.json"

    download_file(META_URL, meta_path)
    download_file(MODEL_URL, model_path, expected_sha256=MODEL_SHA256)

    print("Loading checkpoint...")
    pipeline = joblib.load(model_path)
    union = pipeline.named_steps.get("features") or pipeline.steps[0][1]
    clf = pipeline.named_steps.get("clf") or pipeline.steps[-1][1]

    word_vec = union.transformer_list[0][1]
    char_vec = union.transformer_list[1][1]
    n_word = len(word_vec.vocabulary_)

    all_weights = clf.coef_[0]
    word_weights = all_weights[:n_word]
    char_weights = all_weights[n_word:]

    word_terms, word_idf, word_coef = extract_block(word_vec, word_weights, args.min_weight)
    char_terms, char_idf, char_coef = extract_block(char_vec, char_weights, args.min_weight)

    release_tag = MODEL_URL.split("/download/")[1].split("/")[0]
    total_kept = len(word_terms) + len(char_terms)

    payload = {
        "version": model_path.stem,
        "release": release_tag,
        "source": "benjamin-recht/wizard-boxer",
        "featureCount": total_kept,
        "minWeight": args.min_weight,
        "intercept": round(float(clf.intercept_[0]), 5),
        "wordTerms": word_terms,
        "wordIdf": word_idf,
        "wordWeight": word_coef,
        "charTerms": char_terms,
        "charIdf": char_idf,
        "charWeight": char_coef,
    }

    raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wb", compresslevel=6) as f:
        f.write(raw_bytes)

    gz_bytes = args.out.stat().st_size
    print(
        f"Exported {total_kept:,} features (word={len(word_terms):,}, char={len(char_terms):,}) "
        f"with |w| >= {args.min_weight}"
    )
    print(f"Raw JSON: {len(raw_bytes) / 1e6:.2f} MB -> Gzipped: {gz_bytes / 1e6:.2f} MB at {args.out}")


if __name__ == "__main__":
    main()
