"""Compare Python wizard-boxer BoW predictions against the JavaScript extension scorer."""
from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "data" / "v3_r1_bow.joblib"

SAMPLES = [
    "hey tbh i have no clue why the build broke again lol, probably some weird path issue on windows.",
    "It is worth noting that the evolving landscape of artificial intelligence underscores the importance of fostering a nuanced approach.",
    "We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain unalienable Rights.",
    "In conclusion, leveraging modern frameworks not only streamlines development workflows but also serves as a testament to collaborative engineering.",
    "yeah i tried restarting edge and clearing the cache in 2026 — still nothing. gonna check the console logs in a bit.",
    "Rather than relying solely on traditional heuristics, this methodology enables teams to navigate complex challenges and unlock sustainable growth.",
]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    text = re.sub(r"(?<=[A-Za-z\)\"'])([.?!,;])(\d{1,3})(?=\s+[A-Z]|\s|$)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\(_URL_\d+_\)", r"\1", text)
    text = re.sub(r"_URL_\d+_", "", text)
    text = re.sub(r"([a-z])\.([A-Z][a-z])", r"\1. \2", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\d+(?:[.,]\d+)*", "0", text)
    return re.sub(r"\s+", " ", text).strip()


def run_js_scorer(texts: list[str]) -> list[dict]:
    js_code = (
        "import { scoreText } from './extension/engine/scorer.js';"
        "const inputs = JSON.parse(process.argv[1]);"
        "const out = [];"
        "for (const t of inputs) out.push(await scoreText(t));"
        "console.log(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code, json.dumps(texts)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def main() -> None:
    pipeline = joblib.load(MODEL_PATH)
    norm_samples = [normalize_text(s) for s in SAMPLES]
    py_probs = pipeline.predict_proba(norm_samples)[:, 1]
    js_results = run_js_scorer(SAMPLES)

    print(f"{'#':<3} {'Python':>8} {'JS':>8} {'Diff':>8}  {'Verdict':<18} Top Signals")
    print("-" * 80)
    max_diff = 0.0
    for i, (py_p, js_res) in enumerate(zip(py_probs, js_results), start=1):
        diff = abs(float(py_p) - float(js_res["probability"]))
        max_diff = max(max_diff, diff)
        signals = ", ".join(s["term"] for s in js_res["topSignals"][:3])
        print(f"{i:<3} {py_p:8.4f} {js_res['probability']:8.4f} {diff:8.4f}  {js_res['verdict']:<18} {signals}")

    print(f"\nMax probability delta (full 2.46M Python vs pruned 449K JS): {max_diff:.4f}")


if __name__ == "__main__":
    main()
