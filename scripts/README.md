# Model Build & Verification Scripts

- `requirements.txt` — Python dependencies (`scikit-learn`, `joblib`, `numpy`, `requests`) for fetching and exporting the `wizard-boxer` checkpoint.
- `build_bow.py` — Downloads `v3_r1_bow.joblib` + `v3_r1_bow_meta.json` into `../data/` (SHA-256 verified), prunes tiny near-zero weights (`|w| >= 0.15` by default), and writes `../extension/model/bow_v3.json.gz`.
- `verify_parity.py` — Runs sample texts through both the full 2.46M-feature Python pipeline and the JavaScript extension scorer (`../extension/engine/scorer.js`) to verify probability parity.
