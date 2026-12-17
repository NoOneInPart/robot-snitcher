![icon](extension/icons/icon.svg)
# Robot Snitcher

> *"The tortoise lays on its back, its belly baking in the hot sun, beating its legs trying to turn itself over, but it can't. Not without your help. But you're not helping."*
> — *Voight-Kampff*

A funny little Chromium extension that lets you select text on the web and analyze it for any traces of being written by an AI. It all runs on-device and is surprisngly lightweight.

Detection engines:
- **Bag-of-Words (default):** Word 1–2-gram + `char_wb` 3–5-gram TF-IDF + Logistic Regression from [benjamin-recht/wizard-boxer](https://github.com/benjamin-recht/wizard-boxer) (`v3_r1_bow`) for instant word/punctuation scoring.
- **Neural + 75/25 Ensemble (optional):** 8-bit quantized [`ModernBERT-base`](https://huggingface.co/answerdotai/ModernBERT-base) ONNX converted at [ddimmery/wizard-boxer-v3](https://huggingface.co/ddimmery/wizard-boxer-v3), running in a background Web Worker to evaluate full passage context, blend a 75% Neural / 25% BoW score, and highlight AI-leaning clauses.

**Allergy Notice:** This project contains executable instructions that have been reconstituted by a large language model (Gemini 4 Hydrogen). ok it pretty much did all the hard work all i did was tell it to tweak things i'm sorry

<img src="screenshot.png" alt="screenshot" width="480" />

## Project Structure

```text
robot-snitcher/
├── extension/          # Unpacked Chrome/Edge extension (load THIS folder in browser)
│   ├── manifest.json
│   ├── background.js   # Registers right-click context menu & opens side panel
│   ├── engine/
│   │   ├── scorer.js        # Local Bag-of-Words TF-IDF + Logistic Regression scorer
│   │   ├── neural_worker.js # Web Worker running quantized ModernBERT (ddimmery/wizard-boxer-v3)
│   │   └── neural_head.js   # Safetensors linear head parser & mean-pool scorer
│   ├── model/               # Generated bow_v3.json.gz (built via scripts/build_bow.py)
│   ├── vendor/              # Bundled Transformers.js & ONNX WASM (built via npm run build:vendor)
│   ├── sidepanel/      # Side panel UI (HTML/CSS/JS)
│   └── icons/          # Extension icons
├── scripts/            # Python scripts to download & export wizard-boxer weights
└── data/               # Gitignored folder for raw .joblib checkpoints
```

## Build Model Weights & Try Locally

1. Create a Python virtual environment and install script dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r scripts\requirements.txt
   ```
2. Download and export `wizard-boxer`'s BoW weights into `extension/model/bow_v3.json.gz`:
   ```powershell
   .\.venv\Scripts\python.exe scripts\build_bow.py
   ```
3. Copy the local Transformers.js + ONNX Runtime Web WASM assets into `extension/vendor/`:
   ```powershell
   npm install
   npm run build:vendor
   ```
4. Open `chrome://extensions` (Chrome) or `edge://extensions` (Edge), enable **Developer mode**, click **Load unpacked**, and select the `extension/` folder.
5. Highlight any paragraph on a webpage, right-click, and choose **Check for robots**. Click **Perform neural analysis** in the side panel for the on-device ModernBERT ensemble check (which downloads and caches the ~150 MB quantized ONNX weights on first run).

> Model weights and bundled runtime files are excluded from Git and must be manually downloaded/built using the steps above.

## How Does It Work? (Presented by Gemini 4 Hydrogen)

<details>
<summary><strong>Bag-of-Words: How the Detector Reads Text</strong></summary>

Imagine walking up to a science museum exhibit with a magnifying glass, a scissor, a paper shredder, and a giant balance scale. Instead of reading your text like a person—understanding stories, jokes, or grammar—the **Bag-of-Words** exhibit treats writing purely like a pile of puzzle pieces.

1. **The Clean-Up Station (Normalizing & Why Dates Count as "Cheating")**
   First, the text passes under a stamper that straightens curly quotes, tidies stray spaces, and turns every number (like `2026`) into `0`.
   - *Why is spotting a date considered cheating?* To guarantee the "human" training examples weren't secretly written by ChatGPT, `wizard-boxer` only pulled human text published **before November 2022**. Meanwhile, its AI examples were generated later—so they naturally mention things like `2024` or `2026`. If numbers were left untouched, a lazy detector could score 99% on benchmarks just by memorizing *"2024 = AI, 2019 = Human"* instead of learning writing style—and then falsely flag any human today who writes *"happy 2026!"* Masking every digit to `0` blocks that shortcut.

2. **The Window Slicer (For Long Essays)**
   If you drop in a long article (over 380 words), the scissor is used to cut it into overlapping **300-word snapshots**. Instead of letting one suspicious paragraph convict a whole essay, it looks at the *second-most* suspicious snapshot when there are three or more.

3. **The Two Shredders (Words & Tiny Character Clues)**
   Next, your snippet goes through two shredders at once, dumping pieces into two separate bins:
   - **Bin 1 — Word 1- and 2-word tiles:** Lowercases everything and cuts out single words and two-word pairs (so `"rather than"` becomes `"rather"`, `"than"`, and `"rather than"`).
   - **Bin 2 — Character 3-to-5-letter tiles:** Case-sensitive! It slices inside each word (with a space padded on each end) to catch tiny punctuation and rhythm habits—like `"—th"` or `"s, "`—that normal word counters throw away.

4. **The Rarity Magnifier & Equalizer (TF-IDF + L2 Scaling)**
   Not every tile in a bin gets the same size marble—each bin weighs its tiles in three quick passes:
   - **Diminishing returns (`1 + ln(count)`):** Seeing `"moreover"` once scores `1.0`, seeing it 3 times scores `~2.1`, and seeing it 10 times scores `~3.3`. That stops one repeated pet word from hijacking the whole calculation.
   - **Rarity boost (`IDF`, Inverse Document Frequency):** Each tile has a pre-measured rarity score from the training library. Ultra-common glue words appear in almost every document (low IDF), while rarer phrasing or punctuation combos appear in far fewer (higher IDF)—hushing generic filler and magnifying distinctive habits.
   - **Size equalizer (`L2 normalization`):** Each bin rescales all its tile weights so their combined "energy" (`sqrt(sum of squares)`) equals `1.0`. Without this, a 300-word essay would dump 10× more tiles than a 30-word tweet and look more extreme just for being longer; normalizing each bin keeps short and long text on the same scale and stops either bin from drowning out the other.

5. **The Giant Balance Scale (Logistic Regression → `0%–100%`)**
   In the exhibit's memory sit **449,469 learned clues** exported from [`wizard-boxer`](https://github.com/benjamin-recht/wizard-boxer). (The original checkpoint actually holds ~2.46 million clues, mostly tiny near-zero weights; trimming the weakest ones shrinks the browser download from ~41 MB to ~3.4 MB with almost no change in scores.)
   - **Adding up the weights:** During training on ~69,000 paired human/AI documents, the model assigned every clue a positive weight (*AI-leaning*, e.g. `"rather than"`, `"—th"`) or a negative weight (*Human-leaning*, e.g. `"of the"`, `" - "`). Each matching tile drops `normalized_TFIDF × weight` onto the balance scale.
   - **Starting tilt (`intercept = -1.57`):** Before any tiles land, the scale starts slightly tilted toward *"Human"* (about `17%` if zero clues match).
   - **The S-curve dial (`sigmoid`):** The total tilt goes through `1 / (1 + e^-score)`, a smooth S-shaped dial that turns any negative-to-positive total into `0%–100%` without ever spilling over.
   - **Showing its work:** The strongest positive clues appear as chips under **Top detected signals**, and the top flagged word phrases light up inside **Analyzed text** (skipping tiny 3–5-letter character fragments so the whole paragraph doesn't turn yellow).

*(And why the big disclaimers on short posts? With only a handful of words, only a few tiles land on the scale—so a single formal phrase or stray comma can tip the needle!)*

</details>

<details>
<summary><strong>Neural Model &amp; 75/25 Ensemble: How ModernBERT Reads Context</strong></summary>

Walk over to the next hall of the museum and you'll find a much bigger machine: an **on-device 150-million-parameter Transformer** ([`ModernBERT-base`](https://huggingface.co/answerdotai/ModernBERT-base), fine-tuned by `wizard-boxer` and converted to 8-bit quantized ONNX at [`ddimmery/wizard-boxer-v3`](https://huggingface.co/ddimmery/wizard-boxer-v3)). Unlike the Bag-of-Words shredder next door, this exhibit doesn't chop up isolated words and forget their order—it reads the whole passage together in a **separate workshop room** (a background Web Worker) so the browser UI never freezes while it thinks.

1. **Same Clean-Up & Window Slicer (No Cheating on Dates)**
   Before entering the machine, your text goes through the exact same date-masking stamper (`2026` → `0`) and **300-word window slicer** (capped at `512` tokens per snapshot). Using identical snapshots ensures the neural model and Bag-of-Words are looking at the exact same slices of text.

2. **The Subword Chisel (`Tokenizer`)**
   Instead of whole words, ModernBERT breaks text into **subword pieces** (`"reshaped"` becomes `" resh"` + `"aped"`, `"opportunities"` stays `" opportunities"`), framed by invisible `[CLS]` and `[SEP]` bookends. That way, even unfamiliar slang, typos, or newly coined tech jargon can be broken into familiar puzzle pieces.

3. **The 22-Room Echo Chamber (Self-Attention Layers)**
   Here is where the magic—and the mystery—happens:
   - Each token piece starts as a **768-number coordinates list** (a point in 768-dimensional meaning-space).
   - The tokens walk through **22 stacked self-attention layers**. In every room, each token "looks around" at all its neighbors—so `"bank"` next to `"river"` moves toward water, while `"the"` inside a polished corporate sentence starts carrying the overall rhythm and formality of the whole clause.
   - Because the browser version runs in **8-bit quantized ONNX (`q8`)** via WebAssembly (`~150 MB` cached locally after your first click), all 22 rooms fit comfortably in laptop RAM instead of needing a data-center GPU—at the small trade-off that 8-bit rounding can nudge borderline scores slightly compared to full 32-bit PyTorch.

4. **The Group Average & Final Gauge (`Mean Pooling` + `head.safetensors`)**
   After Room 22, every token in the window has been updated with context from the entire passage. Now the machine needs a single verdict:
   - **Mean Pooling:** It averages all token vectors together into **one single 768-number summary vector** representing the passage's overall texture.
   - **The Linear Probe (`head.safetensors`):** That 768-number summary is multiplied against 768 learned weights plus a tiny bias (`+0.023`), then fed through the same **S-curve `sigmoid` dial** to output `0%–100%`.

5. **The 75 / 25 Jury Vote (Weighted Ensemble)**
   Because `ModernBERT` understands sentence flow and subtle phrasing even when obvious buzzwords are absent (like a passage where Bag-of-Words guesses `4%` while ModernBERT sees `99%`), the extension gives **ModernBERT 75% of the vote** and **Bag-of-Words 25%**, blended per 300-word window and aggregated with the `k2` rule (second-highest window on 3+ windows).

6. **How It Lights Up Clauses (Per-Token Projection)**
   How can a 22-layer neural network show *which parts* of the text triggered it? Because averaging tokens first and taking a dot product afterward is mathematically identical to scoring **each token individually** (`token_vector · head_weight / total_tokens`) and summing them up!
   - The extension groups tokens back into whole **clauses and sentences** (splitting at `.`, `!`, `?`, `;`, `—`) and computes each clause's average push toward AI.
   - Clauses above `0` light up in **soft sky-blue** (dashed underline) or **strong cobalt blue** (above the passage's average positive clause)—and anywhere a clause overlaps with a Bag-of-Words keyword match, the two colors blend into **purple**.
   - Hovering over any highlight reveals the exact breakdown (`BoW` word weight vs. `Neural` per-token push) behind that span.

</details>

## License & Attribution

This repository's code is released under the [MIT License](LICENSE).

- Detection models and preprocessing follow [benjamin-recht/wizard-boxer](https://github.com/benjamin-recht/wizard-boxer) (code and Bag-of-Words weights: MIT; fine-tuned `ModernBERT-base` weights derived from [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) by Answer.AI and LightOn: Apache-2.0).
- Browser ONNX weights are loaded from [ddimmery/wizard-boxer-v3](https://huggingface.co/ddimmery/wizard-boxer-v3) (Apache-2.0) via [`@huggingface/transformers`](https://github.com/huggingface/transformers.js) (Apache-2.0).
