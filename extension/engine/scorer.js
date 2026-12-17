/**
 * Local Bag-of-Words scorer powered by wizard-boxer (v3_r1_bow).
 *
 * How it works:
 *   1. Loads and decompresses `model/bow_v3.json.gz` once, then caches it in memory.
 *   2. Normalizes text the exact same way wizard-boxer does during training.
 *   3. Extracts word 1-2-grams and character `char_wb` 3-5-grams, weights them with
 *      sublinear TF-IDF + L2 normalization, and computes a logistic regression score.
 */

// Below this word count, short posts don't give enough features for a reliable score.
const MIN_RELIABLE_WORDS = 40;

// Long documents (> 380 words) are scored in overlapping 300-word windows, matching wizard-boxer.
const WINDOW_WORDS = 300;
const WINDOW_STRIDE = 250;
const LONG_DOC_THRESHOLD = 380;

// Weight the stronger 150M-parameter ModernBERT model higher than the linear BoW baseline.
export const NEURAL_ENSEMBLE_WEIGHT = 0.75;
export const BOW_ENSEMBLE_WEIGHT = 0.25;

// Cache the loaded model in memory so we only decompress bow_v3.json.gz once.
let cachedModelPromise = null;

function sigmoid(rawScore) {
  return 1 / (1 + Math.exp(-rawScore));
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Clean whitespace and Unicode ligatures for readable display in the UI.
 */
function cleanForDisplay(text) {
  return (text || "").normalize("NFKC").replace(/\s+/g, " ").trim();
}

/**
 * Neutral text cleanup matching wizard-boxer's `normalize_text(..., mask_digits=True, collapse_whitespace=True)`.
 */
export function normalizeForModel(text) {
  let out = (text || "").normalize("NFKC");
  out = out.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  out = out.replace(/([A-Za-z])-\s*\n\s*([a-z])/g, "$1$2");
  out = out.replace(/(?<=[A-Za-z\)"'])([.?!,;])(\d{1,3})(?=\s+[A-Z]|\s|$)/g, "$1");
  out = out.replace(/\[([^\]]+)\]\(_URL_\d+_\)/g, "$1");
  out = out.replace(/_URL_\d+_/g, "");
  out = out.replace(/([a-z])\.([A-Z][a-z])/g, "$1. $2");
  out = out.replace(/``/g, '"').replace(/''/g, '"');
  out = out.replace(/\u2018|\u2019/g, "'").replace(/\u201c|\u201d/g, '"');
  out = out.replace(/\d+(?:[.,]\d+)*/g, "0");
  return out.replace(/\s+/g, " ").trim();
}

/**
 * Build fast lookup tables from the raw exported JSON object.
 */
export function prepareModel(raw) {
  const wordIndex = new Map();
  for (let i = 0; i < raw.wordTerms.length; i++) {
    wordIndex.set(raw.wordTerms[i], i);
  }

  const charIndex = new Map();
  for (let i = 0; i < raw.charTerms.length; i++) {
    charIndex.set(raw.charTerms[i], i);
  }

  return {
    version: raw.version || "v3_r1_bow",
    release: raw.release || "",
    source: raw.source || "wizard-boxer",
    featureCount: raw.featureCount || (raw.wordTerms.length + raw.charTerms.length),
    intercept: raw.intercept,
    wordTerms: raw.wordTerms,
    wordIndex,
    wordIdf: Float32Array.from(raw.wordIdf),
    wordWeight: Float32Array.from(raw.wordWeight),
    charTerms: raw.charTerms,
    charIndex,
    charIdf: Float32Array.from(raw.charIdf),
    charWeight: Float32Array.from(raw.charWeight)
  };
}

/**
 * Load `model/bow_v3.json.gz` in the browser (or via fs/zlib when running tests in Node.js).
 */
export async function loadModel() {
  if (cachedModelPromise) return cachedModelPromise;

  cachedModelPromise = (async () => {
    if (typeof chrome !== "undefined" && chrome.runtime?.getURL) {
      const url = chrome.runtime.getURL("model/bow_v3.json.gz");
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch model (${resp.status})`);
      }
      const decompressedStream = resp.body.pipeThrough(new DecompressionStream("gzip"));
      const rawJson = await new Response(decompressedStream).json();
      return prepareModel(rawJson);
    }

    // Node.js fallback so we can run parity tests from the command line.
    const [{ readFileSync }, { gunzipSync }] = await Promise.all([
      import("node:fs"),
      import("node:zlib")
    ]);
    const gzPath = new URL("../model/bow_v3.json.gz", import.meta.url);
    const rawJson = JSON.parse(gunzipSync(readFileSync(gzPath)).toString("utf-8"));
    return prepareModel(rawJson);
  })();

  return cachedModelPromise;
}

/**
 * Count word 1-grams and 2-grams matching sklearn's `token_pattern="(?u)\\b\\w+\\b"` + `lowercase=True`.
 */
function countWordNgrams(text, wordIndex) {
  const tokens = text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
  const counts = new Map();

  for (let i = 0; i < tokens.length; i++) {
    const uni = tokens[i];
    const uniIdx = wordIndex.get(uni);
    if (uniIdx !== undefined) {
      counts.set(uniIdx, (counts.get(uniIdx) || 0) + 1);
    }

    if (i + 1 < tokens.length) {
      const bi = `${uni} ${tokens[i + 1]}`;
      const biIdx = wordIndex.get(bi);
      if (biIdx !== undefined) {
        counts.set(biIdx, (counts.get(biIdx) || 0) + 1);
      }
    }
  }
  return counts;
}

/**
 * Count character 3-5-grams inside word boundaries, matching sklearn's `CountVectorizer._char_wb_ngrams`.
 */
function countCharWbNgrams(text, charIndex) {
  const counts = new Map();
  const words = text.split(/\s+/).filter(Boolean);

  for (const rawWord of words) {
    const padded = ` ${rawWord} `;
    const len = padded.length;

    for (let n = 3; n <= 5; n++) {
      let offset = 0;
      const first = padded.slice(0, n);
      const firstIdx = charIndex.get(first);
      if (firstIdx !== undefined) {
        counts.set(firstIdx, (counts.get(firstIdx) || 0) + 1);
      }

      while (offset + n < len) {
        offset += 1;
        const gram = padded.slice(offset, offset + n);
        const gramIdx = charIndex.get(gram);
        if (gramIdx !== undefined) {
          counts.set(gramIdx, (counts.get(gramIdx) || 0) + 1);
        }
      }

      // Matches sklearn: if the word was shorter than n, stop before generating duplicate short n-grams.
      if (offset === 0) {
        break;
      }
    }
  }
  return counts;
}

/**
 * Compute L2-normalized sublinear TF-IDF dot product for one block (`word` or `char`).
 */
function scoreBlock(counts, idfs, weights, terms, kind) {
  if (counts.size === 0) {
    return { logit: 0, signals: [] };
  }

  const tfidfs = [];
  let normSq = 0;

  for (const [idx, count] of counts.entries()) {
    // Sublinear TF: 1 + ln(count)
    const tfidf = (1 + Math.log(count)) * idfs[idx];
    normSq += tfidf * tfidf;
    tfidfs.push([idx, count, tfidf]);
  }

  const norm = Math.sqrt(normSq) || 1;
  let logit = 0;
  const signals = [];

  for (const [idx, count, tfidf] of tfidfs) {
    const contribution = (tfidf / norm) * weights[idx];
    logit += contribution;

    if (contribution > 0.03) {
      signals.push({
        kind,
        rawTerm: terms[idx],
        term: kind === "char" ? `char "${terms[idx]}"` : terms[idx],
        count,
        weight: Number(contribution.toFixed(3))
      });
    }
  }

  return { logit, signals };
}

function scoreSingleChunk(normalizedText, model) {
  const wordCounts = countWordNgrams(normalizedText, model.wordIndex);
  const charCounts = countCharWbNgrams(normalizedText, model.charIndex);

  const wordRes = scoreBlock(wordCounts, model.wordIdf, model.wordWeight, model.wordTerms, "word");
  const charRes = scoreBlock(charCounts, model.charIdf, model.charWeight, model.charTerms, "char");

  const rawScore = model.intercept + wordRes.logit + charRes.logit;
  const probability = sigmoid(rawScore);

  const allSignals = [...wordRes.signals, ...charRes.signals];
  allSignals.sort((a, b) => b.weight - a.weight);

  return { probability, signals: allSignals };
}

export function makeWordWindows(words) {
  if (words.length <= LONG_DOC_THRESHOLD) {
    return [words.join(" ")];
  }

  const windows = [];
  for (let start = 0; start < words.length; start += WINDOW_STRIDE) {
    const end = start + WINDOW_WORDS;
    if (end >= words.length) {
      // Right-align the final window so it still gets a full 300 words of context.
      windows.push(words.slice(Math.max(0, words.length - WINDOW_WORDS)).join(" "));
      break;
    }
    windows.push(words.slice(start, end).join(" "));
  }
  return windows;
}

/**
 * Match wizard-boxer's k2 rule: 2nd-highest window on 3+ windows, max otherwise.
 */
export function aggregateWindowProbs(probs) {
  if (!probs || probs.length === 0) return 0;
  const sorted = [...probs].sort((a, b) => b - a);
  return sorted.length >= 3 ? sorted[1] : sorted[0];
}

/**
 * Find character spans in the readable display snippet for the strongest flagged word 1-2-grams.
 */
function findDisplayHighlights(displayText, signals) {
  const wordSignals = signals
    .filter((s) => s.kind === "word" && !/\b0\b/.test(s.rawTerm))
    .slice(0, 8);

  if (wordSignals.length === 0) return [];

  const spans = [];
  for (const sig of wordSignals) {
    // Allow flexible whitespace between words in a 2-gram.
    const patternText = sig.rawTerm.split(" ").map(escapeRegExp).join("\\s+");
    const regex = new RegExp(`\\b${patternText}\\b`, "gi");
    for (const match of displayText.matchAll(regex)) {
      spans.push({
        start: match.index,
        end: match.index + match[0].length,
        term: sig.rawTerm,
        weight: Number(sig.weight.toFixed(2))
      });
    }
  }

  if (spans.length === 0) return [];
  spans.sort((a, b) => a.start - b.start || a.end - b.end);

  const merged = [{ ...spans[0] }];
  for (let i = 1; i < spans.length; i++) {
    const prev = merged[merged.length - 1];
    const curr = spans[i];
    if (curr.start <= prev.end) {
      prev.end = Math.max(prev.end, curr.end);
      if (curr.weight > prev.weight) {
        prev.term = curr.term;
        prev.weight = curr.weight;
      }
    } else {
      merged.push({ ...curr });
    }
  }
  return merged;
}

export function getVerdict(probability) {
  if (probability >= 0.7) return "Strong AI signals";
  if (probability >= 0.4) return "Mixed signals";
  return "Low AI signals";
}

export async function scoreText(rawText, preloadedModel = null) {
  const model = preloadedModel || (await loadModel());
  const displaySnippet = cleanForDisplay(rawText);
  const modelText = normalizeForModel(rawText);

  const words = modelText ? modelText.split(/\s+/).filter(Boolean) : [];
  const wordCount = words.length;

  const windows = makeWordWindows(words);
  const windowResults = windows.map((w) => scoreSingleChunk(w, model));
  const windowProbs = windowResults.map((r) => r.probability);

  // Match wizard-boxer's k2 rule: 2nd-highest window on 3+ windows, max otherwise.
  const sorted = [...windowResults].sort((a, b) => b.probability - a.probability);
  const chosen = sorted.length >= 3 ? sorted[1] : sorted[0];

  const probability = Number(chosen.probability.toFixed(3));
  const topSignals = chosen.signals.slice(0, 6).map(({ term, count, weight }) => ({
    term,
    count,
    weight: Number(weight.toFixed(2))
  }));

  const engineLabel = model.release ? `${model.version} (${model.release})` : model.version;
  const engineDetail = `${model.source} ${model.release || ""} · ${model.version} (${model.featureCount.toLocaleString()} features)`.trim();

  return {
    probability,
    windowProbs,
    verdict: getVerdict(probability),
    wordCount,
    isShortText: wordCount < MIN_RELIABLE_WORDS,
    topSignals,
    highlights: findDisplayHighlights(displaySnippet, chosen.signals),
    snippet: displaySnippet,
    engine: engineLabel,
    engineShort: model.version,
    engineDetail
  };
}
