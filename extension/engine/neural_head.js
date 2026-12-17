/**
 * Helpers for parsing `head.safetensors`, scoring ModernBERT hidden states,
 * and mapping token projections back to clause-level highlights and chip snippets.
 */

const SPECIAL_TOKENS = new Set(["[CLS]", "[SEP]", "[PAD]", "<s>", "</s>"]);

const EDGE_STOPWORDS = new Set([
  "the", "and", "to", "of", "in", "a", "an", "was", "is", "are", "were",
  "at", "me", "my", "so", "with", "from", "it", "its", "has", "have", "had",
  "can", "on", "for", "as", "by", "that", "this", "or", "be", "but", "not",
  "also", "there", "their", "they", "we", "you", "i"
]);

// Convert an IEEE-754 float16 bit pattern (uint16) to a standard JS number.
function float16ToNumber(bits) {
  const sign = (bits & 0x8000) ? -1 : 1;
  const exp = (bits >> 10) & 0x1f;
  const frac = bits & 0x03ff;

  if (exp === 0) {
    return sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) {
    return frac ? NaN : sign * Infinity;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

function readTensorAsFloat32(bytes, headerEnd, meta) {
  const [start, end] = meta.data_offsets;
  const byteOffset = headerEnd + start;
  const byteLength = end - start;
  const view = new DataView(bytes.buffer, bytes.byteOffset + byteOffset, byteLength);

  if (meta.dtype === "F32") {
    const out = new Float32Array(byteLength / 4);
    for (let i = 0; i < out.length; i++) {
      out[i] = view.getFloat32(i * 4, true);
    }
    return out;
  }

  if (meta.dtype === "F16") {
    const out = new Float32Array(byteLength / 2);
    for (let i = 0; i < out.length; i++) {
      out[i] = float16ToNumber(view.getUint16(i * 2, true));
    }
    return out;
  }

  throw new Error(`Unsupported safetensors dtype: ${meta.dtype}`);
}

/**
 * Parse `head.safetensors` into `{ weight: Float32Array(768), bias: number }`.
 */
export function parseSafetensorsHead(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(view.getBigUint64(0, true));
  const headerEnd = 8 + headerLength;

  const headerJson = new TextDecoder("utf-8").decode(bytes.subarray(8, headerEnd));
  const header = JSON.parse(headerJson);

  const weight = readTensorAsFloat32(bytes, headerEnd, header["head.weight"]);
  const biasArr = readTensorAsFloat32(bytes, headerEnd, header["head.bias"]);
  return { weight, bias: biasArr[0] };
}

/**
 * Find the single strongest 2-3 word snippet inside a clause for compact UI chips.
 */
function pickPeakPhraseFromClause(tokens, contribs) {
  const words = [];
  let current = null;

  for (let i = 0; i < tokens.length; i++) {
    const raw = tokens[i];
    const trimmed = raw.trim();
    if (!/[\p{L}\p{N}]/u.test(trimmed)) {
      if (current) {
        words.push(current);
        current = null;
      }
      continue;
    }

    if (/^\s/.test(raw) || !current) {
      if (current) words.push(current);
      current = { text: trimmed, sum: contribs[i], count: 1 };
    } else {
      current.text += trimmed;
      current.sum += contribs[i];
      current.count += 1;
    }
  }
  if (current) words.push(current);

  if (words.length <= 3) {
    return words.map((w) => w.text).join(" ");
  }

  let best = null;
  for (let i = 0; i < words.length; i++) {
    for (const len of [2, 3]) {
      if (i + len > words.length) continue;
      const slice = words.slice(i, i + len);
      if (EDGE_STOPWORDS.has(slice[0].text.toLowerCase()) ||
          EDGE_STOPWORDS.has(slice[len - 1].text.toLowerCase())) {
        continue;
      }
      const avg = slice.reduce((acc, w) => acc + w.sum / w.count, 0) / len;
      if (!best || avg > best.avg) {
        best = { text: slice.map((w) => w.text).join(" "), avg };
      }
    }
  }

  return best ? best.text : words.slice(0, 3).map((w) => w.text).join(" ");
}

/**
 * Group non-special tokens into clauses/sentences (split on `.`, `!`, `?`, `;`, `—`)
 * and score each clause by its mean token contribution.
 */
function extractNeuralClauses(tokenStrings, tokenContrib) {
  const clauses = [];
  let rawParts = [];
  let contribParts = [];

  const flushClause = () => {
    const text = rawParts.join("").trim();
    if (text && /[\p{L}]{2,}/u.test(text) && contribParts.length >= 2) {
      const mean = contribParts.reduce((a, b) => a + b, 0) / contribParts.length;
      if (mean > 0) {
        clauses.push({
          text,
          score: Number(mean.toFixed(4)),
          peakPhrase: pickPeakPhraseFromClause(rawParts, contribParts)
        });
      }
    }
    rawParts = [];
    contribParts = [];
  };

  for (let i = 0; i < tokenStrings.length; i++) {
    const raw = tokenStrings[i];
    if (!raw || SPECIAL_TOKENS.has(raw)) continue;

    rawParts.push(raw);
    contribParts.push(tokenContrib[i]);

    if (/[.!?;—]/.test(raw)) {
      flushClause();
    }
  }
  flushClause();

  if (clauses.length === 0) {
    return { clauses: [], chipPhrases: [] };
  }

  const avgScore = clauses.reduce((acc, c) => acc + c.score, 0) / clauses.length;
  const annotated = clauses.map((c) => ({
    text: c.text,
    score: c.score,
    level: c.score >= avgScore ? "strong" : "soft"
  }));

  const chipPhrases = [...clauses]
    .sort((a, b) => b.score - a.score)
    .map((c) => ({ phrase: c.peakPhrase, score: Number(c.score.toFixed(3)) }))
    .filter((item, idx, arr) =>
      item.phrase && arr.findIndex((x) => x.phrase.toLowerCase() === item.phrase.toLowerCase()) === idx
    )
    .slice(0, 6);

  return { clauses: annotated, chipPhrases };
}

/**
 * Mean-pool `last_hidden_state` across sequence tokens, apply the linear head,
 * and return `{ probability, clauses, chipPhrases }` when `probability >= 0.4`.
 */
export function scoreHiddenState(lastHiddenState, head, tokenStrings = null) {
  const [, seqLen, hiddenSize] = lastHiddenState.dims;
  const data = lastHiddenState.data;
  const tokenContrib = new Float32Array(seqLen);

  let logit = head.bias;
  for (let t = 0; t < seqLen; t++) {
    const rowOffset = t * hiddenSize;
    let dot = 0;
    for (let d = 0; d < hiddenSize; d++) {
      dot += data[rowOffset + d] * head.weight[d];
    }
    const contribution = dot / seqLen;
    tokenContrib[t] = contribution;
    logit += contribution;
  }

  const probability = 1 / (1 + Math.exp(-logit));
  if (!tokenStrings || probability < 0.4) {
    return { probability, clauses: [], chipPhrases: [] };
  }

  const { clauses, chipPhrases } = extractNeuralClauses(tokenStrings, tokenContrib);
  return { probability, clauses, chipPhrases };
}
