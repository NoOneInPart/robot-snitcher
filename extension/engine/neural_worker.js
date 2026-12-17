/**
 * Web Worker for running the community ONNX ModernBERT model (`ddimmery/wizard-boxer-v3`)
 * off the UI thread so the side panel and Material 3 loading animation stay smooth.
 */
import { AutoModel, AutoTokenizer, env } from "../vendor/transformers.bundle.js";
import { parseSafetensorsHead, scoreHiddenState } from "./neural_head.js";
import { aggregateWindowProbs, makeWordWindows, normalizeForModel } from "./scorer.js";

const MODEL_ID = "ddimmery/wizard-boxer-v3";
const MODEL_DTYPE = "q8";
const HEAD_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/head.safetensors`;
const HEAD_CACHE_NAME = "robot-snitcher-head-v1";
const MAX_TOKENS = 512;

// Suppress a harmless Transformers.js warning on chunked Hugging Face JSON responses
// (which omit Content-Length headers), so Edge/Chrome doesn't flag it as an extension issue.
const origWarn = console.warn.bind(console);
console.warn = (...args) => {
  if (typeof args[0] === "string" && args[0].includes("Unable to determine content-length")) {
    return;
  }
  origWarn(...args);
};

// Point Transformers.js / ONNX Runtime Web to our bundled local WASM files (required by MV3).
env.allowLocalModels = false;
env.useBrowserCache = true;
env.backends.onnx.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;
env.backends.onnx.wasm.numThreads = 1;

let runtimePromise = null;

async function fetchCachedHead() {
  if (typeof caches !== "undefined") {
    const cache = await caches.open(HEAD_CACHE_NAME);
    const cached = await cache.match(HEAD_URL);
    if (cached) {
      return parseSafetensorsHead(await cached.arrayBuffer());
    }
    const resp = await fetch(HEAD_URL);
    if (!resp.ok) throw new Error(`Failed to fetch head.safetensors (${resp.status})`);
    await cache.put(HEAD_URL, resp.clone());
    return parseSafetensorsHead(await resp.arrayBuffer());
  }

  const resp = await fetch(HEAD_URL);
  if (!resp.ok) throw new Error(`Failed to fetch head.safetensors (${resp.status})`);
  return parseSafetensorsHead(await resp.arrayBuffer());
}

function loadNeuralRuntime(onProgress) {
  if (runtimePromise) return runtimePromise;

  runtimePromise = (async () => {
    const progressHandler = (info) => {
      if (info?.status === "progress" && info.file?.endsWith(".onnx")) {
        onProgress({
          stage: "downloading",
          file: info.file,
          percent: Math.round(info.progress || 0)
        });
      }
    };

    onProgress({ stage: "loading", message: "Loading tokenizer & neural weights..." });

    const [tokenizer, model, head] = await Promise.all([
      AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: progressHandler }),
      AutoModel.from_pretrained(MODEL_ID, {
        dtype: MODEL_DTYPE,
        device: "wasm",
        progress_callback: progressHandler
      }),
      fetchCachedHead()
    ]);

    const arch = model.config?.model_type || "modernbert";
    return {
      tokenizer,
      model,
      head,
      engineInfo: {
        modelId: MODEL_ID,
        arch,
        dtype: MODEL_DTYPE,
        shortLabel: `${arch}-${MODEL_DTYPE}`,
        detail: `${MODEL_ID} (${arch}, ${MODEL_DTYPE})`
      }
    };
  })().catch((err) => {
    // Allow retrying if the first download failed (e.g., temporary offline state).
    runtimePromise = null;
    throw err;
  });

  return runtimePromise;
}

self.addEventListener("message", async (event) => {
  const { id, text } = event.data || {};
  if (!text) return;

  try {
    const { tokenizer, model, head, engineInfo } = await loadNeuralRuntime((progress) => {
      self.postMessage({ type: "progress", id, ...progress });
    });

    const normalized = normalizeForModel(text);
    const words = normalized ? normalized.split(/\s+/).filter(Boolean) : [];
    const windows = makeWordWindows(words);

    const windowResults = [];
    for (let i = 0; i < windows.length; i++) {
      self.postMessage({
        type: "progress",
        id,
        stage: "inferring",
        windowIndex: i + 1,
        totalWindows: windows.length
      });

      const encoded = await tokenizer(windows[i], {
        truncation: true,
        max_length: MAX_TOKENS
      });
      const tokenStrings = Array.from(encoded.input_ids.data, (tid) =>
        tokenizer.decode([Number(tid)], { skip_special_tokens: false })
      );
      const output = await model(encoded);
      windowResults.push(scoreHiddenState(output.last_hidden_state, head, tokenStrings));
    }

    const windowProbs = windowResults.map((r) => r.probability);
    const probability = Number(aggregateWindowProbs(windowProbs).toFixed(3));

    // Merge neural clauses and peak chips across all AI-leaning windows (so long texts stay covered).
    const clauses = [];
    const seenClauses = new Set();
    const allChips = [];

    for (const res of windowResults) {
      if (res.probability < 0.4) continue;
      for (const c of res.clauses) {
        const key = c.text.toLowerCase();
        if (!seenClauses.has(key)) {
          seenClauses.add(key);
          clauses.push(c);
        }
      }
      allChips.push(...res.chipPhrases);
    }

    const chipPhrases = allChips
      .sort((a, b) => b.score - a.score)
      .filter((item, idx, arr) =>
        arr.findIndex((x) => x.phrase.toLowerCase() === item.phrase.toLowerCase()) === idx
      )
      .slice(0, 6);

    self.postMessage({
      type: "result",
      id,
      probability,
      windowProbs,
      clauses,
      topPhrases: chipPhrases,
      engineInfo
    });
  } catch (err) {
    self.postMessage({
      type: "error",
      id,
      error: err instanceof Error ? err.message : String(err)
    });
  }
});
