import {
  BOW_ENSEMBLE_WEIGHT,
  NEURAL_ENSEMBLE_WEIGHT,
  aggregateWindowProbs,
  getVerdict,
  loadModel,
  scoreText
} from "../engine/scorer.js";

// Grab references to the HTML elements we'll update.
const emptyState = document.getElementById("empty-state");
const resultView = document.getElementById("result-view");
const autoNeuralToggle = document.getElementById("auto-neural-toggle");
const engineTag = document.getElementById("engine-tag");
const verdictLabel = document.getElementById("verdict-label");
const scorePercent = document.getElementById("score-percent");
const meterTrack = document.getElementById("meter-track");
const meterFill = document.getElementById("meter-fill");
const modelBreakdown = document.getElementById("model-breakdown");
const wordCountEl = document.getElementById("word-count");
const sourceHostEl = document.getElementById("source-host");
const neuralBtn = document.getElementById("neural-btn");
const neuralStatus = document.getElementById("neural-status");
const shortWarning = document.getElementById("short-warning");
const disclaimerEl = document.getElementById("disclaimer");
const signalsList = document.getElementById("signals-list");
const snippetCard = document.getElementById("snippet-card");
const highlightLegend = document.getElementById("highlight-legend");
const snippetPreview = document.getElementById("snippet-preview");
const hoverTooltip = document.getElementById("hover-tooltip");
const manualInput = document.getElementById("manual-input");
const manualRunBtn = document.getElementById("manual-run-btn");

const SHORT_WARNINGS = [
  "Tiny snippet (< 40 words): Bag-of-Words math gets pretty wobbly on short posts. Take this with a boulder of salt—it might be completely wrong.",
  "Under 40 words! This is basically reading tea leaves. DO NOT start an argument over it.",
  "Short text (< 40 words): Not much to go on here. Maybe AI, maybe a normal human, maybe three owls in a trench coat.",
  "Heads up (< 40 words): The shorter the post, the wilder the guess. You should get a second opinion from your Magic 8-Ball.",
  "Tiny sample (< 40 words): A single comma or fancy word can swing the score at this size, so take it with a giant grain of salt."
];

const DISCLAIMERS = {
  low: [
    "Reads very human! Natural phrasing and hardly any robot tics... unless someone prompted it to act casual, which would just be rude.",
    "Almost certainly a real person typing with actual fingers. Probably. Unless the bots have finally figured out how to sound normal.",
    "Looks refreshingly human—almost no classic AI-isms spotted here. Still, never underestimate a sneaky prompt.",
    "Strong human energy! If a robot actually wrote this, it deserves an Oscar for blending in."
  ],
  mid: [
    "Honestly? Complete toss-up. Either a human who edits carefully or an AI trying hard not to sound like one.",
    "Right in the uncanny valley—could be a thoughtful person, could be an LLM, could be a human who asked an LLM to 'fix the grammar.'",
    "Neither here nor there. Way too many mixed signals to accuse anyone without feeling guilty about it.",
    "Schrodinger's paragraph: simultaneously human and machine until you actually ask whoever posted it."
  ],
  high: [
    "A rough guess. Polished prose, formal writing, or heavy editing can easily set off false alarms—have you considered that some people just really sound like AI?",
    "It's just counting words and punctuation habits, so an overly enthusiastic human can look very suspicious.",
    "Purely statistical guesswork: good editors, textbooks, and folks who love em-dashes get falsely accused all the time.",
    "Take this lightly—this model has never met the author and mostly judges people by how often they say 'rather than' and use commas.",
    "This might not actually be AI at all. Sometimes a human just drinks too much coffee and writes a weirdly structured paragraph.",
    "Zero guarantees here: Bag-of-Words is basically a fancy tally sheet, not a mind reader. Proceed with healthy skepticism."
  ]
};

const ENSEMBLE_DISCLAIMERS = {
  low: [
    "Even the 150M-parameter neural net gave this a pass. Looks human—unless someone outsmarted two models at once.",
    "Both the word tally and ModernBERT shrugged and walked away. Almost certainly typed by an actual human.",
    "Checked twice (Bag-of-Words + neural pass) and still reads human. Could still be a sneaky prompt, though..."
  ],
  mid: [
    "Ran both a word counter and a neural net on this and they still couldn't agree—officially certified uncanny valley.",
    "Two separate models stared at this paragraph and both basically said 'idk maybe?' Could be AI-edited, could just be tidy writing.",
    "Half human energy, half robot energy—even the extra neural pass is squinting at this one."
  ],
  high: [
    "Even after the extra neural pass, remember this is quantized 8-bit guesswork, not a DNA test. Polished prose still trips alarms!",
    "Both the word tally and ModernBERT are raising an eyebrow here—though honestly, some humans just write like very polite textbooks.",
    "Two models say 'pretty suspicious,' which still proves nothing. Maybe AI, maybe an overly caffeinated copywriter.",
    "Quantized neural net + Bag-of-Words both leaned AI, so the signals are loud—but false positives absolutely still happen."
  ]
};

const ENSEMBLE_SPLIT_DISCLAIMERS = {
  neuralHigher: [
    "ModernBERT is sounding the alarm while Bag-of-Words is fast asleep—could be subtle AI flow with zero obvious buzzwords, or just a vibe ModernBERT hates.",
    "Huge split! The neural model sees something very synthetic that the simple word tally missed—and since ModernBERT gets 75% of the vote, the score jumped up.",
    "Bag-of-Words saw normal words and shrugged, while ModernBERT stared hard at the sentence structure. When two models disagree by this much, take it with extra salt."
  ],
  bowHigher: [
    "Bag-of-Words got spooked by a few classic phrases, while ModernBERT barely blinked. Good thing ModernBERT carries 75% of the vote to keep things grounded.",
    "Massive disagreement: the word counter is yelling about buzzwords, while the 150M-parameter neural net thinks it reads pretty normal. Probably just fancy human phrasing.",
    "Classic word-tally false alarm? Bag-of-Words hated the phrasing, ModernBERT mostly shrugged—the 75/25 split leans heavily on the neural sanity check here."
  ],
  slightDiff: [
    "Mild disagreement between the word counter and ModernBERT—not a landslide either way, so treat the 75/25 blend as a gentle nudge rather than a verdict.",
    "ModernBERT and Bag-of-Words are giving each other side-eye here (close-ish, not quite aligned). Could be lightly AI-edited, could just be human quirks.",
    "One model leaned a bit harder than the other, so the 75/25 split smoothed things out. Still plenty of room for both of them to be completely wrong."
  ]
};

// Track the current analysis & lazy Web Worker so stale neural replies are ignored.
let currentAnalysis = null;
let currentRunId = 0;
let neuralStateForRun = { runId: 0, status: "idle" }; // "idle" | "running" | "done" | "error"
let autoNeuralEnabled = false;
let neuralWorker = null;

function pickRandom(items) {
  return items[Math.floor(Math.random() * items.length)];
}

function getDisclaimerPool(probability, ensembleContext = null) {
  if (ensembleContext) {
    const diff = ensembleContext.neuralProb - ensembleContext.bowProb;
    const absDiff = Math.abs(diff);

    if (absDiff >= 0.35) {
      return diff > 0
        ? ENSEMBLE_SPLIT_DISCLAIMERS.neuralHigher
        : ENSEMBLE_SPLIT_DISCLAIMERS.bowHigher;
    }
    if (absDiff >= 0.15) {
      return ENSEMBLE_SPLIT_DISCLAIMERS.slightDiff;
    }

    if (probability >= 0.7) return ENSEMBLE_DISCLAIMERS.high;
    if (probability >= 0.4) return ENSEMBLE_DISCLAIMERS.mid;
    return ENSEMBLE_DISCLAIMERS.low;
  }

  if (probability >= 0.7) return DISCLAIMERS.high;
  if (probability >= 0.4) return DISCLAIMERS.mid;
  return DISCLAIMERS.low;
}

function getWebsiteHost(url) {
  if (!url) return "";
  try {
    return new URL(url).hostname;
  } catch {
    return "";
  }
}

function getMeterColor(probability) {
  if (probability >= 0.7) return "var(--high)";
  if (probability >= 0.4) return "var(--mid)";
  return "var(--low)";
}

function setScoreDisplay(
  probability,
  verdictText,
  engineText,
  engineTitle = "",
  ensembleContext = null
) {
  const pct = Math.round(probability * 100);
  engineTag.textContent = engineText;
  engineTag.title = engineTitle || engineText;
  verdictLabel.textContent = verdictText;
  scorePercent.textContent = `${pct}%`;

  meterFill.style.width = `${pct}%`;
  meterFill.style.background = getMeterColor(probability);
  disclaimerEl.textContent = pickRandom(getDisclaimerPool(probability, ensembleContext));
}

function setNeuralLoading(isLoading, statusMessage = "") {
  meterTrack.classList.toggle("is-loading", isLoading);
  scorePercent.classList.toggle("is-muted", isLoading);
  neuralBtn.disabled = isLoading;
  neuralBtn.textContent = isLoading ? "Running neural analysis..." : "Perform neural analysis";

  if (isLoading) {
    verdictLabel.textContent = "Loading...";
  }

  if (statusMessage) {
    neuralStatus.textContent = statusMessage;
    neuralStatus.classList.remove("hidden");
  } else {
    neuralStatus.textContent = "";
    neuralStatus.classList.add("hidden");
  }
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

// Build a flexible regex for a normalized neural clause so it still matches
// unmasked digits (2026 vs 0) and curly quotes in the readable display snippet.
function clauseToDisplayRegex(clauseText) {
  const escaped = escapeRegExp(clauseText)
    .replace(/\\ /g, "\\s+")
    .replace(/\s+/g, "\\s+")
    .replace(/0/g, "\\d+(?:[.,]\\d+)*")
    .replace(/'/g, "['\\u2018\\u2019]")
    .replace(/"/g, '["\\u201c\\u201d]');
  return new RegExp(escaped, "gi");
}

function findNeuralClauseSpans(displayText, clauses) {
  if (!clauses || clauses.length === 0) return [];
  const spans = [];
  for (const clause of clauses) {
    const regex = clauseToDisplayRegex(clause.text);
    for (const match of displayText.matchAll(regex)) {
      spans.push({
        start: match.index,
        end: match.index + match[0].length,
        level: clause.level || "strong",
        score: clause.score
      });
    }
  }
  return spans;
}

function buildHighlightTooltip(bowMatches, neuralMatches) {
  const parts = [];
  if (bowMatches.length > 0) {
    const bestBow = bowMatches.reduce((a, b) => ((b.weight || 0) > (a.weight || 0) ? b : a));
    const bowDetail = bestBow.term
      ? `"${bestBow.term}" (+${bestBow.weight})`
      : "word pattern match";
    parts.push(`BoW: ${bowDetail}`);
  }
  if (neuralMatches.length > 0) {
    const bestNeural = neuralMatches.reduce((a, b) => ((b.score || 0) > (a.score || 0) ? b : a));
    const scoreText = typeof bestNeural.score === "number" ? ` (+${bestNeural.score.toFixed(3)}/tok)` : "";
    parts.push(`Neural (${bestNeural.level}${scoreText})`);
  }
  return parts.join(" · ");
}

// Merge BoW and Neural spans into non-overlapping segments tagged
// "bow", "neural-soft", "neural-strong", or "both", each with hover tooltip text.
function mergeHighlightSources(bowSpans, neuralSpans) {
  const points = new Set();
  for (const s of bowSpans) {
    points.add(s.start);
    points.add(s.end);
  }
  for (const s of neuralSpans) {
    points.add(s.start);
    points.add(s.end);
  }

  const sortedPoints = [...points].sort((a, b) => a - b);
  const segments = [];

  for (let i = 0; i + 1 < sortedPoints.length; i++) {
    const start = sortedPoints[i];
    const end = sortedPoints[i + 1];
    if (end <= start) continue;

    const matchedBow = bowSpans.filter((s) => s.start <= start && s.end >= end);
    const matchedNeural = neuralSpans.filter((s) => s.start <= start && s.end >= end);
    if (matchedBow.length === 0 && matchedNeural.length === 0) continue;

    let source;
    if (matchedBow.length > 0 && matchedNeural.length > 0) {
      source = "both";
    } else if (matchedBow.length > 0) {
      source = "bow";
    } else {
      const hasStrong = matchedNeural.some((s) => s.level === "strong");
      source = hasStrong ? "neural-strong" : "neural-soft";
    }

    const tooltip = buildHighlightTooltip(matchedBow, matchedNeural);
    const prev = segments[segments.length - 1];
    if (prev && prev.end === start && prev.source === source && prev.tooltip === tooltip) {
      prev.end = end;
    } else {
      segments.push({ start, end, source, tooltip });
    }
  }
  return segments;
}

function renderHighlightedSnippet(text, bowHighlights, neuralClauses = []) {
  snippetPreview.replaceChildren();
  hideHoverTooltip();

  const bowSpans = bowHighlights || [];
  const neuralSpans = findNeuralClauseSpans(text, neuralClauses);
  const segments = mergeHighlightSources(bowSpans, neuralSpans);

  highlightLegend.classList.toggle("hidden", neuralSpans.length === 0);

  if (segments.length === 0) {
    snippetPreview.textContent = text;
    return;
  }

  // Walk through the text left-to-right, wrapping each matched span in a <mark> element.
  // Using createTextNode/textContent keeps arbitrary webpage text safe from HTML injection.
  let cursor = 0;
  for (const seg of segments) {
    if (seg.start > cursor) {
      snippetPreview.appendChild(document.createTextNode(text.slice(cursor, seg.start)));
    }
    const mark = document.createElement("mark");
    mark.className = `signal-highlight signal-highlight--${seg.source}`;
    mark.dataset.tooltip = seg.tooltip;
    mark.textContent = text.slice(seg.start, seg.end);
    snippetPreview.appendChild(mark);
    cursor = seg.end;
  }

  if (cursor < text.length) {
    snippetPreview.appendChild(document.createTextNode(text.slice(cursor)));
  }
}

function showHoverTooltip(targetMark) {
  const text = targetMark?.dataset?.tooltip;
  if (!text) return;

  hoverTooltip.textContent = text;
  hoverTooltip.classList.remove("hidden");

  const rect = targetMark.getBoundingClientRect();
  const tipRect = hoverTooltip.getBoundingClientRect();
  const pad = 8;

  const left = Math.min(
    Math.max(pad, rect.left),
    Math.max(pad, window.innerWidth - tipRect.width - pad)
  );
  const placeAbove = rect.top > tipRect.height + 12;
  const top = placeAbove ? rect.top - tipRect.height - 6 : rect.bottom + 6;

  hoverTooltip.style.left = `${Math.round(left)}px`;
  hoverTooltip.style.top = `${Math.round(top)}px`;
}

function hideHoverTooltip() {
  hoverTooltip.classList.add("hidden");
}

snippetPreview.addEventListener("mouseover", (event) => {
  const mark = event.target.closest("mark.signal-highlight");
  if (mark) {
    showHoverTooltip(mark);
  }
});

snippetPreview.addEventListener("mouseout", (event) => {
  const mark = event.target.closest("mark.signal-highlight");
  if (mark && !mark.contains(event.relatedTarget)) {
    hideHoverTooltip();
  }
});

window.addEventListener("scroll", hideHoverTooltip, { passive: true });

function renderSignalChips(bowSignals, neuralPhrases = []) {
  signalsList.replaceChildren();
  const hasBow = bowSignals && bowSignals.length > 0;
  const hasNeural = neuralPhrases && neuralPhrases.length > 0;

  if (hasBow) {
    for (const sig of bowSignals) {
      const chip = document.createElement("span");
      chip.className = "signal-chip";
      const countSuffix = sig.count > 1 ? ` ×${sig.count}` : "";
      chip.textContent = `${sig.term}${countSuffix} (+${sig.weight})`;
      signalsList.appendChild(chip);
    }
  }

  if (hasNeural) {
    for (const item of neuralPhrases.slice(0, 6)) {
      const chip = document.createElement("span");
      chip.className = "signal-chip signal-chip--neural";
      chip.textContent = `neural: ${item.phrase}`;
      signalsList.appendChild(chip);
    }
  }

  if (!hasBow && !hasNeural) {
    const emptyMsg = document.createElement("p");
    emptyMsg.className = "no-signals";
    emptyMsg.textContent = "No strong AI-leaning signals detected.";
    signalsList.appendChild(emptyMsg);
  }
}

function renderAnalysis(analysis) {
  // Invalidate any in-flight neural run when new text loads.
  currentRunId += 1;
  currentAnalysis = analysis || null;
  neuralStateForRun = { runId: currentRunId, status: "idle" };
  setNeuralLoading(false, "");

  // If nothing has been analyzed yet, show the instructions card.
  if (!analysis || !analysis.snippet) {
    emptyState.classList.remove("hidden");
    resultView.classList.add("hidden");
    return;
  }

  emptyState.classList.add("hidden");
  resultView.classList.remove("hidden");

  setScoreDisplay(
    analysis.probability,
    analysis.verdict,
    analysis.engine || "unknown",
    analysis.engineDetail || analysis.engine || ""
  );

  modelBreakdown.textContent = "";
  modelBreakdown.classList.add("hidden");
  neuralBtn.disabled = false;
  neuralBtn.textContent = "Perform neural analysis";

  wordCountEl.textContent = `${analysis.wordCount} word${analysis.wordCount === 1 ? "" : "s"}`;
  sourceHostEl.textContent = getWebsiteHost(analysis.sourceUrl);
  shortWarning.classList.toggle("hidden", !analysis.isShortText);
  if (analysis.isShortText) {
    shortWarning.textContent = pickRandom(SHORT_WARNINGS);
  }

  // Rebuild the detected signal chips safely using textContent (never innerHTML).
  renderSignalChips(analysis.topSignals);

  // Keep the Analyzed text section collapsed by default whenever a new analysis loads.
  snippetCard.open = false;
  renderHighlightedSnippet(analysis.snippet, analysis.highlights);

  if (autoNeuralEnabled) {
    runNeuralAnalysis();
  }
}

function getNeuralWorker() {
  if (neuralWorker) return neuralWorker;
  neuralWorker = new Worker("../engine/neural_worker.js", { type: "module" });
  return neuralWorker;
}

function runNeuralAnalysis() {
  if (!currentAnalysis || !currentAnalysis.snippet) return;
  if (neuralStateForRun.runId === currentRunId &&
      (neuralStateForRun.status === "running" || neuralStateForRun.status === "done")) {
    return;
  }

  const runId = currentRunId;
  const bowAnalysis = currentAnalysis;
  const worker = getNeuralWorker();

  neuralStateForRun = { runId, status: "running" };
  setNeuralLoading(true, "Initializing local ModernBERT runtime...");

  const cleanup = () => {
    worker.removeEventListener("message", handleMessage);
    worker.removeEventListener("error", handleError);
  };

  const handleError = (err) => {
    cleanup();
    if (neuralWorker === worker) {
      worker.terminate();
      neuralWorker = null;
    }
    if (runId !== currentRunId) return;
    neuralStateForRun = { runId, status: "error" };
    verdictLabel.textContent = bowAnalysis.verdict;
    setNeuralLoading(false, `Neural worker error: ${err.message || "failed to start"}`);
  };

  const handleMessage = (event) => {
    const msg = event.data;
    if (!msg || msg.id !== runId) return;

    // If the user switched to new text while this run was in flight, discard stale updates.
    if (runId !== currentRunId) {
      cleanup();
      return;
    }

    if (msg.type === "progress") {
      if (msg.stage === "downloading") {
        setNeuralLoading(
          true,
          `Downloading quantized model (cached after 1st run)... ${msg.percent}%`
        );
      } else if (msg.stage === "inferring") {
        const winNote = msg.totalWindows > 1 ? ` (window ${msg.windowIndex}/${msg.totalWindows})` : "";
        setNeuralLoading(true, `Running ModernBERT on-device${winNote}...`);
      } else if (msg.message) {
        setNeuralLoading(true, msg.message);
      }
      return;
    }

    cleanup();

    if (msg.type === "error") {
      neuralStateForRun = { runId, status: "error" };
      verdictLabel.textContent = bowAnalysis.verdict;
      setNeuralLoading(false, `Neural error: ${msg.error}`);
      return;
    }

    if (msg.type === "result") {
      neuralStateForRun = { runId, status: "done" };
      const bowWindows = bowAnalysis.windowProbs;
      const neuralWindows = msg.windowProbs;
      let ensembleProb;

      if (bowWindows && neuralWindows && bowWindows.length === neuralWindows.length) {
        const combined = bowWindows.map(
          (b, i) => BOW_ENSEMBLE_WEIGHT * b + NEURAL_ENSEMBLE_WEIGHT * neuralWindows[i]
        );
        ensembleProb = Number(aggregateWindowProbs(combined).toFixed(3));
      } else {
        ensembleProb = Number(
          (BOW_ENSEMBLE_WEIGHT * bowAnalysis.probability + NEURAL_ENSEMBLE_WEIGHT * msg.probability).toFixed(3)
        );
      }

      setNeuralLoading(false, "");
      neuralBtn.disabled = true;
      neuralBtn.textContent = "Neural analysis complete";

      const bowShort = bowAnalysis.engineShort || bowAnalysis.engine || "bow";
      const neuralShort = msg.engineInfo?.shortLabel || "modernbert-q8";
      const ensembleTag = `${bowShort} + ${neuralShort}`;
      const bowDetail = bowAnalysis.engineDetail || bowShort;
      const neuralDetail = msg.engineInfo?.detail || neuralShort;
      const ensembleTitle = `75% ${neuralDetail} + 25% ${bowDetail}`;

      setScoreDisplay(ensembleProb, getVerdict(ensembleProb), ensembleTag, ensembleTitle, {
        neuralProb: msg.probability,
        bowProb: bowAnalysis.probability
      });

      const neuralPct = Math.round(msg.probability * 100);
      const bowPct = Math.round(bowAnalysis.probability * 100);
      modelBreakdown.textContent = `Ensemble (75/25) · Neural: ${neuralPct}% · BoW: ${bowPct}%`;
      modelBreakdown.classList.remove("hidden");

      const neuralPhrases = msg.topPhrases || [];
      const neuralClauses = msg.clauses || [];
      renderSignalChips(bowAnalysis.topSignals, neuralPhrases);
      renderHighlightedSnippet(bowAnalysis.snippet, bowAnalysis.highlights, neuralClauses);
    }
  };

  worker.addEventListener("message", handleMessage);
  worker.addEventListener("error", handleError);
  worker.postMessage({ id: runId, text: bowAnalysis.snippet });
}

neuralBtn.addEventListener("click", runNeuralAnalysis);

autoNeuralToggle.addEventListener("change", () => {
  autoNeuralEnabled = autoNeuralToggle.checked;
  chrome.storage.local.set({ autoNeural: autoNeuralEnabled });

  if (autoNeuralEnabled && currentAnalysis?.snippet) {
    runNeuralAnalysis();
  }
});

// 1) Load persisted user preference, active BoW model version tag, and latest analysis.
async function loadInitialState() {
  const [{ autoNeural }, { latestAnalysis }, bowModel] = await Promise.all([
    chrome.storage.local.get("autoNeural"),
    chrome.storage.session.get("latestAnalysis"),
    loadModel().catch(() => null)
  ]);

  if (bowModel) {
    const label = bowModel.release ? `${bowModel.version} (${bowModel.release})` : bowModel.version;
    engineTag.textContent = label;
    engineTag.title = `${bowModel.source} ${bowModel.release || ""} · ${bowModel.version} (${bowModel.featureCount.toLocaleString()} features)`.trim();
  }

  autoNeuralEnabled = Boolean(autoNeural);
  autoNeuralToggle.checked = autoNeuralEnabled;
  renderAnalysis(latestAnalysis);
}

// 2) If the side panel is ALREADY open and you right-click new text (or toggle setting elsewhere), update live.
chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName === "session" && changes.latestAnalysis) {
    renderAnalysis(changes.latestAnalysis.newValue);
  }
  if (areaName === "local" && changes.autoNeural) {
    autoNeuralEnabled = Boolean(changes.autoNeural.newValue);
    autoNeuralToggle.checked = autoNeuralEnabled;
  }
});

// Optional built-in paste box for quick testing without switching tabs.
manualRunBtn.addEventListener("click", async () => {
  const text = manualInput.value.trim();
  if (!text) return;
  manualRunBtn.disabled = true;
  manualRunBtn.textContent = "Analyzing...";
  try {
    const analysis = await scoreText(text);
    renderAnalysis({ ...analysis, sourceUrl: "" });
  } finally {
    manualRunBtn.disabled = false;
    manualRunBtn.textContent = "Analyze pasted text";
  }
});

loadInitialState();
