const form = document.querySelector("#predict-form");
const statusNode = document.querySelector("#status");
const emptyNode = document.querySelector("#result-empty");
const resultNode = document.querySelector("#result");
const thresholdInput = document.querySelector("#threshold");
let examples = [];
let activeExample = null;

function setStatus(message, kind = "") {
  statusNode.textContent = message;
  statusNode.className = `status ${kind}`.trim();
}

async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
}

function renderImportance(features) {
  if (!features?.length) return;
  const max = Math.max(...features.map((item) => item.importance_mean), 0.0001);
  document.querySelector("#importance-bars").innerHTML = features.map((item) => `
    <div class="importance-row">
      <span>${item.feature.replaceAll("_", " ")}</span>
      <div class="importance-track"><span style="width:${Math.max(2, (item.importance_mean / max) * 100)}%"></span></div>
      <span class="importance-value">${item.importance_mean.toFixed(3)}</span>
    </div>`).join("");
}

async function loadModel() {
  try {
    const health = await api("/health");
    if (!health.model_loaded) {
      setStatus("Model not trained. Run: python -m src.train --cv-folds 5", "bad");
      return;
    }
    const info = await api("/model");
    document.querySelector("#model-name").textContent = info.best_model || "—";
    document.querySelector("#model-auc").textContent = info.metrics?.roc_auc?.toFixed(3) || "—";
    document.querySelector("#model-accuracy").textContent = info.metrics?.accuracy ? `${(info.metrics.accuracy * 100).toFixed(1)}%` : "—";
    document.querySelector("#model-recall").textContent = info.metrics?.recall_malignant ? `${(info.metrics.recall_malignant * 100).toFixed(1)}%` : "—";
    renderImportance(info.top_features);
    setStatus(`API connected · model ready · threshold ${info.threshold?.toFixed(2) || "0.50"}`, "ok");
  } catch (error) {
    setStatus(`Backend unavailable: ${error.message}. Start it with: uvicorn src.api:app --reload`, "bad");
  }
}

function fillFeatures(features) {
  activeExample = { ...features };
  Object.entries(features).forEach(([name, value]) => {
    const input = form.elements[name];
    if (input) input.value = value;
  });
}

async function loadExamples() {
  try {
    const data = await api("/examples");
    examples = data.examples || [];
    if (examples[0]) fillFeatures(examples[0].features);
  } catch {
    // The model status already communicates backend problems.
  }
}

function render(result) {
  emptyNode.hidden = true;
  resultNode.hidden = false;
  document.querySelector("#result-label").textContent = result.label_name;
  document.querySelector("#result-meta").textContent = `${result.risk_level} risk band · threshold ${result.threshold.toFixed(2)}`;
  document.querySelector("#malignant-value").textContent = `${(result.malignant_probability * 100).toFixed(1)}%`;
  document.querySelector("#malignant-bar").style.width = `${Math.max(1, result.malignant_probability * 100)}%`;
  document.querySelector("#malignant-prob").textContent = `${(result.malignant_probability * 100).toFixed(1)}%`;
  document.querySelector("#benign-prob").textContent = `${(result.benign_probability * 100).toFixed(1)}%`;
  const badge = document.querySelector("#risk-badge");
  badge.textContent = result.risk_level === "high" ? "Higher risk" : "Lower risk";
  badge.className = `badge ${result.risk_level === "high" ? "" : "low"}`.trim();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = form.querySelector(".primary");
  button.disabled = true;
  const features = { ...(activeExample || {}) };
  for (const [name, value] of new FormData(form).entries()) {
    if (name !== "threshold") features[name] = Number(value);
  }
  try {
    const result = await api("/predict", {
      method: "POST",
      body: JSON.stringify({ features, threshold: Number(thresholdInput.value) }),
    });
    render(result);
    setStatus("Risk estimate generated", "ok");
  } catch (error) {
    setStatus(error.message, "bad");
  } finally {
    button.disabled = false;
  }
});

document.querySelector("#example").addEventListener("click", () => {
  if (examples[0]) fillFeatures(examples[0].features);
});

thresholdInput.addEventListener("input", () => {
  document.querySelector("#threshold-value").textContent = Number(thresholdInput.value).toFixed(2);
});

loadModel().then(loadExamples);
