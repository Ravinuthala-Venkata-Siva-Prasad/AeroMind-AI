const $ = (selector) => document.querySelector(selector);
const API = "";

function setText(selector, value) { const el = $(selector); if (el) el.textContent = value; }
function showError(target, message) { const el = $(target); el.className = "result-area"; el.innerHTML = ""; const box = document.createElement("div"); box.className = "error-box"; box.textContent = message; el.appendChild(box); }
function setLoading(button, loading, label) { button.disabled = loading; button.dataset.original = button.dataset.original || button.innerHTML; button.innerHTML = loading ? "Working…" : (label || button.dataset.original); }
function element(tag, className, text) { const el = document.createElement(tag); if (className) el.className = className; if (text !== undefined) el.textContent = text; return el; }

async function request(path, options = {}) {
  const response = await fetch(`${API}${path}`, { headers: { "Content-Type": "application/json", ...(options.headers || {}) }, ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
}

async function loadStatuses() {
  try {
    const health = await request("/api/health");
    setText("#api-status", "API online"); setText("#health-value", "Online"); setText("#health-detail", health.status || "healthy");
  } catch (error) { setText("#api-status", "API offline"); setText("#health-value", "Offline"); setText("#health-detail", "Start the FastAPI server"); }
  try {
    const status = await request("/api/predict/status");
    setText("#rul-value", status.ready ? "Ready" : "Unavailable");
    setText("#rul-detail", status.models_loaded ? `Loaded · ${status.device}` : "LSTM · FD001 · lazy loading");
  } catch (_) { setText("#rul-value", "Unavailable"); setText("#rul-detail", "Status endpoint unavailable"); }
  try {
    const status = await request("/api/rag/status");
    setText("#rag-value", status.ready ? "Ready" : "Unavailable");
    setText("#rag-detail", status.models_loaded ? `Loaded · ${status.reranker_device}` : "FAISS + BM25 + reranker");
  } catch (_) { setText("#rag-value", "Unavailable"); setText("#rag-detail", "Status endpoint unavailable"); }
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => {
    const active = tab.dataset.tab === name;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tool-panel").forEach((panel) => {
    const active = panel.id === `panel-${name}`;
    panel.classList.toggle("active", active);
    panel.hidden = !active;
  });
}
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => switchTab(tab.dataset.tab)));

function renderRul(target, result) {
  const el = $(target); el.className = "result-area"; el.innerHTML = "";
  const card = element("article", "result-card");
  card.appendChild(element("h4", "result-title", `Engine ${result.engine_id} · LSTM prediction`));
  const number = element("div", "rul-number", Number(result.predicted_rul_cycles).toFixed(2));
  number.appendChild(element("small", "", " cycles predicted RUL")); card.appendChild(number);
  card.appendChild(element("div", "result-meta", `Sequence length: ${result.sequence_length} cycles · Data: ${result.data_source}`));
  const warning = element("div", "disclaimer", result.warning); card.appendChild(warning); el.appendChild(card);
}

function renderRag(target, result) {
  const el = $(target); el.className = "result-area"; el.innerHTML = "";
  const answerCard = element("article", "result-card");
  const titleRow = element("div", "source-head"); titleRow.appendChild(element("h4", "result-title", "Generated summary"));
  titleRow.appendChild(element("span", `status-pill ${result.citation_integrity_pass ? "pass" : "warn"}`, result.citation_integrity_pass ? "Citation IDs valid" : "Check citations"));
  answerCard.appendChild(titleRow); answerCard.appendChild(element("div", "answer-text", result.answer)); el.appendChild(answerCard);
  const sourceCard = element("article", "result-card"); sourceCard.appendChild(element("h4", "result-title", `Retrieved source records (${result.sources.length})`));
  const list = element("div", "source-list");
  result.sources.forEach((source) => {
    const item = element("div", "source-item"); const head = element("div", "source-head");
    head.appendChild(element("span", "source-id", `Record ${source.record_id}`));
    if (source.score !== null && source.score !== undefined) head.appendChild(element("span", "source-score", `Reranker score: ${Number(source.score).toFixed(3)}`));
    item.appendChild(head); item.appendChild(element("p", "", `Problem: ${source.problem_text || "Not recorded"}`)); item.appendChild(element("p", "", `Action: ${source.action_text || "Not recorded"}`)); list.appendChild(item);
  });
  sourceCard.appendChild(list); el.appendChild(sourceCard);
  el.appendChild(element("div", "disclaimer", result.disclaimer));
}

function renderCombined(target, result) {
  const el = $(target); el.className = "result-area"; el.innerHTML = "";
  const rul = element("article", "result-card"); rul.appendChild(element("h4", "result-title", `Engine ${result.rul.engine_id} · RUL estimate`));
  const number = element("div", "rul-number", Number(result.rul.predicted_rul_cycles).toFixed(2)); number.appendChild(element("small", "", " cycles")); rul.appendChild(number); rul.appendChild(element("div", "result-meta", result.rul.warning)); el.appendChild(rul);
  const rag = element("article", "result-card"); rag.appendChild(element("h4", "result-title", "Historical maintenance-record summary"));
  rag.appendChild(element("div", "answer-text", result.maintenance_records.answer));
  const pill = element("span", `status-pill ${result.maintenance_records.citation_integrity_pass ? "pass" : "warn"}`, result.maintenance_records.citation_integrity_pass ? "Citation IDs valid" : "Check citations"); rag.appendChild(pill);
  const list = element("div", "source-list");
  result.maintenance_records.sources.forEach((source) => {
    const item = element("div", "source-item"); item.appendChild(element("span", "source-id", `Record ${source.record_id}`));
    item.appendChild(element("p", "", `Problem: ${source.problem_text || "Not recorded"}`)); item.appendChild(element("p", "", `Action: ${source.action_text || "Not recorded"}`)); list.appendChild(item);
  });
  rag.appendChild(list); rag.appendChild(element("div", "disclaimer", result.maintenance_records.disclaimer)); el.appendChild(rag);
}

$("#rul-form").addEventListener("submit", async (event) => {
  event.preventDefault(); const button = event.currentTarget.querySelector("button"); setLoading(button, true);
  try { const result = await request("/api/predict/rul", { method: "POST", body: JSON.stringify({ engine_id: Number($("#engine-id").value) }) }); renderRul("#rul-result", result); }
  catch (error) { showError("#rul-result", error.message); }
  finally { setLoading(button, false); }
});

$("#rag-form").addEventListener("submit", async (event) => {
  event.preventDefault(); const button = event.currentTarget.querySelector("button"); setLoading(button, true);
  try { const result = await request("/api/rag/query", { method: "POST", body: JSON.stringify({ question: $("#rag-question").value.trim(), top_k: Number($("#rag-top-k").value) }) }); renderRag("#rag-result", result); }
  catch (error) { showError("#rag-result", error.message); }
  finally { setLoading(button, false); }
});

$("#combined-form").addEventListener("submit", async (event) => {
  event.preventDefault(); const button = event.currentTarget.querySelector("button"); setLoading(button, true);
  try { const result = await request("/api/maintenance/insights", { method: "POST", body: JSON.stringify({ engine_id: Number($("#combined-engine").value), question: $("#combined-question").value.trim(), top_k: Number($("#combined-top-k").value) }) }); renderCombined("#combined-result", result); }
  catch (error) { showError("#combined-result", error.message); }
  finally { setLoading(button, false); }
});

loadStatuses();
