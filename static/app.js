"use strict";

const $ = id => document.getElementById(id);
const state = {
  models: { A: "", B: "" },
  outputs: { A: "", B: "" },
  metrics: { A: null, B: null },
  charts: [],
  controller: null,
};
const rubric = [
  { key: "relevance", name: "Göreve uygunluk", description: "Yanıt, istenen göreve ne ölçüde odaklanıyor?" },
  { key: "accuracy", name: "Doğruluk ve tutarlılık", description: "İddialar güvenilir ve kendi içinde tutarlı mı? Gerektiğinde doğrulayın." },
  { key: "coverage", name: "Kapsam ve yeterlilik", description: "Sorunun önemli yönleri yeterince ele alınıyor mu?" },
  { key: "clarity", name: "Açıklık ve düzen", description: "Yanıt anlaşılır, düzenli ve takip edilebilir mi?" },
];

function modelLabel(name) {
  return name.replace("Model_", "").replace("RDPO", "R-DPO").replace("-", " · ");
}

function setStep(step) {
  for (const name of ["setup", "measure", "evaluate"]) {
    $(`step-${name}`).classList.toggle("active", name === step);
  }
}

function showError(message) {
  $("run-error").textContent = message;
  $("run-error").hidden = false;
  $("run-status").textContent = "Karşılaştırma tamamlanamadı. Model seçimine dönerek yeniden deneyin.";
}

function initializeRubric() {
  const rows = $("rubric-rows");
  rows.replaceChildren();
  for (const criterion of rubric) {
    const row = document.createElement("div");
    row.className = "rubric-row";
    const description = document.createElement("div");
    const name = document.createElement("strong");
    const help = document.createElement("small");
    name.textContent = criterion.name;
    help.textContent = criterion.description;
    description.append(name, help);
    row.append(description);
    for (const side of ["A", "B"]) {
      const label = document.createElement("label");
      label.textContent = `MODEL ${side}`;
      const select = document.createElement("select");
      select.name = `${criterion.key}-${side}`;
      select.required = true;
      select.setAttribute("aria-label", `${criterion.name}, Model ${side}`);
      select.add(new Option("Puan seçin", ""));
      for (let score = 1; score <= 5; score++) select.add(new Option(`${score} / 5`, String(score)));
      label.append(select);
      row.append(label);
    }
    rows.append(row);
  }
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const status = await response.json();
    $("status-dot").className = `status-dot ${status.cuda ? "ready" : "unavailable"}`;
    $("system-status").textContent = status.cuda ? "CUDA hazır" : "CUDA bulunamadı";
    const entries = Object.entries(status.adapters);
    const available = entries.filter(([, found]) => found);
    const missing = entries.filter(([, found]) => !found);
    for (const side of ["a", "b"]) {
      const select = $(`model-${side}`);
      select.replaceChildren();
      for (const [name, found] of entries) {
        const option = new Option(`${modelLabel(name)}${found ? "" : " — bulunamadı"}`, name);
        option.disabled = !found;
        select.add(option);
      }
      select.disabled = !available.length || !status.cuda;
    }
    if (status.adapters["Model_IFD-DPO"]) $("model-a").value = "Model_IFD-DPO";
    if (status.adapters["Model_GP-DPO"]) $("model-b").value = "Model_GP-DPO";
    $("compare-button").disabled = !available.length || !status.cuda;
    if (!status.cuda || missing.length) {
      const warnings = [];
      if (!status.cuda) warnings.push("CUDA destekli GPU bulunamadı; 4-bit model çalıştırılamaz.");
      if (missing.length) warnings.push(`Bulunamayan adaptörler: ${missing.map(([name]) => modelLabel(name)).join(", ")}.`);
      $("adapter-warning").textContent = warnings.join(" ");
      $("adapter-warning").hidden = false;
    }
  } catch (error) {
    $("status-dot").className = "status-dot unavailable";
    $("system-status").textContent = "Sunucuya ulaşılamıyor";
    $("adapter-warning").textContent = `Model durumu alınamadı: ${error.message}`;
    $("adapter-warning").hidden = false;
  }
}

function reset() {
  if (state.controller) state.controller.abort();
  state.controller = null;
  state.models = { A: "", B: "" };
  state.outputs = { A: "", B: "" };
  state.metrics = { A: null, B: null };
  for (const chart of state.charts) chart.destroy();
  state.charts = [];
  $("compare-form").reset();
  $("rubric-form").reset();
  $("char-count").textContent = "0";
  $("prompt-summary").textContent = "";
  $("output-a").textContent = "";
  $("output-b").textContent = "";
  for (const id of ["label-a", "label-b", "metric-label-a", "metric-label-b", "metrics-body", "score-a", "score-b", "score-summary", "run-status"]) {
    $(id).textContent = "";
  }
  $("run-error").textContent = "";
  $("run-error").hidden = true;
  $("quantitative").hidden = true;
  $("qualitative").hidden = true;
  $("score-result").hidden = true;
  $("finish").hidden = true;
  $("results").hidden = true;
  $("setup").hidden = false;
  setStep("setup");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function resetResults(prompt, modelA, modelB) {
  state.models = { A: modelA, B: modelB };
  state.outputs = { A: "", B: "" };
  state.metrics = { A: null, B: null };
  $("prompt-summary").textContent = prompt;
  for (const side of ["A", "B"]) {
    const lower = side.toLowerCase();
    $(`label-${lower}`).textContent = modelLabel(state.models[side]);
    $(`metric-label-${lower}`).textContent = `MODEL ${side} · ${modelLabel(state.models[side])}`;
    $(`output-${lower}`).textContent = "Yanıt bekleniyor…";
    $(`response-status-${lower}`).textContent = "Bekliyor";
    $(`response-status-${lower}`).className = "response-status";
  }
  $("run-error").hidden = true;
  $("quantitative").hidden = true;
  $("qualitative").hidden = true;
  $("score-result").hidden = true;
  $("finish").hidden = true;
  $("run-status").textContent = "Modeller sırayla hazırlanıyor. İlk yükleme birkaç dakika sürebilir.";
  $("setup").hidden = true;
  $("results").hidden = false;
  setStep("measure");
}

function handleEvent(payload) {
  const side = payload.side;
  const lower = side?.toLowerCase();
  if (payload.type === "side") {
    $(`response-status-${lower}`).textContent = "Üretiliyor…";
    $("run-status").textContent = `Model ${side} · ${modelLabel(state.models[side])} yanıt üretiyor.`;
  } else if (payload.type === "token") {
    state.outputs[side] += payload.text;
    const output = $(`output-${lower}`);
    output.textContent = state.outputs[side];
    output.scrollTop = output.scrollHeight;
  } else if (payload.type === "done") {
    state.metrics[side] = payload;
    $(`response-status-${lower}`).textContent = payload.eos ? "EOS ile tamamlandı" : "Token sınırına ulaştı";
    $(`response-status-${lower}`).classList.add("done");
    if (!state.outputs[side]) $(`output-${lower}`).textContent = "Görünür yanıt üretilmedi.";
  } else if (payload.type === "error") {
    if (lower) $(`response-status-${lower}`).textContent = "Hata";
    throw new Error(payload.message);
  }
}

async function readEvents(response, controller) {
  if (!response.ok || !response.body) throw new Error(`Sunucu isteği reddetti (HTTP ${response.status}).`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (controller.signal.aborted) return;
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done }).replace(/\r\n/g, "\n");
    const messages = buffer.split("\n\n");
    buffer = messages.pop();
    for (const message of messages) {
      const data = message.split("\n").filter(line => line.startsWith("data:")).map(line => line.slice(5).trimStart()).join("\n");
      if (data) handleEvent(JSON.parse(data));
    }
    if (done) break;
  }
  if (!state.metrics.A || !state.metrics.B) throw new Error("Yanıt akışı tamamlanmadan sona erdi.");
}

function formatNumber(value, digits = 2) {
  return value == null ? "—" : new Intl.NumberFormat("tr-TR", { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(value);
}

function renderMetrics() {
  const rows = [
    ["Üretilen token", side => String(state.metrics[side].tokens)],
    ["Yanıt uzunluğu (karakter)", side => String(Array.from(state.outputs[side]).length)],
    ["Üretim süresi", side => `${formatNumber(state.metrics[side].seconds)} sn`],
    ["Üretim hızı", side => state.metrics[side].tokens_per_second == null ? "—" : `${formatNumber(state.metrics[side].tokens_per_second)} token/sn`],
    ["Durma nedeni", side => state.metrics[side].eos ? "EOS" : "Token sınırı"],
  ];
  const body = $("metrics-body");
  body.replaceChildren();
  for (const [label, value] of rows) {
    const row = document.createElement("tr");
    for (const text of [label, value("A"), value("B")]) {
      const cell = document.createElement("td");
      cell.textContent = text;
      row.append(cell);
    }
    body.append(row);
  }
  $("quantitative").hidden = false;
  if (typeof Chart === "undefined") {
    $("chart-warning").hidden = false;
    return;
  }
  $("chart-warning").hidden = true;
  for (const chart of state.charts) chart.destroy();
  state.charts = [];
  for (const [id, key] of [["length-chart", "tokens"], ["time-chart", "seconds"], ["speed-chart", "tokens_per_second"]]) {
    state.charts.push(new Chart($(id), {
      type: "bar",
      data: {
        labels: ["Model A", "Model B"],
        datasets: [{ data: [state.metrics.A[key], state.metrics.B[key]], backgroundColor: ["#6c7ae3", "#42a79b"], borderRadius: 5, maxBarThickness: 45 }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true, grid: { color: "#edf0f5" } }, x: { grid: { display: false } } },
      },
    }));
  }
}

$("compare-form").addEventListener("submit", async event => {
  event.preventDefault();
  const prompt = $("prompt").value.trim();
  if (!prompt) {
    $("prompt").setCustomValidity("Lütfen bir görev veya soru girin.");
    $("prompt").reportValidity();
    return;
  }
  const modelA = $("model-a").value;
  const modelB = $("model-b").value;
  const controller = new AbortController();
  state.controller = controller;
  resetResults(prompt, modelA, modelB);
  try {
    const response = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, model_a: modelA, model_b: modelB }),
      signal: controller.signal,
      cache: "no-store",
    });
    await readEvents(response, controller);
    if (controller.signal.aborted) return;
    $("run-status").textContent = "İki yanıt tamamlandı. Nicel sonuçları inceleyip nitel değerlendirmeye geçebilirsiniz.";
    renderMetrics();
    $("qualitative").hidden = false;
    setStep("evaluate");
  } catch (error) {
    if (!controller.signal.aborted) showError(error.message);
  } finally {
    if (state.controller === controller) state.controller = null;
  }
});

$("rubric-form").addEventListener("submit", event => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const averages = {};
  for (const side of ["A", "B"]) {
    const scores = rubric.map(criterion => Number(form.get(`${criterion.key}-${side}`)));
    if (scores.some(score => !Number.isInteger(score) || score < 1 || score > 5)) return;
    averages[side] = scores.reduce((sum, score) => sum + score, 0) / scores.length;
    $(`score-${side.toLowerCase()}`).textContent = `${formatNumber(averages[side])} / 5`;
  }
  const diff = averages.A - averages.B;
  $("score-summary").textContent = diff === 0
    ? "Bu değerlendirmede modellerin eşit ağırlıklı ortalamaları eşit."
    : `Bu değerlendirmede Model ${diff > 0 ? "A" : "B"} daha yüksek ortalama aldı. Bu sonuç kişisel rubrik puanlarına dayanır.`;
  $("score-result").hidden = false;
  $("finish").hidden = false;
});

$("prompt").addEventListener("input", event => {
  event.target.setCustomValidity("");
  $("char-count").textContent = event.target.value.length.toLocaleString("tr-TR");
});
$("reset-button").addEventListener("click", reset);
$("finish-button").addEventListener("click", reset);
$("chart-lib").addEventListener("load", () => {
  if (state.metrics.A && state.metrics.B && !state.charts.length) renderMetrics();
});
initializeRubric();
loadStatus();
