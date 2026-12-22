const state = { benchmark: null, outputs: { A: "", B: "" }, models: { A: "", B: "" }, charts: {} };

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function toast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2400);
}

function switchView(name) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.getElementById(`${name}-view`).classList.add("active");
  document.querySelectorAll(".nav-item").forEach(n => n.classList.toggle("active", n.dataset.view === name));
  const titles = { studio: "Canlı Deney Laboratuvarı", research: "Araştırma Paneli", preferences: "Tercihler & DPO" };
  document.getElementById("view-title").textContent = titles[name];
  if (name === "research") renderCharts();
  if (name === "preferences") refreshPreferences();
}

document.querySelectorAll(".nav-item").forEach(button => button.addEventListener("click", () => switchView(button.dataset.view)));

document.getElementById("theme-toggle").addEventListener("click", () => {
  document.body.classList.toggle("dark");
  localStorage.setItem("align-theme", document.body.classList.contains("dark") ? "dark" : "light");
});
if (localStorage.getItem("align-theme") === "dark") document.body.classList.add("dark");

async function init() {
  try {
    const [status, benchmark] = await Promise.all([api("/api/status"), api("/api/benchmark")]);
    state.benchmark = benchmark;
    document.getElementById("metric-judge").textContent = benchmark.judge_precomputed.toLocaleString("tr-TR");
    document.getElementById("metric-vram").textContent = `${benchmark.live_vram_gb.toFixed(2)} GB`;
    const gpu = document.getElementById("gpu-status");
    gpu.textContent = status.cuda ? "CUDA hazır" : "CPU modu";
    document.getElementById("gpu-bar").style.width = `${Math.min(status.vram_reserved_gb / 8 * 100, 100)}%`;

    const names = Object.keys(status.adapters).filter(name => status.adapters[name]);
    const all = [...new Set([...names, "Model_SFT-GP-Top1k", "Model_SFT-Rand1k"])];
    for (const id of ["model-a", "model-b"]) {
      const select = document.getElementById(id);
      all.forEach(name => select.add(new Option(name.replace("Model_", ""), name)));
    }
    document.getElementById("model-a").value = all.includes("Model_SFT-GP-Strat1k") ? "Model_SFT-GP-Strat1k" : all[0];
    document.getElementById("model-b").value = all.includes("Model_GP-DPO") ? "Model_GP-DPO" : all.at(-1);
    document.getElementById("label-a").textContent = document.getElementById("model-a").value;
    document.getElementById("label-b").textContent = document.getElementById("model-b").value;
  } catch (err) {
    toast("Sunucu durumu alınamadı");
  }
}

function setStreaming(side, text) {
  state.outputs[side] = text;
  const el = document.getElementById(`output-${side.toLowerCase()}`);
  el.textContent = text || "Yanıt üretiliyor…";
  el.scrollTop = el.scrollHeight;
}

async function streamCompare() {
  const prompt = document.getElementById("prompt").value.trim();
  if (!prompt) return toast("Bir görev veya soru girin.");
  const modelA = document.getElementById("model-a").value;
  const modelB = document.getElementById("model-b").value;
  state.models = { A: modelA, B: modelB };
  document.getElementById("label-a").textContent = modelA;
  document.getElementById("label-b").textContent = modelB;
  state.outputs = { A: "", B: "" };
  setStreaming("A", "");
  setStreaming("B", "");
  document.getElementById("send-btn").disabled = true;
  document.getElementById("compare-btn").disabled = true;

  const res = await fetch("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt, model_a: modelA, model_b: modelB,
      profile: document.getElementById("profile").value,
      max_new_tokens: 512, temperature: 0.7, seed: 42
    })
  });
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop();
    for (const part of parts) {
      if (!part.startsWith("data: ")) continue;
      const payload = JSON.parse(part.slice(6));
      if (payload.type === "side") {
        document.getElementById(`telemetry-${payload.side.toLowerCase()}`).textContent = payload.model;
      } else if (payload.type === "token" && payload.side) {
        setStreaming(payload.side, state.outputs[payload.side] + payload.text);
      } else if (payload.type === "done" && payload.side) {
        const eos = payload.eos ? "EOS ✓" : "uzunluk sınırı";
        const kl = payload.kl_mean == null ? "" : ` · D_KL ${payload.kl_mean.toExponential(3)}`;
        document.getElementById(`telemetry-${payload.side.toLowerCase()}`).textContent = `${eos} · ~${payload.tokens} token${kl}`;
      } else if (payload.type === "error") {
        const side = payload.side || "A";
        setStreaming(side, `Durum: ${payload.message}`);
        toast(payload.message);
      }
    }
  }
  document.getElementById("send-btn").disabled = false;
  document.getElementById("compare-btn").disabled = false;
}

document.getElementById("send-btn").addEventListener("click", streamCompare);
document.getElementById("compare-btn").addEventListener("click", streamCompare);
document.getElementById("prompt").addEventListener("input", e => document.getElementById("char-count").textContent = `${e.target.value.length} karakter`);

document.querySelectorAll(".vote-btn").forEach(button => button.addEventListener("click", async () => {
  const prompt = document.getElementById("prompt").value.trim();
  if (!prompt || (!state.outputs.A && !state.outputs.B)) return toast("Önce iki yanıtı oluşturun.");
  const side = button.dataset.side;
  const chosen = state.outputs[side];
  const rejected = state.outputs[side === "A" ? "B" : "A"];
  const res = await fetch("/api/preferences", {
    method: "POST", headers: {"Content-Type":"application/json"},
    body: JSON.stringify({
      prompt, chosen, rejected,
      model_a: state.models.A, model_b: state.models.B,
      profile: document.getElementById("profile").value
    })
  });
  const data = await res.json();
  document.querySelectorAll(".vote-btn").forEach(b => b.classList.remove("selected"));
  button.classList.add("selected");
  toast(`Tercih kaydedildi · ${data.count}`);
  refreshPreferences();
}));

async function refreshPreferences() {
  const data = await api("/api/preferences");
  document.getElementById("preference-count").textContent = data.count;
  const list = document.getElementById("preference-list");
  if (!data.count) {
    list.innerHTML = '<div class="empty-state">Henüz oylama yapılmadı.</div>';
    return;
  }
  list.innerHTML = data.items.slice().reverse().map((item, i) => `
    <details class="pref-item" ${i === 0 ? "open" : ""}>
      <summary>${item.model_a || "Model"} / ${item.model_b || "Model"} · Tercih kaydı</summary>
      <p><b>Prompt</b><br>${escapeHtml(item.prompt)}</p>
      <p><b>Chosen</b><br>${escapeHtml(item.chosen)}</p>
      <p><b>Rejected</b><br>${escapeHtml(item.rejected)}</p>
    </details>`).join("");
}
function escapeHtml(value) { const div = document.createElement("div"); div.textContent = value; return div.innerHTML; }

function download(url) { window.location.href = url; }
document.getElementById("download-jsonl").addEventListener("click", () => download("/api/preferences/export/jsonl"));
document.getElementById("download-md").addEventListener("click", () => download("/api/preferences/export/markdown"));
document.getElementById("export-session").addEventListener("click", () => download("/api/preferences/export/markdown"));

function chartDefaults() {
  Chart.defaults.font.family = "Inter";
  Chart.defaults.color = getComputedStyle(document.body).getPropertyValue("--muted");
  return { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: getComputedStyle(document.body).getPropertyValue("--text") } } } };
}

function renderCharts() {
  if (!state.benchmark) return;
  const sft = state.benchmark.sft_ablation;
  const generations = state.benchmark.generations;
  const configs = [
    ["chart-sft", "bar", {
      labels: sft.map(x => x.model.replace("Model_", "")),
      datasets: [{ label: "Eğitim süresi (dk)", data: sft.map(x => x.seconds / 60), backgroundColor: "#6d75ef" }]
    }],
    ["chart-eos", "bar", {
      labels: generations.map(x => x.model.replace("Model_", "")),
      datasets: [
        { label: "Tamamlanma oranı", data: generations.map(x => x.finished_frac), backgroundColor: "#35b8aa" },
        { label: "Ortalama token / 512", data: generations.map(x => x.tokens_mean / 512), backgroundColor: "#e9a23b" }
      ]
    }],
    ["chart-kl", "line", {
      labels: generations.filter(x => x.kl_mean).map(x => x.model.replace("Model_", "")),
      datasets: [{ label: "Mean D_KL", data: generations.filter(x => x.kl_mean).map(x => x.kl_mean), borderColor: "#7d86ff", backgroundColor: "rgba(125,134,255,.12)", fill: true, tension: .35 }]
    }]
  ];
  configs.forEach(([id, type, data]) => {
    if (state.charts[id]) state.charts[id].destroy();
    state.charts[id] = new Chart(document.getElementById(id), { type, data, options: chartDefaults() });
  });
}

init();
