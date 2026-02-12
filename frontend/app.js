const $ = (id) => document.getElementById(id);

function setStatus(kind, text) {
  const el = $("status");
  el.className = "status";
  el.classList.add(kind);
  el.textContent = text;
}

function setOutput(obj) {
  const el = $("output");
  if (typeof obj === "string") {
    el.textContent = obj;
    return;
  }
  el.textContent = JSON.stringify(obj ?? {}, null, 2);
}

function toggleDailyConfig(model) {
  const wrap = $("dailyConfigWrap");
  const isDaily = model === "gp" || model === "hybrid";
  wrap.style.display = isDaily ? "block" : "none";
}

async function apiGet(path) {
  const res = await fetch(path, { headers: { accept: "application/json" } });
  const text = await res.text();

  let body;
  try {
    body = JSON.parse(text);
  } catch {
    body = { raw: text };
  }

  if (!res.ok) {
    const msg = body?.detail ?? `HTTP ${res.status}`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }

  return body;
}

function buildForecastUrl() {
  const model = $("model").value;
  const cfg = $("config").value;

  const qs = new URLSearchParams();
  qs.set("model", model);
  if (model !== "lstm") qs.set("config", cfg);

  return `/api/forecast?${qs.toString()}`;
}

function drawChart(timestamps, values) {
  const canvas = document.getElementById("chart");
  if (!canvas) return;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  const xs = (timestamps || []).map((_, i) => i);
  const ys = (values || []).map((v) => Number(v));
  // compute bounds, scales and offsets
  //...

  // grid
  ctx.strokeStyle = "rgba(17,24,39,0.10)";
  ctx.lineWidth = 1;
  //...
  // lines
  //...
  // labels
  //...
  ctx.fillStyle = "rgba(17,24,39,0.75)";
  ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";
}


async function onHealth() {
  setStatus("loading", "checking");
  try {
    const data = await apiGet("/api/health");
    setOutput(data);
    setStatus("ok", "ok");
  } catch (e) {
    setOutput({ detail: String(e.message || e) });
    setStatus("err", "error");
  }
}

async function onForecast() {
  setStatus("loading", "running");
  try {
    const url = buildForecastUrl();
    const data = await apiGet(url);
    setOutput(data);
    setStatus("ok", "done");
    const ts = data.timestamps || [];
    const ys = data.prices_eur_mwh || [];
    // drawChart(ts, ys);

  } catch (e) {
    setOutput({ detail: String(e.message || e) });
    setStatus("err", "failed");
  }
}

function main() {
  $("model").addEventListener("change", (e) => toggleDailyConfig(e.target.value));
  $("btnForecast").addEventListener("click", onForecast);
  $("btnHealth").addEventListener("click", onHealth);

  toggleDailyConfig($("model").value);
  setStatus("idle", "idle");
  setOutput("Ready.");
}

main();
