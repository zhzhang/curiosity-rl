"""Local page that shows every console, its reconstruction, and the losses.

The training process serves the page. Open the printed URL in a browser.
Each console shows the 64×64 picture that policy step actually saw, the
reconstruction of that picture, the absolute error, and the buttons that
step pressed.
Brighter pixels in the error image are the spots the reconstruction misses.

Every learner update is kept in memory, and every gameplay step is written
to a temporary directory, for the life of the process. The charts draw from
the first update. The slider replays the frames, and the marker on the
charts is the update at that env step.
"""

from __future__ import annotations

import json
import struct
import tempfile
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from curiosity_rl.mario.env import BUTTONS, POLICY_BUTTONS

_SCALAR_KEYS = (
    "loss",
    "model",
    "recon",
    "dyn",
    "rep",
    "reward",
    "cont",
    "actor",
    "actor_policy",
    "actor_entropy",
    "value",
    "kl",
    "entropy",
    "intrinsic",
)
_LIST_KEYS = (
    "recon_channels",
    "dyn_groups",
    "rep_groups",
    "kl_groups",
    "actor_buttons",
    "actor_policy_buttons",
    "actor_entropy_buttons",
)
_KINDS = ("frame", "seen", "recon", "error")

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Mario curiosity</title>
<style>
  body { margin: 0; font: 15px/1.45 ui-sans-serif, system-ui, sans-serif;
         background: #111; color: #eee; font-variant-numeric: tabular-nums; }
  main { padding: 24px; }
  #consoles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; align-items: start; }
  .card { background: #181818; padding: 12px; min-width: 0; }
  .card h1 { font-size: 15px; }
  .tile { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px; align-items: start; }
  .row { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
  .action { margin: 0; min-width: 4.5em; }
  .action-label { color: #888; font-size: 12px; margin: 0 0 4px; }
  .action p { margin: 0; color: #eee; font-size: 13px; line-height: 1.35; white-space: pre-line; }
  img.small { width: 100%; height: auto; aspect-ratio: 1; image-rendering: pixelated; background: #000; display: block; }
  figure { margin: 0; min-width: 0; }
  figcaption { color: #bbb; font-size: 12px; margin-top: 4px; overflow-wrap: anywhere; }
  canvas { width: 100%; height: 280px; background: #1b1b1b; display: block; cursor: pointer; }
  h1 { font-size: 18px; font-weight: 600; margin: 0 0 8px; }
  h2 { font-size: 16px; font-weight: 600; margin: 28px 0 8px; }
  p { margin: 0 0 12px; color: #bbb; max-width: 760px; }
  .scrub { display: flex; gap: 12px; align-items: center; margin: 0 0 16px; }
  #scrub { flex: 1; accent-color: #7CFFB2; }
  button { background: #222; color: #eee; border: 1px solid #444; padding: 6px 12px; }
  button.on { background: #7CFFB2; color: #111; border-color: #7CFFB2; }
  #legend { display: flex; flex-wrap: wrap; gap: 8px 14px; margin: 0 0 8px; }
  #legend label { display: flex; align-items: center; gap: 6px; color: #ddd; }
  #legend i { width: 10px; height: 10px; display: inline-block; }
  #legend b { color: #fff; font-weight: 600; }
  label.own { color: #ddd; }
  select { background: #181818; color: #eee; border: 1px solid #444; padding: 4px 8px; }
  table { border-collapse: collapse; margin-top: 8px; }
  td { padding: 2px 12px 2px 0; }
  td.num { text-align: right; }
  #when { color: #eee; min-width: 16em; }
</style>
</head>
<body>
<main>
  <h1>Consoles</h1>
  <p id="hotspots">Each panel is one game. Seen is the 64×64 picture that console's policy received.</p>
  <div class="scrub">
    <button type="button" id="live" class="on">Live</button>
    <input id="scrub" type="range" min="0" max="0" value="0" aria-label="Gameplay history">
    <span id="when">waiting for the first frame</span>
  </div>
  <div id="consoles">
    <section class="card">
      <h1>Console 1</h1>
      <div class="tile">
        <div class="row">
          <figure>
            <img data-kind="seen" id="seen" class="small" alt="64 by 64 frame the model sees" src="/seen/0.png">
            <figcaption>Seen</figcaption>
          </figure>
          <figure>
            <img data-kind="recon" id="recon" class="small" alt="world-model reconstruction" src="/recon/0.png">
            <figcaption>Reconstruction</figcaption>
          </figure>
          <figure>
            <img data-kind="error" id="error" class="small" alt="absolute error, brighter where the model misses" src="/error/0.png">
            <figcaption>Error</figcaption>
          </figure>
        </div>
        <div class="action">
          <div class="action-label">Action</div>
          <p data-action>—</p>
        </div>
      </div>
    </section>
  </div>

  <h2>Losses from the first update</h2>
  <p id="stats">waiting for the first update</p>
  <div id="legend"></div>
  <label class="own"><input id="own-scale" type="checkbox" checked> Own scale for each line</label>
  <canvas id="loss" width="960" height="280"></canvas>
  <p id="axis"></p>
  <table id="mix"></table>

  <h2>Parts of one loss</h2>
  <p id="part-help"></p>
  <select id="part-which" aria-label="Which loss to split"></select>
  <canvas id="parts" width="960" height="280"></canvas>
  <table id="part-table"></table>
</main>
<script>
const TERMS = [
  ["recon", "reconstruction", "#7CFFB2", true],
  ["dyn", "dynamics", "#7CB7FF", true],
  ["rep", "representation", "#C79BFF", true],
  ["reward", "reward", "#FFD27C", true],
  ["cont", "continue", "#FF9B7C", true],
  ["actor", "actor", "#FF7CB7", true],
  ["value", "value", "#7CFFF6", true],
  ["loss", "total", "#ffffff", false],
  ["kl", "kl", "#9AA0FF", false],
  ["intrinsic", "intrinsic", "#FFE56B", false],
  ["actor_policy", "actor policy", "#FFB0D4", false],
  ["actor_entropy", "actor entropy", "#D4B0FF", false]
];
const TERM_KEYS = ["recon", "dyn", "rep", "reward", "cont", "actor", "value"];
const PARTS = [
  ["recon_channels", "Reconstruction, by color channel"],
  ["dyn_groups", "Dynamics term, by latent group"],
  ["rep_groups", "Representation term, by latent group"],
  ["kl_groups", "KL before the free-nat floor, by latent group"],
  ["actor_buttons", "Actor term, by button"],
  ["actor_policy_buttons", "Actor policy term, by button"],
  ["actor_entropy_buttons", "Actor entropy bonus, by button"]
];
const PART_HELP = {
  recon_channels: "Red, green, and blue shares of the squared error. They sum to the reconstruction term.",
  dyn_groups: "Each latent group's share of max(0, KL − 1 nat), multiplied by 1. The shares sum to the dynamics term.",
  rep_groups: "The same split as dynamics, multiplied by 0.1. The shares sum to the representation term.",
  kl_groups: "KL of each latent group before the free-nat floor. The groups sum to the KL.",
  actor_buttons: "Policy term plus entropy bonus for each button. The buttons sum to the actor term.",
  actor_policy_buttons: "Minus the mean of that button's log probability times the advantage. The buttons sum to the policy part of the actor.",
  actor_entropy_buttons: "Minus the entropy coefficient times that button's entropy. The buttons sum to the entropy part of the actor."
};
const PARENT = {
  recon_channels: "recon",
  dyn_groups: "dyn",
  rep_groups: "rep",
  kl_groups: "kl",
  actor_buttons: "actor",
  actor_policy_buttons: "actor_policy",
  actor_entropy_buttons: "actor_entropy"
};
const CHANNELS = ["R", "G", "B"];
const CHANNEL_COLORS = ["#ff5c5c", "#5dff5c", "#5c9dff"];
const names = { seen: "seen", recon: "recon", error: "error" };

const root = document.getElementById("consoles");
const template = root.querySelector(".card");
const hotspots = document.getElementById("hotspots");
const stats = document.getElementById("stats");
const axis = document.getElementById("axis");
const scrub = document.getElementById("scrub");
const when = document.getElementById("when");
const liveBtn = document.getElementById("live");
const legend = document.getElementById("legend");
const ownScale = document.getElementById("own-scale");
const lossCanvas = document.getElementById("loss");
const partsCanvas = document.getElementById("parts");
const partWhich = document.getElementById("part-which");
const partHelp = document.getElementById("part-help");
const mix = document.getElementById("mix");
const partTable = document.getElementById("part-table");

let rows = [];
let plays = [];
let buttons = ["A", "B", "select", "start", "up", "down", "left", "right"];
let policyButtons = ["A", "B", "up", "down", "left", "right"];
let live = true;
let playIndex = 0;
let pinnedUpdate = null;
let consoles = 1;

TERMS.forEach(([key, label, color, on]) => {
  const item = document.createElement("label");
  item.innerHTML = '<input type="checkbox"' + (on ? " checked" : "") + ' data-key="' + key
    + '"> <i style="background:' + color + '"></i> ' + label + ' <b data-now="' + key + '">—</b>';
  legend.appendChild(item);
});
PARTS.forEach(([key, label]) => {
  const option = document.createElement("option");
  option.value = key;
  option.textContent = label;
  partWhich.appendChild(option);
});

function actionText(report) {
  if (typeof report !== "number" || !Number.isFinite(report)) return "—";
  const pressed = [];
  for (let i = 0; i < buttons.length; i++) {
    if ((report & (1 << i)) !== 0) pressed.push(buttons[i]);
  }
  return pressed.length ? pressed.join("\\n") : "none";
}
function fmt(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const mag = Math.abs(value);
  if (mag !== 0 && mag < 0.001) return value.toExponential(2);
  return value.toFixed(4);
}
function ensure(count) {
  while (root.children.length < count) {
    const card = template.cloneNode(true);
    card.querySelectorAll("img").forEach((img) => img.removeAttribute("id"));
    root.appendChild(card);
  }
  while (root.children.length > count) root.removeChild(root.lastElementChild);
  Array.from(root.children).forEach((card, index) => {
    card.querySelector("h1").textContent = "Console " + (index + 1);
  });
}
function checkedKeys() {
  return Array.from(legend.querySelectorAll("input:checked")).map((box) => box.dataset.key);
}
function cursorIndex() {
  if (!rows.length) return null;
  if (pinnedUpdate !== null) return Math.min(pinnedUpdate, rows.length - 1);
  if (!plays.length) return rows.length - 1;
  const step = plays[Math.min(playIndex, plays.length - 1)].step;
  let best = 0;
  for (let i = 0; i < rows.length; i++) {
    if (rows[i].step <= step) best = i;
    else break;
  }
  return best;
}
function playForStep(step) {
  let best = 0;
  for (let i = 0; i < plays.length; i++) {
    if (plays[i].step <= step) best = i;
    else break;
  }
  return best;
}
function showPlay() {
  if (!plays.length) {
    when.textContent = "waiting for the first frame";
    scrub.disabled = true;
    return;
  }
  playIndex = Math.min(Math.max(playIndex, 0), plays.length - 1);
  scrub.disabled = false;
  scrub.max = String(plays.length - 1);
  scrub.value = String(playIndex);
  const play = plays[playIndex];
  when.textContent = (live ? "live" : "scrubbing")
    + " · env step " + play.step
    + " · frame " + (playIndex + 1) + " of " + plays.length;
  if (typeof play.frame_error === "number") {
    hotspots.textContent = "mean absolute error " + play.frame_error.toFixed(3)
      + " on this frame — brighter pixels are where the reconstruction misses";
  }
  ensure(consoles);
  Array.from(root.querySelectorAll("[data-action]")).forEach((node, index) => {
    const reports = play.actions;
    const report = Array.isArray(reports) ? reports[index] : null;
    node.textContent = actionText(report);
  });
  Array.from(root.querySelectorAll("img")).forEach((img) => {
    const card = img.closest(".card");
    const consoleIndex = Array.from(root.children).indexOf(card);
    const next = "/play/" + playIndex + "/" + names[img.dataset.kind] + "/" + consoleIndex + ".png";
    if (img.getAttribute("src") !== next) img.src = next;
  });
}
function seriesOf(key) {
  return rows.map((row) => (typeof row[key] === "number" ? row[key] : null));
}
function componentSeries(key) {
  let width = 0;
  rows.forEach((row) => {
    if (Array.isArray(row[key])) width = Math.max(width, row[key].length);
  });
  const out = [];
  for (let i = 0; i < width; i++) {
    out.push(rows.map((row) => {
      const part = row[key];
      return Array.isArray(part) && typeof part[i] === "number" ? part[i] : null;
    }));
  }
  return out;
}
function componentNames(key, count) {
  if (key === "recon_channels") return CHANNELS.slice(0, count);
  if (key.indexOf("actor_") === 0) {
    return Array.from({ length: count }, (_, i) => policyButtons[i] || ("button " + i));
  }
  return Array.from({ length: count }, (_, i) => "z" + i);
}
function componentColors(key, count) {
  if (key === "recon_channels") return CHANNEL_COLORS.slice(0, count);
  const colors = [];
  for (let i = 0; i < count; i++) {
    const hue = Math.round((i * 137.508) % 360);
    colors.push("hsl(" + hue + " 65% 62%)");
  }
  return colors;
}
function drawChart(canvas, listed, cursor) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 640;
  const height = canvas.clientHeight || 280;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#333";
  ctx.strokeRect(0.5, 0.5, width - 1, height - 1);
  let sharedLo = Infinity;
  let sharedHi = -Infinity;
  let any = false;
  listed.forEach((series) => {
    series.values.forEach((value) => {
      if (value === null) return;
      any = true;
      if (value < sharedLo) sharedLo = value;
      if (value > sharedHi) sharedHi = value;
    });
  });
  if (!any) return;
  const pad = 8;
  const separate = ownScale.checked;
  function stroke(values, color, lo, hi) {
    const span = hi - lo || 1;
    ctx.beginPath();
    let drawing = false;
    const n = values.length;
    values.forEach((value, i) => {
      if (value === null) { drawing = false; return; }
      const x = n === 1 ? width / 2 : (i / (n - 1)) * (width - pad * 2) + pad;
      const y = height - pad - ((value - lo) / span) * (height - pad * 2);
      if (!drawing) { ctx.moveTo(x, y); drawing = true; }
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  if (!separate && sharedLo < 0 && sharedHi > 0) {
    const y = height - pad - ((0 - sharedLo) / (sharedHi - sharedLo || 1)) * (height - pad * 2);
    ctx.strokeStyle = "#333";
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(width - pad, y);
    ctx.stroke();
  }
  listed.forEach((series) => {
    let lo = sharedLo;
    let hi = sharedHi;
    if (separate) {
      lo = Infinity;
      hi = -Infinity;
      series.values.forEach((value) => {
        if (value === null) return;
        if (value < lo) lo = value;
        if (value > hi) hi = value;
      });
      if (lo === Infinity) return;
    }
    stroke(series.values, series.color, lo, hi);
  });
  if (cursor !== null && rows.length) {
    const n = rows.length;
    const x = n === 1 ? width / 2 : (cursor / (n - 1)) * (width - pad * 2) + pad;
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, pad);
    ctx.lineTo(x, height - pad);
    ctx.stroke();
  }
  ctx.fillStyle = "#888";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  if (!separate) {
    ctx.fillText(fmt(sharedHi), pad + 2, 16);
    ctx.fillText(fmt(sharedLo), pad + 2, height - 12);
  }
}
function fillTable(table, items, parentValue) {
  table.replaceChildren();
  if (!items.length) return;
  const sum = items.reduce((total, item) => total + item.value, 0);
  const caption = document.createElement("caption");
  caption.textContent = "sums to " + fmt(sum)
    + (typeof parentValue === "number" ? " · loss term " + fmt(parentValue) : "");
  caption.style.captionSide = "top";
  caption.style.textAlign = "left";
  caption.style.color = "#bbb";
  caption.style.marginBottom = "6px";
  table.appendChild(caption);
  items.slice().sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).forEach((item) => {
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    name.textContent = item.name;
    const num = document.createElement("td");
    num.className = "num";
    num.textContent = fmt(item.value);
    const share = document.createElement("td");
    share.className = "num";
    share.textContent = sum !== 0 ? (100 * item.value / sum).toFixed(1) + "%" : "—";
    if (item.color) name.style.color = item.color;
    tr.append(name, num, share);
    table.appendChild(tr);
  });
}
function render() {
  liveBtn.classList.toggle("on", live);
  liveBtn.textContent = live ? "Live" : "Paused";
  showPlay();
  const cursor = cursorIndex();
  const row = cursor === null ? null : rows[cursor];
  legend.querySelectorAll("b[data-now]").forEach((node) => {
    node.textContent = row ? fmt(row[node.dataset.now]) : "—";
  });
  if (!row) {
    stats.textContent = "waiting for the first update";
    axis.textContent = "";
  } else {
    const bits = TERM_KEYS.map((key) => key + " " + fmt(row[key]));
    stats.textContent = "update " + row.update + " of " + rows.length
      + " · env step " + row.step
      + " · loss " + fmt(row.loss) + " = " + bits.join(" + ");
    axis.textContent = "update 1 (env step " + rows[0].step + ") through update "
      + rows.length + " (env step " + rows[rows.length - 1].step + ")"
      + " · also kl " + fmt(row.kl)
      + " · entropy " + fmt(row.entropy)
      + " · intrinsic " + fmt(row.intrinsic);
  }
  const colors = Object.fromEntries(TERMS.map(([key, , color]) => [key, color]));
  drawChart(lossCanvas, checkedKeys().map((key) => ({
    color: colors[key],
    values: seriesOf(key),
  })), cursor);
  fillTable(mix, row ? TERM_KEYS.filter((key) => typeof row[key] === "number").map((key) => ({
    name: key,
    value: row[key],
    color: colors[key],
  })) : [], row ? row.loss : null);

  const partKey = partWhich.value;
  partHelp.textContent = PART_HELP[partKey] || "";
  const parts = componentSeries(partKey);
  const partColors = componentColors(partKey, parts.length);
  drawChart(partsCanvas, parts.map((values, index) => ({
    color: partColors[index],
    values: values,
  })), cursor);
  const namesForParts = componentNames(partKey, parts.length);
  const atCursor = row && Array.isArray(row[partKey]) ? row[partKey] : [];
  fillTable(partTable, atCursor.map((value, index) => ({
    name: namesForParts[index] || String(index),
    value: value,
    color: partColors[index],
  })), row ? row[PARENT[partKey]] : null);
}
function placeOnChart(canvas, event) {
  if (!rows.length) return;
  const rect = canvas.getBoundingClientRect();
  const pad = 8;
  const t = (event.clientX - rect.left - pad) / Math.max(1, rect.width - pad * 2);
  const index = Math.round(Math.min(1, Math.max(0, t)) * (rows.length - 1));
  live = false;
  pinnedUpdate = index;
  if (plays.length) playIndex = playForStep(rows[index].step);
  render();
}
function bindChart(canvas) {
  canvas.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    const move = (ev) => placeOnChart(canvas, ev);
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    move(event);
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  });
}
bindChart(lossCanvas);
bindChart(partsCanvas);
legend.addEventListener("change", render);
ownScale.addEventListener("change", render);
partWhich.addEventListener("change", render);
scrub.addEventListener("input", () => {
  live = false;
  pinnedUpdate = null;
  playIndex = Number(scrub.value);
  render();
});
liveBtn.addEventListener("click", () => {
  live = !live;
  if (live) {
    pinnedUpdate = null;
    playIndex = Math.max(0, plays.length - 1);
  }
  render();
});
document.addEventListener("keydown", (event) => {
  if (event.target.closest && event.target.closest("input, select, textarea")) return;
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  if (!plays.length) return;
  event.preventDefault();
  const jump = event.shiftKey ? 10 : 1;
  const delta = event.key === "ArrowRight" ? jump : -jump;
  live = false;
  pinnedUpdate = null;
  playIndex = Math.min(plays.length - 1, Math.max(0, playIndex + delta));
  render();
});

let busy = false;
async function tick() {
  if (busy) return;
  busy = true;
  try {
    const data = await (await fetch(
      "/metrics.json?metrics_from=" + rows.length + "&play_from=" + plays.length + "&t=" + Date.now()
    )).json();
    if (data.metrics_from !== rows.length || data.play_from !== plays.length) {
      rows = [];
      plays = [];
      return;
    }
    if (Array.isArray(data.buttons) && data.buttons.length) buttons = data.buttons;
    if (Array.isArray(data.policy_buttons) && data.policy_buttons.length) {
      policyButtons = data.policy_buttons;
    }
    if (typeof data.consoles === "number") consoles = data.consoles;
    (data.metrics || []).forEach((row) => rows.push(row));
    (data.play || []).forEach((play) => plays.push(play));
    if (live && plays.length) {
      playIndex = plays.length - 1;
      pinnedUpdate = null;
    }
    render();
  } catch (err) {
    stats.textContent = "metrics unavailable";
  } finally {
    busy = false;
  }
}
setInterval(tick, 500);
tick();
</script>
</body>
</html>
"""


def error_hotspots(observed: np.ndarray, reconstruction: np.ndarray) -> np.ndarray:
    """Absolute per-pixel error as a black → red → yellow → white image.

    `observed` and `reconstruction` are uint8 HWC RGB of the same shape.
    Channel error is averaged, then square-rooted so a modest miss still
    reads as a hotspot.
    """
    seen = np.ascontiguousarray(observed)
    recon = np.ascontiguousarray(reconstruction)
    if seen.shape != recon.shape or seen.ndim != 3 or seen.shape[-1] != 3:
        raise ValueError(f"expected matching HWC RGB, got {seen.shape} and {recon.shape}")
    delta = np.abs(seen.astype(np.float32) - recon.astype(np.float32)).mean(axis=-1) / 255.0
    heat = np.sqrt(np.clip(delta, 0.0, 1.0))
    red = np.clip(heat * 3.0, 0.0, 1.0)
    green = np.clip(heat * 3.0 - 1.0, 0.0, 1.0)
    blue = np.clip(heat * 3.0 - 2.0, 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255.0).astype(np.uint8)


def encode_png(rgb: np.ndarray) -> bytes:
    """RGB uint8 HWC to a PNG byte string. Uses only the standard library."""
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB, got {image.shape}")
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
            chunk(b"IDAT", zlib.compress(raw, 1)),
            chunk(b"IEND", b""),
        )
    )


def _paeth(left: int, up: int, upper_left: int) -> int:
    estimate = left + up - upper_left
    pa = abs(estimate - left)
    pb = abs(estimate - up)
    pc = abs(estimate - upper_left)
    if pa <= pb and pa <= pc:
        return left
    if pb <= pc:
        return up
    return upper_left


def decode_png(data: bytes) -> np.ndarray:
    """8-bit RGB PNG to uint8 HWC. Interlaced and paletted files are rejected."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("not a png")
    pos = 8
    width = height = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        tag = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit, color, comp, filt, inter = struct.unpack(">IIBBBBB", chunk)
            if (bit, color, comp, filt, inter) != (8, 2, 0, 0, 0):
                raise ValueError("only non-interlaced 8-bit RGB PNGs are supported")
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    if width is None or height is None:
        raise ValueError("png is missing IHDR")
    raw = zlib.decompress(bytes(idat))
    stride = width * 3
    rows = []
    prev = bytearray(stride)
    cursor = 0
    for _ in range(height):
        filt = raw[cursor]
        cursor += 1
        row = bytearray(raw[cursor : cursor + stride])
        cursor += stride
        if filt == 1 or filt == 3 or filt == 4:
            for x in range(stride):
                left = row[x - 3] if x >= 3 else 0
                up = prev[x]
                upper_left = prev[x - 3] if x >= 3 else 0
                if filt == 1:
                    row[x] = (row[x] + left) & 255
                elif filt == 3:
                    row[x] = (row[x] + ((left + up) // 2)) & 255
                else:
                    row[x] = (row[x] + _paeth(left, up, upper_left)) & 255
        elif filt == 2:
            for x in range(stride):
                row[x] = (row[x] + prev[x]) & 255
        elif filt != 0:
            raise ValueError(f"bad png filter {filt}")
        prev = row
        rows.append(row)
    image = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(height, width, 3)
    return np.ascontiguousarray(image)


def _image_slot(path: str) -> tuple[str, int] | None:
    """`/frame.png` and `/frame/0.png` both name console 0 of the latest moment."""
    for name in _KINDS:
        if path == f"/{name}.png":
            return name, 0
        prefix = f"/{name}/"
        if path.startswith(prefix) and path.endswith(".png"):
            index = path[len(prefix) : -4]
            if index.isdigit():
                return name, int(index)
    return None


def _play_slot(path: str) -> tuple[int, str, int] | None:
    """`/play/<moment>/<kind>/<console>.png` names one stored gameplay step."""
    parts = path.split("/")
    if len(parts) != 5 or parts[1] != "play" or not parts[2].isdigit():
        return None
    kind = parts[3]
    filename = parts[4]
    if kind not in _KINDS or not filename.endswith(".png"):
        return None
    console = filename[:-4]
    if not console.isdigit():
        return None
    return int(parts[2]), kind, int(console)


def _query_int(query: dict[str, list[str]], key: str) -> int | None:
    raw = query.get(key)
    if not raw:
        return None
    try:
        return max(0, int(raw[0]))
    except ValueError:
        return None


def _action_reports(actions, count: int) -> list[int]:
    """One NES report per console, or a clear error when the batch disagrees."""
    reports = [int(action) for action in actions]
    if len(reports) != count:
        raise ValueError("actions must have one report per console")
    for report in reports:
        if report < 0 or report > 0xFF:
            raise ValueError(f"button report {report} is outside 0..255")
    return reports


class Viewer:
    """Serves gameplay history and every loss from the start of the run."""

    def __init__(self, port: int = 8765, host: str = "127.0.0.1"):
        self.port = port
        self.host = host
        self._lock = threading.Lock()
        blank = encode_png(np.zeros((240, 256, 3), dtype=np.uint8))
        tiny = encode_png(np.zeros((64, 64, 3), dtype=np.uint8))
        self._blank = {"frame": blank, "seen": tiny, "recon": tiny, "error": tiny}
        # PNG bytes live on disk. The list only keeps the step and the error.
        self._frames = tempfile.TemporaryDirectory(prefix="curiosity-viewer-")
        self._play: list[dict] = []
        self._history: list[dict] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                split = urlsplit(self.path)
                path = split.path
                query = parse_qs(split.query)
                play = _play_slot(path)
                slot = _image_slot(path)
                if path == "/":
                    body = _PAGE.encode()
                    content_type = "text/html; charset=utf-8"
                elif play is not None:
                    index, kind, console = play
                    body = viewer._png(kind, console, index)
                    if body is None:
                        self.send_error(404)
                        return
                    content_type = "image/png"
                elif slot is not None:
                    kind, console = slot
                    body = viewer._png(kind, console, None)
                    if body is None:
                        self.send_error(404)
                        return
                    content_type = "image/png"
                elif path == "/metrics.json":
                    body = json.dumps(
                        viewer._payload(
                            _query_int(query, "metrics_from"),
                            _query_int(query, "play_from"),
                        )
                    ).encode()
                    content_type = "application/json"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        self._handler = Handler

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        frames = self._frames
        self._frames = None
        if frames is not None:
            frames.cleanup()

    def _png(self, kind: str, console: int, index: int | None) -> bytes | None:
        with self._lock:
            directory = None if self._frames is None else self._frames.name
            if not self._play:
                if index is not None:
                    return None
                return self._blank[kind]
            if index is None:
                index = len(self._play) - 1
            if index < 0 or index >= len(self._play):
                return None
            if console < 0 or console >= self._play[index]["consoles"]:
                return None
        if directory is None:
            return None
        path = Path(directory) / str(index) / kind / f"{console}.png"
        if not path.is_file():
            return None
        return path.read_bytes()

    def _write_pngs(self, index: int, images: dict[str, list[bytes]]) -> None:
        root = Path(self._frames.name) / str(index)
        for kind, pngs in images.items():
            folder = root / kind
            folder.mkdir(parents=True, exist_ok=True)
            for console, png in enumerate(pngs):
                (folder / f"{console}.png").write_bytes(png)

    def _payload(self, metrics_from: int | None, play_from: int | None) -> dict:
        with self._lock:
            latest = self._play[-1] if self._play else None
            payload = {
                "frame_error": None if latest is None else latest["frame_error"],
                "consoles": 1 if latest is None else latest["consoles"],
                "metrics_total": len(self._history),
                "play_total": len(self._play),
                "channels": ["R", "G", "B"],
                "buttons": list(BUTTONS),
                "policy_buttons": list(POLICY_BUTTONS),
            }
            if metrics_from is not None:
                payload["metrics_from"] = metrics_from
                payload["metrics"] = list(self._history[metrics_from:])
            if play_from is not None:
                payload["play_from"] = play_from
                payload["play"] = [
                    {
                        "step": snap["step"],
                        "frame_error": snap["frame_error"],
                        "actions": snap.get("actions"),
                    }
                    for snap in self._play[play_from:]
                ]
            return payload

    def set_frame(self, rgb: np.ndarray) -> None:
        png = encode_png(rgb)
        with self._lock:
            if self._play:
                index = len(self._play) - 1
                fresh = False
            else:
                index = 0
                fresh = True
                self._play.append({"step": 0, "frame_error": None, "consoles": 1})
        if fresh:
            self._write_pngs(
                index,
                {
                    "frame": [png],
                    "seen": [self._blank["seen"]],
                    "recon": [self._blank["recon"]],
                    "error": [self._blank["error"]],
                },
            )
            return
        folder = Path(self._frames.name) / str(index) / "frame"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "0.png").write_bytes(png)

    def set_view(self, frame: np.ndarray, observed: np.ndarray, reconstruction: np.ndarray) -> None:
        """Publish one console. `set_views` publishes every running game."""
        self.set_views([frame], [observed], [reconstruction])

    def set_views(
        self,
        frames,
        observed,
        reconstructions,
        step: int | None = None,
        actions=None,
    ) -> None:
        """Append one matched moment for every console.

        `frames` are the NES pictures, `observed` are the 64×64 inputs the
        policy encoded, and `reconstructions` are the decoder outputs for
        those same inputs. All three sequences have the same length. `step`
        is the env-step count this moment belongs to. `actions` is one
        controller report per console, the buttons chosen for that picture.
        Moments stay in order for the life of the process.
        """
        frames = list(frames)
        observed = list(observed)
        reconstructions = list(reconstructions)
        count = len(frames)
        if count < 1 or len(observed) != count or len(reconstructions) != count:
            raise ValueError("frames, observations, and reconstructions must be the same non-empty length")
        reports = None if actions is None else _action_reports(actions, count)
        frame_pngs = []
        seen_pngs = []
        recon_pngs = []
        error_pngs = []
        maes = []
        for frame, seen, recon in zip(frames, observed, reconstructions):
            hot = error_hotspots(seen, recon)
            seen_u8 = np.ascontiguousarray(seen, dtype=np.uint8)
            recon_u8 = np.ascontiguousarray(recon, dtype=np.uint8)
            maes.append(float(np.abs(seen_u8.astype(np.float32) - recon_u8.astype(np.float32)).mean() / 255.0))
            frame_pngs.append(encode_png(frame))
            seen_pngs.append(encode_png(seen_u8))
            recon_pngs.append(encode_png(recon_u8))
            error_pngs.append(encode_png(hot))
        with self._lock:
            index = len(self._play)
            if step is None:
                step = self._play[-1]["step"] if self._play else 0
            # Reserve the slot before the files land so two moments cannot
            # take the same index. Readers treat a missing file as absent.
            self._play.append(
                {
                    "step": int(step),
                    "frame_error": float(np.mean(maes)),
                    "consoles": count,
                    "actions": reports,
                }
            )
        self._write_pngs(
            index,
            {
                "frame": frame_pngs,
                "seen": seen_pngs,
                "recon": recon_pngs,
                "error": error_pngs,
            },
        )

    def add_metrics(self, step: int, metrics: dict, update: int | None = None) -> None:
        """Append one learner update. Nothing already stored is dropped."""
        row: dict = {
            "step": int(step),
            "update": int(update if update is not None else len(self._history) + 1),
        }
        for key in _SCALAR_KEYS:
            if key in metrics and metrics[key] is not None:
                row[key] = float(metrics[key])
        for key in _LIST_KEYS:
            if key in metrics and metrics[key] is not None:
                row[key] = [float(value) for value in metrics[key]]
        with self._lock:
            if update is None:
                row["update"] = len(self._history) + 1
            self._history.append(row)
