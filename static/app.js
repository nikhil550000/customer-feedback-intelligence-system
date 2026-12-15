"use strict";

const $ = id => document.getElementById(id);
const categories = Array.from($("category").options).slice(1).map(o => o.value);
const colors = {
  Positive: "var(--green)",
  Neutral: "var(--gold)",
  Negative: "var(--red)",
  Unscored: "#8391a9"
};
const pageSize = 10;
const selector = $("model");
let activeModel = selector.value;
const modelName = key => Array.from(selector.options).find(o => o.value === key).text;
let batch = [],
  filtered = [],
  page = 0,
  selection;
const percent = x => (100 * x).toFixed(1) + "%";
const score = row => row.score === null ? "—" : percent(row.score);

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function badge(row) {
  return node("span", row.sentiment, "badge " + row.sentiment);
}

function overview() {
  $("queue").textContent = "⚑ Needs review (" + batch.filter(r => r.needs_review).length + ")";
  $("total").textContent = batch.length.toLocaleString("en-US");
  $("legend").replaceChildren();
  let offset = 0;
  const segments = [];
  for (const [label, color] of Object.entries(colors)) {
    const n = batch.filter(r => r.sentiment === label).length;
    if (!n && label === "Unscored") continue;
    const portion = n / batch.length;
    if (n) {
      const gap = Math.min(.003, portion / 4, (1 - portion) / 4);
      segments.push(color + " " + offset + "turn " + (offset + portion - gap) + "turn",
        "white " + (offset + portion - gap) + "turn " + (offset + portion) + "turn");
      offset += portion;
    }
    const button = node("button");
    const dot = node("i");
    dot.style.background = color;
    button.append(dot, label, node("b", n), node("span", percent(portion)));
    button.onclick = () => drill(label);
    $("legend").append(button);
  }
  $("ring").style.background = "conic-gradient(" + segments.join(",") + ")";

  const negative = batch.filter(r => r.sentiment === "Negative");
  $("negatives").textContent = negative.length + " total";
  $("bars").replaceChildren();
  const ranked = categories.map(name => [name, negative.filter(r => r.category === name).length])
    .sort((a, b) => b[1] - a[1]);
  const [leader, top] = ranked[0];
  for (const [name, n] of ranked) {
    const button = node("button");
    const track = node("span", undefined, "track");
    const fill = node("span");
    fill.style.width = percent(n / (top || 1));
    track.append(fill);
    button.append(name, track, node("b", n));
    button.onclick = () => drill("Negative", name);
    $("bars").append(button);
  }
  const ties = ranked.filter(([, n]) => n === top).length;
  $("summary").textContent = !top ? "No negative reviews in this batch." :
    ties > 1 ? ties + " categories share the lead with " + top + " negative reviews each." :
    leader + " accounts for " + top + " of " + negative.length +
    " negative reviews (" + percent(top / negative.length) + ").";
  $("drill").hidden = !top;
  $("drill").onclick = () => drill("Negative", ties === 1 ? leader : "");
}

function drill(sentiment = "", category = "", scroll = true) {
  $("queue").setAttribute("aria-pressed", "false");
  $("query").value = "";
  $("sentiment").value = sentiment;
  $("category").value = category;
  filter();
  if (scroll) document.querySelector(".reviews").scrollIntoView({
    behavior: "smooth"
  });
}

function filter() {
  const search = $("query").value.trim().toLowerCase();
  filtered = batch.filter(r => (!$("sentiment").value || r.sentiment === $("sentiment").value) &&
    ($("queue").getAttribute("aria-pressed") === "false" || r.needs_review) &&
    (!$("category").value || r.category === $("category").value) &&
    r.text.toLowerCase().includes(search));
  page = 0;
  table();
}

function table() {
  const start = page * pageSize;
  const visible = filtered.slice(start, start + pageSize);
  $("rows").replaceChildren();
  $("count").textContent = filtered.length;
  for (const row of visible) {
    const tr = node("tr");
    const text = node("button", row.text, "plain");
    text.onclick = () => detail(row, false);
    const td = node("td"),
      label = node("td");
    td.append(text);
    label.append(badge(row));
    const low = row.needs_review;
    tr.append(td, label, node("td", row.category), node("td", score(row) + (low ? " ⚑" : ""), low ? "low" : ""));
    $("rows").append(tr);
  }
  $("range").textContent = visible.length ?
    (start + 1) + "–" + (start + visible.length) + " of " + filtered.length : "No matching reviews";
  $("prev").disabled = !page;
  $("next").disabled = start + pageSize >= filtered.length;
  $("export").disabled = !filtered.length;
}
for (const field of ["query", "sentiment", "category"]) $(field).oninput = filter;
$("clear").onclick = () => drill("", "", false);
$("queue").onclick = () => {
  $("queue").setAttribute("aria-pressed", String($("queue").getAttribute("aria-pressed") !== "true"));
  filter();
};
$("prev").onclick = () => {
  page--;
  table();
};
$("next").onclick = () => {
  page++;
  table();
};

function exportCsv() {
  function quote(value) {
    // Guard against spreadsheet formula interpretation, including leading spaces.
    const safe = /^\s*[=+@\-\t\r]/.test(value) ? "'" + value : value;
    return '"' + safe.replaceAll('"', '""') + '"';
  }
  const lines = filtered.map(r => [r.text, r.sentiment, r.category, String(r.score ?? ""), r.cues.join("; "), r.topics.slice(1).join("; "), r.review_reason, modelName(activeModel)]
    .map(quote).join(","));
  lines.unshift("review,sentiment,category,model_score,category_matches,secondary_topics,review_reason,model");
  const link = node("a");
  link.href = URL.createObjectURL(new Blob(["\ufeff" + lines.join("\r\n")], {
    type: "text/csv;charset=utf-8"
  }));
  link.download = "review-results.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
$("export").onclick = exportCsv;

function modal(panel, title) {
  for (const id of ["entry", "detail", "method"]) $(id).hidden = panel !== id;
  $("title").textContent = title;
  $("error").hidden = true;
  if (!$("modal").open) $("modal").showModal();
}

function form(single) {
  $("entry").reset();
  $("one").hidden = $("review").disabled = !single;
  $("many").hidden = $("file").disabled = single;
  $("review").required = single;
  $("file").required = !single;
  $("submit").textContent = single ? "Analyze review" : "Import and analyze";
  modal("entry", single ? "Analyze a review" : "Import reviews");
  if (single) $("review").focus();
}

function detail(row, add) {
  selection = row;
  $("quote").textContent = row.text;
  $("prediction").replaceChildren(badge(row), "  " + row.category + " · " + score(row));
  $("reason").textContent = row.cues.length ? "Category matches “" + row.cues.join("”, “") + "”." :
    "No category keywords matched.";
  if (row.topics.length > 1) $("reason").textContent += " Also mentions " + row.topics.slice(1).join(", ") + ".";
  $("caution").textContent = row.review_reason || "Check the original wording before taking action.";
  $("add").hidden = $("again").hidden = !add;
  modal("detail", "Review details · " + modelName(activeModel));
}
$("about").onclick = () => {
  for (const row of document.querySelectorAll("#method tbody tr")) {
    row.classList.toggle("winner", row.dataset.name === modelName(activeModel));
  }
  modal("method", "Model performance");
};
$("close").onclick = () => $("modal").close();
$("again").onclick = $("single").onclick = () => form(true);
$("bulk").onclick = () => form(false);
$("add").onclick = () => {
  setBatch([selection, ...batch], "Edited batch");
  $("modal").close();
};

function setBatch(rows, name, skipped = 0, isSample = false) {
  batch = rows;
  $("source").textContent = name + (skipped ? " · " + skipped + " blank skipped" : "");
  $("reset").hidden = isSample;
  $("status").hidden = true;
  overview();
  drill("", "", false);
}
async function analyze(data, key = activeModel) {
  data.set("model", key);
  const response = await fetch("/analyze", {
    method: "POST",
    body: data
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error);
  if (result.model !== key) throw Error("The selected model did not return results.");
  return result;
}
function busy(state) {
  for (const id of ["bulk", "single", "reset", "model", "submit"]) $(id).disabled = state;
  $("entry").setAttribute("aria-busy", String(state));
}
function statusMessage(message, error = false) {
  $("status").hidden = false;
  $("status").classList.toggle("loading", !error);
  $("status").textContent = message;
}
$("entry").onsubmit = async event => {
  event.preventDefault();
  const data = new FormData($("entry"));
  const label = $("submit").textContent;
  busy(true);
  $("error").hidden = true;
  $("submit").textContent = "Analyzing with " + modelName(activeModel) + "…";
  try {
    const result = await analyze(data);
    if (!$("modal").open) return;
    if (data.has("review")) detail(result.rows[0], true);
    else {
      setBatch(result.rows, data.get("file").name, result.skipped);
      $("modal").close();
    }
  } catch (error) {
    $("error").hidden = false;
    $("error").textContent = error.message;
  } finally {
    $("submit").textContent = label;
    busy(false);
  }
};
async function refreshBatch(key, restoreSample) {
  busy(true);
  statusMessage("Analyzing " + (restoreSample ? "the sample" : "this batch") + " with " + modelName(key) + "…");
  try {
    const data = new FormData();
    if (restoreSample) {
      const file = await fetch("/static/sample.csv");
      if (!file.ok) throw Error("Could not load the sample file.");
      data.append("file", await file.blob(), "sample.csv");
    } else {
      const lines = batch.map(r => '"' + r.text.replaceAll('"', '""') + '"');
      data.append("file", new Blob(["review\n" + lines.join("\n")]), "batch.csv");
    }
    const result = await analyze(data, key);
    activeModel = key;
    if (restoreSample) {
      setBatch(result.rows, "Sample data · " + result.rows.length + " reviews", 0, true);
    } else {
      batch = result.rows;
      overview();
      filter();
      $("status").hidden = true;
    }
  } catch (error) {
    selector.value = activeModel;
    if (!batch.length) $("source").textContent = "No reviews loaded";
    statusMessage(error.message, true);
  } finally {
    busy(false);
  }
}
selector.onchange = () => refreshBatch(selector.value, !batch.length);
$("reset").onclick = () => refreshBatch(activeModel, true);
refreshBatch(activeModel, true);
