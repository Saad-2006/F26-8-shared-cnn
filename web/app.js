// F26-8 sketchbook: the report as a flip book, and the model lab that calls /api/predict.

const NAMES = {
  akiec: "Actinic keratosis", bcc: "Basal cell carcinoma", bkl: "Benign keratosis", df: "Dermatofibroma",
  mel: "Melanoma", nv: "Mole (melanocytic nevus)", vasc: "Vascular lesion",
  Bus: "Bus", Car: "Car", Motorcycle: "Motorcycle", Truck: "Truck",
};
const $ = (id) => document.getElementById(id);

// ---------- 1. cover: headline numbers come from the stored results via the server ----------
async function loadSummary() {
  const { numbers: n, samples } = await (await fetch("/api/summary")).json();
  const facts = [
    [`${n.tstDSkinMacroF}`, `skin macro-F1 points when sharing (95% interval ${n.bootSkinMacroFLo} to ${n.bootSkinMacroFHi})`],
    [`${n.tstDVehMacroF}`, `vehicle macro-F1 points (95% interval ${n.bootVehMacroFLo} to ${n.bootVehMacroFHi})`],
    [`${n.weightsMbB} MB`, `of weights instead of ${n.weightsMbA} MB: sharing's one real saving`],
  ];
  $("facts").innerHTML = facts.map(([v, t]) => `<div><dt>${v}</dt><dd>${t}</dd></div>`).join("");
  buildPinned(samples);
}

// ---------- 2. the report as a sketchbook ----------
let book;

async function buildBook() {
  const index = await (await fetch("report/index.json")).json();
  const back = document.querySelector(".page.back");
  for (let i = 1; i <= index.pages; i++) {
    const page = document.createElement("div");
    page.className = "page";
    page.innerHTML = `<img src="report/page-${String(i).padStart(2, "0")}.png" alt="Report page ${i}" draggable="false">`;
    back.before(page);
  }
  book = new St.PageFlip($("book"), {
    width: 500, height: 707, size: "stretch",          // A4 proportions
    minWidth: 260, maxWidth: 540, minHeight: 368, maxHeight: 764,
    showCover: true, usePortrait: true, maxShadowOpacity: 0.45, flippingTime: 800, mobileScrollSupport: false,
  });
  book.loadFromHTML(document.querySelectorAll("#book .page"));
  book.on("flip", () => updateCounter(index.pages));
  book.on("changeOrientation", () => updateCounter(index.pages));
  updateCounter(index.pages);

  // Table of contents: page numbers come from the PDF's own bookmarks
  $("toc").innerHTML = index.sections
    .map((s) => `<li><button class="chip" data-page="${s.page}">${s.title}</button></li>`).join("");
  $("toc").addEventListener("click", (e) => {
    const page = e.target.closest("button")?.dataset.page;
    if (page) book.flip(Number(page));
  });
}

function updateCounter(total) {
  const i = book.getCurrentPageIndex();
  const spread = book.getOrientation() === "landscape" && i > 0 && i < total;
  let text = `Page ${i} of ${total}`;
  if (i === 0) text = "Cover";
  else if (i > total) text = "Back cover";
  else if (spread && i + 1 <= total) text = `Pages ${i}–${i + 1} of ${total}`;
  $("counter").textContent = text;
}

$("prev").addEventListener("click", () => book.flipPrev());
$("next").addEventListener("click", () => book.flipNext());

// Arrow keys turn pages while the report is on screen
let reportVisible = false;
new IntersectionObserver(([entry]) => { reportVisible = entry.isIntersecting; }, { threshold: 0.4 }).observe($("report"));
document.addEventListener("keydown", (e) => {
  if (!reportVisible || !book) return;
  if (e.key === "ArrowRight") book.flipNext();
  if (e.key === "ArrowLeft") book.flipPrev();
});

// Loupe: a magnifying lens over the page under the pointer (page turns are paused while it is on)
const ZOOM = 2.6;
const wrap = document.querySelector(".book-wrap");
$("loupe").addEventListener("click", (e) => {
  const on = wrap.classList.toggle("loupe-on");
  e.target.setAttribute("aria-pressed", on);
  e.target.textContent = on ? "Loupe on" : "Loupe off";
  if (!on) $("lens").style.display = "none";
});
$("shield").addEventListener("pointermove", (e) => {
  const img = document.elementsFromPoint(e.clientX, e.clientY).find((el) => el.matches(".page img"));
  const lens = $("lens");
  if (!img) { lens.style.display = "none"; return; }
  const r = img.getBoundingClientRect();
  const w = wrap.getBoundingClientRect();
  const half = lens.offsetWidth / 2 || 95;
  lens.style.display = "block";
  lens.style.left = `${e.clientX - w.left - half}px`;
  lens.style.top = `${e.clientY - w.top - half}px`;
  lens.style.backgroundImage = `url("${img.src}")`;
  lens.style.backgroundSize = `${r.width * ZOOM}px ${r.height * ZOOM}px`;
  lens.style.backgroundPosition = `${-((e.clientX - r.left) * ZOOM - half)}px ${-((e.clientY - r.top) * ZOOM - half)}px`;
});
$("shield").addEventListener("pointerleave", () => { $("lens").style.display = "none"; });

// ---------- 3. model lab ----------
const state = { domain: "skin", file: null, truth: null };

function setDomain(domain) {
  state.domain = domain;
  document.querySelectorAll(".segmented button").forEach((b) => b.setAttribute("aria-checked", b.dataset.domain === domain));
}
document.querySelector(".segmented").addEventListener("click", (e) => {
  const domain = e.target.closest("button")?.dataset.domain;
  if (!domain || domain === state.domain) return;
  setDomain(domain);
  classify();
});

function showImage(file, truth) {
  state.file = file;
  state.truth = truth;
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("drop-hint").hidden = true;
  document.querySelectorAll(".polaroid").forEach((p) => p.classList.toggle("active", p.dataset.name === truth?.file));
  classify();
}

// Pinned samples are named <domain>_<true label>_<id>.jpg
function buildPinned(samples) {
  $("pinned").innerHTML = samples.map((name) => {
    const [domain, label] = name.split("_");
    return `<button class="polaroid" data-name="${name}" title="${NAMES[label]} (${domain})">
      <img src="/samples/${name}" alt="${domain} sample: ${NAMES[label]}"><span>${domain} · ${label}</span></button>`;
  }).join("");
  $("pinned").addEventListener("click", async (e) => {
    const name = e.target.closest(".polaroid")?.dataset.name;
    if (!name) return;
    const [domain, label] = name.split("_");
    setDomain(domain);
    showImage(await (await fetch(`/samples/${name}`)).blob(), { file: name, label });
  });
}

// Own images: click to choose, or drag and drop
$("file").addEventListener("change", (e) => e.target.files[0] && showImage(e.target.files[0], null));
const zone = $("dropzone");
zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
zone.addEventListener("dragleave", () => zone.classList.remove("over"));
zone.addEventListener("drop", (e) => {
  e.preventDefault();
  zone.classList.remove("over");
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) showImage(file, null);
});

async function classify() {
  if (!state.file) return;
  $("truth").innerHTML = state.truth
    ? `True label (validation set): <strong>${NAMES[state.truth.label]}</strong>`
    : `Your image, read as a <strong>${state.domain === "skin" ? "skin lesion" : "vehicle"}</strong>.`;
  document.querySelector(".sheets").classList.add("loading");
  const form = new FormData();
  form.append("image", state.file, "image.jpg");
  form.append("domain", state.domain);
  const response = await fetch("/api/predict", { method: "POST", body: form });
  document.querySelector(".sheets").classList.remove("loading");
  if (!response.ok) {
    $("top-A").textContent = $("top-B").textContent = "Could not read this image";
    return;
  }
  const result = await response.json();
  const topA = drawSheet("A", result.classes, result.A);
  const topB = drawSheet("B", result.classes, result.B);
  const stamp = $("stamp");
  stamp.hidden = false;
  stamp.className = "";
  void stamp.offsetWidth;  // reflow, so the stamp animation plays again
  stamp.className = `stamp ${topA === topB ? "agree" : "disagree"}`;
  stamp.textContent = topA === topB ? "Agree" : "Disagree";
}

function drawSheet(model, classes, probs) {
  const top = probs.indexOf(Math.max(...probs));
  $(`top-${model}`).innerHTML = `${NAMES[classes[top]]}<small>${(probs[top] * 100).toFixed(1)}% confident</small>`;
  $(`bars-${model}`).innerHTML = classes.map((c, i) => `
    <li class="${i === top ? "top" : ""}">
      <div class="row"><span>${NAMES[c]}</span><span>${(probs[i] * 100).toFixed(1)}%</span></div>
      <div class="track"><div class="fill" data-width="${probs[i] * 100}"></div></div>
    </li>`).join("");
  requestAnimationFrame(() => document.querySelectorAll(`#bars-${model} .fill`)
    .forEach((f) => { f.style.width = `${f.dataset.width}%`; }));
  return classes[top];
}

loadSummary();
buildBook();
