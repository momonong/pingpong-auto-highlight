"use strict";

const i18n = window.HighlightCraftI18n;
const byId = (id) => document.getElementById(id);
const state = byId("recutState");
const content = byId("recutContent");
const picker = byId("recutSamples");
const original = byId("originalVideo");
const recut = byId("recutVideo");
const reel = byId("recutReel");
const videos = [original, recut, reel];
let selected;
let pendingReelSeek = null;

function sourceTime(seconds) {
  const milliseconds = Math.round(seconds * 1000);
  const minutes = Math.floor(milliseconds / 60000);
  const remainder = (milliseconds % 60000 / 1000).toFixed(3).padStart(6, "0");
  return `${minutes}:${remainder}`;
}

function formatSeconds(seconds) {
  return seconds.toLocaleString(i18n.locale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function updateComparison() {
  const { id, original: before, recut: after } = selected;
  for (const [key, asset] of [["originalTime", before], ["recutTime", after]]) {
    i18n.setText(byId(key), "recut.sourceRange", { start: sourceTime(asset.start), end: sourceTime(asset.end) });
  }
  i18n.setText(byId("recutDifference"), "recut.difference", {
    before: formatSeconds(before.start - after.start),
    after: formatSeconds(after.end - before.end),
  });
  i18n.setText(byId("jumpToRecut"), "recut.jump", { id });
}

function setMedia(video, url) {
  video.pause();
  byId(video.id + "Retry").hidden = true;
  video.src = HC.url(url);
  video.load();
}

function selectSample(sample) {
  selected = sample;
  for (const button of picker.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.textContent === sample.id));
  }
  setMedia(original, sample.original.media_url);
  setMedia(recut, sample.recut.media_url);
  updateComparison();
}

function showState(key, { signIn = false, retry = false } = {}) {
  state.hidden = false;
  content.hidden = true;
  i18n.setText(byId("recutStateTitle"), key);
  byId("recutSignIn").hidden = !signIn;
  byId("recutRetry").hidden = !retry;
}

async function load() {
  showState("experiment.loading");
  try {
    const response = await fetch(HC.url("/api/experiment-review/recut"), { cache: "no-store" });
    if (response.status === 401) return showState("experiment.signInRequired", { signIn: true });
    if (response.status === 403) return showState("experiment.private");
    if (response.status === 404) return showState("experiment.unpublished");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const { reel: full, samples } = await response.json();
    if (!samples?.length || !full?.media_url) throw new Error("Missing review media");
    picker.replaceChildren(...samples.map((sample) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = sample.id;
      button.addEventListener("click", () => selectSample(sample));
      return button;
    }));
    setMedia(reel, full.media_url);
    i18n.setText(byId("recutDuration"), "recut.seconds", { value: formatSeconds(full.duration_sec) });
    selectSample(samples[0]);
    content.hidden = false;
    state.hidden = true;
  } catch (_) {
    showState("experiment.loadFailed", { retry: true });
  }
}

for (const video of videos) {
  video.addEventListener("play", () => {
    for (const other of videos) if (video !== other) other.pause();
  });
  video.addEventListener("ratechange", () => {
    if (video.playbackRate !== 1) video.playbackRate = 1;
  });
  const retry = byId(video.id + "Retry");
  video.addEventListener("error", () => { retry.hidden = false; });
  video.addEventListener("playing", () => { retry.hidden = true; });
  retry.addEventListener("click", () => setMedia(video, video.src));
}

byId("jumpToRecut").addEventListener("click", () => {
  if (reel.readyState >= 1) reel.currentTime = selected.reel_start_sec;
  else pendingReelSeek = selected.reel_start_sec;
  reel.play().catch((error) => {
    if (error.name !== "AbortError") byId("recutReelRetry").hidden = false;
  });
});
reel.addEventListener("loadedmetadata", () => {
  if (pendingReelSeek !== null) {
    reel.currentTime = pendingReelSeek;
    pendingReelSeek = null;
  }
});
byId("recutRetry").addEventListener("click", load);
byId("languageToggle").addEventListener("click", () => {
  i18n.toggle();
  if (selected) updateComparison();
});
load();
