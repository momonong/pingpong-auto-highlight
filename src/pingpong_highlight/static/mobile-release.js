"use strict";

function mobileApkUrl(release, feed) {
  if (!release || typeof release.versionName !== "string" || !release.versionName.trim()) return null;
  let advertised = release.apkUrl;
  if (advertised === undefined && Number.isSafeInteger(release.versionCode) &&
      release.versionCode > 0 && release.versionCode <= 2147483647) {
    advertised = `highlightcraft-${release.versionCode}.apk`;
  }
  if (typeof advertised !== "string" || !advertised) return null;
  const apk = new URL(advertised, feed);
  const directory = new URL(".", feed).pathname;
  const name = apk.pathname.slice(directory.length);
  if (apk.origin !== feed.origin || apk.username || apk.password || apk.search || apk.hash ||
      !apk.pathname.startsWith(directory) || !/^[A-Za-z0-9][A-Za-z0-9_.-]*\.apk$/.test(name)) return null;
  return apk.pathname;
}

async function showMobileRelease() {
  const nodes = document.querySelectorAll("[data-mobile-release]");
  const feed = new URL(HC.url("/static/mobile/latest.json"), window.location.origin);
  try {
    const response = await fetch(feed, { cache: "no-cache", credentials: "omit", redirect: "error" });
    if (!response.ok) throw new Error("Release unavailable");
    const release = await response.json();
    const apk = mobileApkUrl(release, feed);
    if (!apk) throw new Error("Invalid APK location");
    for (const node of nodes) {
      const link = node.querySelector("[data-mobile-download]");
      if (link) {
        link.href = apk;
        link.hidden = false;
      }
      setText(node.querySelector("[data-mobile-version]"), "desktop.mobileVersion", {
        version: release.versionName.trim(),
      });
    }
  } catch (_) {
    for (const node of nodes) {
      setText(node.querySelector("[data-mobile-version]"), "desktop.mobileUnavailable");
    }
  }
}

showMobileRelease();
