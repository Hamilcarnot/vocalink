// ================================================================
// VOCALINK — sw.js
// Minimal service worker: caches the app shell on first install,
// serves from cache on subsequent loads (offline support).
// ================================================================

const CACHE = "vocalink-v3";
const SHELL = ["./", "./index.html", "./app.js", "./style.css"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

// Network-first: always try to fetch the latest version from the
// server, keeping the cache updated as we go; fall back to the
// cached copy only when offline. This means every visit with an
// internet connection automatically runs (and re-caches) the
// newest deployed version — no manual clearing of old files.
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  e.respondWith(
    fetch(e.request)
      .then(res => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(CACHE).then(c => c.put(e.request, copy));
        }
        return res;
      })
      .catch(() => caches.match(e.request))
  );
});
