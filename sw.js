// ================================================================
// VOCALINK — sw.js
// Minimal service worker: caches the app shell on first install,
// serves from cache on subsequent loads (offline support).
// ================================================================

const CACHE = "vocalink-v2";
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

self.addEventListener("fetch", (e) => {
  e.respondWith(
    caches.match(e.request).then(cached => cached || fetch(e.request))
  );
});
