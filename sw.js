// Service Worker — caches all app files for offline use.
// When the client adds the app to their home screen and loses
// internet, everything still works.

const CACHE = "vocalink-v1";
const FILES = ["/", "/index.html", "/app.js", "/style.css"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)));
});

self.addEventListener("fetch", (e) => {
  e.respondWith(
    caches.match(e.request).then((cached) => cached || fetch(e.request))
  );
});
