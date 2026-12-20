/* Vella offline di browser: halaman segar dari jaringan bila bisa,
   salinan terakhir bila tidak. Otak .bin tidak di sini (IndexedDB). */
var CACHE = "vella-halaman-v1";
self.addEventListener("install", function (e) { self.skipWaiting(); });
self.addEventListener("activate", function (e) {
  e.waitUntil(caches.keys().then(function (ks) {
    return Promise.all(ks.filter(function (k) { return k !== CACHE; })
                         .map(function (k) { return caches.delete(k); }));
  }).then(function () { return self.clients.claim(); }));
});
self.addEventListener("fetch", function (e) {
  var u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin ||
      u.pathname.endsWith(".bin")) return;
  e.respondWith(fetch(e.request).then(function (r) {
    if (r.ok) { var s = r.clone();
      caches.open(CACHE).then(function (c) { c.put(e.request, s); }); }
    return r;
  }).catch(function () {
    return caches.match(e.request).then(function (r) {
      return r || (e.request.mode === "navigate"
        ? caches.match("index.html") : Response.error());
    });
  }));
});
