// Service worker wAI — hemat kuota.
// Halaman utama: jaringan dulu (selalu versi terbaru), cache hanya cadangan offline.
// Ikon/manifest/QRIS: cache dulu (jarang berubah, hemat kuota).
// API Supabase & APK: tidak pernah di-cache.
const CACHE = "wai-v10";
const INTI = ["./", "./manifest.webmanifest", "./ikon-wai-192.png", "./ikon-wai-512.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(INTI)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((kunci) => Promise.all(kunci.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET") return;
  if (url.origin !== self.location.origin) return; // Supabase/API: langsung jaringan
  if (url.pathname.endsWith(".apk")) return; // APK besar: jangan di-cache

  if (e.request.mode === "navigate") {
    e.respondWith(
      fetch(e.request)
        .then((res) => {
          const salin = res.clone();
          caches.open(CACHE).then((c) => c.put("./", salin));
          return res;
        })
        .catch(() => caches.match("./"))
    );
    return;
  }

  e.respondWith(
    caches.match(e.request).then((cocok) =>
      cocok ||
      fetch(e.request).then((res) => {
        if (res.ok) {
          const salin = res.clone();
          caches.open(CACHE).then((c) => c.put(e.request, salin));
        }
        return res;
      })
    )
  );
});
