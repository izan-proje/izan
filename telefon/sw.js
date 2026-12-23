// sw.js — Paylaş menüsünden gelen yazı, bağlantı ve görseli alır; arşivi çevrim dışı kullanım için saklar.
const SAKLA = "izan-v6";
self.addEventListener("install", (e) => e.waitUntil(caches.open(SAKLA).then((c) => c.addAll(["./", "index.html", "uygulama.js", "eslestir.js", "tuzak.js", "arsiv_dizin.json", "manifest.webmanifest", "ios_kural.txt", "simge192.png"])).then(() => self.skipWaiting())));
self.addEventListener("activate", (e) => e.waitUntil(caches.keys().then((k) => Promise.all(k.filter((x) => x.startsWith("izan-v") && x !== SAKLA).map((x) => caches.delete(x)))).then(() => self.clients.claim())));
self.addEventListener("fetch", (e) => {
  const u = new URL(e.request.url);
  if (e.request.method === "POST" && u.pathname.endsWith("/paylas")) {
    e.respondWith((async () => {
      const f = await e.request.formData(); const c = await caches.open("izan-paylasim");
      await c.put("veri", new Response(JSON.stringify({ baslik: f.get("baslik") || "", metin: f.get("metin") || "", adres: f.get("adres") || "" })));
      const dosya = f.get("dosya");
      if (dosya && dosya.size) await c.put("dosya", new Response(dosya, { headers: { "Content-Type": dosya.type } })); else await c.delete("dosya");
      return Response.redirect("./?paylasim=1", 303);
    })());
    return;
  }
  if (e.request.method === "GET" && u.origin === location.origin)
    e.respondWith(caches.match(e.request, { ignoreSearch: true }).then((r) => r || fetch(e.request)));
});
