// uygulama.js — Telefon sayfası: paylaşılan yazıyı ve görseldeki yazıyı cihazda İzan arşivinde arar.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let hazir = null;
function arsiv() {
  if (!hazir) { $("durum").textContent = "Arşiv yükleniyor…"; hazir = fetch("arsiv_dizin.json").then((r) => r.json()).then((d) => { IzanEslestir.hazirla(d); $("durum").textContent = ""; }); }
  return hazir;
}
function sesliOku(yazi) {      // uyarıyı Türkçe sesli okur (gözü zayıf kullanıcılar için)
  speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(yazi); u.lang = "tr-TR"; u.rate = 0.9; speechSynthesis.speak(u);
}
function duzeltmeMesaji(s) {   // yanlışı paylaşan yakına kibar, kaynaklı mesaj
  return `Merhaba, paylaştığın “${s.eslesen_iddia}” konusunu doğrulama kuruluşları incelemiş` +
    (s.dolandiricilik ? ", bir dolandırıcılık girişimi olduğu anlaşılmış. Bağlantıya tıklamamak ve bilgi vermemek gerekiyor." : `, ${s.durum === "karisik" ? "doğruyla yanlış karışık çıkmış" : "doğru çıkmamış"}.`) +
    (s.gerekce ? ` Kısaca: “${s.gerekce}”` : "") + (s.adres ? ` Ayrıntısı burada: ${s.adres}` : "") + " Sevgiyle 🙂";
}
let SON = [];                   // düğmelerin kullandığı son sonuçlar
function dugmeler(i, s) {
  return `<p class="dugmeler"><button class="ikinci" data-oku="${i}">🔊 Sesli oku</button>` +
    ((s.durum === "yanlis" || s.durum === "karisik" || s.dolandiricilik) ? ` <a class="dugme" target="_blank" href="https://wa.me/?text=${encodeURIComponent(duzeltmeMesaji(s))}">💬 Paylaşana nazikçe doğrusunu gönder</a>` : "") + `</p>`;
}
function okunacak(s) {
  if (s.durum === "tuzak") return `Dikkat. ${s.tuzak.baslik} ${s.tuzak.yap}`;
  if (s.durum === "dikkat") return "Dikkat. Bu gönderi doğrulanmamış ama yanlış bilgide sık görülen taktikler içeriyor. " + s.taktikler.map((t) => t.ad + ". " + t.ipucu).join(" ");
  return (s.dolandiricilik ? "Dikkat, dolandırıcılık. Bağlantılara tıklamayın, bilgilerinizi paylaşmayın. " : "") +
    `Doğrulayıcıların kararı: ${{ yanlis: "yanlış", dogru: "doğru", karisik: "karışık" }[s.asil || s.durum]}. İddia: ${s.eslesen_iddia}. ` + (s.gerekce ? "Gerekçe: " + s.gerekce : "");
}
function kart(s, kaynak) {
  if (s && s.durum === "tuzak") {
    const i = SON.push(s) - 1, t = s.tuzak;
    return `<div class="kart"><span class="etiket dolandiricilik">${esc(t.etiket)}</span>` + (kaynak ? `<p class="not">${esc(kaynak)}</p>` : "") +
      `<p class="uyari">${esc(t.baslik)}</p><p><b>Ne yapmalı?</b> ${esc(t.yap)}</p><p><b>Neden?</b> ${esc(t.neden)}</p>` + dugmeler(i, s) + `</div>`;
  }
  if (s && s.durum === "dikkat") {
    const i = SON.push(s) - 1;
    return `<div class="kart"><span class="etiket karisik">İzan: DİKKAT</span>` + (kaynak ? `<p class="not">${esc(kaynak)}</p>` : "") +
      `<p class="uyari2">Bu içerik doğrulayıcıların arşivinde yok; İzan doğru ya da yanlış demiyor. Ama yanlış bilgide sık görülen şu taktikleri içeriyor:</p>` +
      s.taktikler.map((t) => `<p><b>${esc(t.ad)}:</b> ${esc(t.ipucu)}</p>`).join("") +
      `<p class="not">Paylaşmadan önce haberi resmî kurumların ya da doğrulama sitelerinin sayfalarında arayın.</p>` + dugmeler(i, s) + `</div>`;
  }
  if (!s || s.durum === "yok") return `<div class="kart"><span class="etiket yok">Eşleşme yok</span><p>${kaynak ? esc(kaynak) + ": " : ""}Bu içerik doğrulanmış bir iddiaya benzemiyor. Bu, içeriğin doğru olduğu anlamına gelmez; paylaşmadan önce resmî kaynaklara bakın.</p></div>`;
  const ad = s.dolandiricilik ? "DOLANDIRICILIK" : { yanlis: "YANLIŞ", dogru: "DOĞRU", karisik: "KARIŞIK", inceleme: "İDDİA İNCELENDİ" }[s.durum];
  return `<div class="kart"><span class="etiket ${s.dolandiricilik ? "dolandiricilik" : s.durum}">İzan: ${ad}</span>` +
    (s.dolandiricilik ? `<p class="uyari">Doğrulayıcılar bunu bir dolandırıcılık girişimi olarak incelemiş. Bağlantılara tıklamayın; kimlik, kart ya da şifre bilgilerinizi paylaşmayın.</p>` : "") +
    (kaynak ? `<p class="not">${esc(kaynak)}</p>` : "") +
    (s.asil ? `<p class="not">Bu yazı yanlış bilgiyi düzeltiyor ya da soru soruyor olabilir. Doğrulayıcıların iddia hakkındaki kararı: <b>${{ yanlis: "yanlış", karisik: "karışık" }[s.asil]}</b>.</p>` : "") +
    `<p><b>Eşleşen doğrulanmış iddia:</b> ${esc(s.eslesen_iddia)}</p>` +
    (s.gerekce ? `<p><b>Gerekçe:</b> “${esc(s.gerekce)}”</p>` : "") +
    `<p><b>Kaynak:</b> ${esc(s.kaynak)}${s.tarih ? ", " + esc(s.tarih) : ""} · ${s.yorumdan ? "doğrulama bağlantısı" : "benzerlik " + s.benzerlik}</p>` +
    (s.adres ? `<p><a href="${esc(s.adres)}" target="_blank" rel="noopener">Doğrulama yazısını aç</a></p>` : "") +
    `<p class="not">Aynı iddia olup olmadığını kaynağa bakarak kontrol edin.</p>` + dugmeler(SON.push(s) - 1, s) + `</div>`;
}
async function gorselYazisi(dosya) {         // görseldeki yazı telefonda okunur (Tesseract.js, Türkçe)
  $("durum").textContent = "Görseldeki yazı okunuyor… (ilk seferde biraz sürer)";
  if (!window.Tesseract) await new Promise((t, h) => { const s = document.createElement("script"); s.src = "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js"; s.onload = t; s.onerror = h; document.head.append(s); });
  const r = await Tesseract.recognize(dosya, "tur");
  return r.data.text.replace(/\s+/g, " ").trim();
}
async function kontrol(metin, dosya) {
  await arsiv(); const kartlar = []; SON = [];
  // Paylaşılan yazıda bir doğrulama yazısının bağlantısı varsa önce o arşivde aranır
  for (const u of (metin || "").match(/https?:\/\/\S+/g) || []) { const b = IzanEslestir.adresle(u); if (b && b.durum !== "bilinmiyor") kartlar.push(kart(b, "Paylaşılan doğrulama bağlantısı")); }
  const ham = metin || "";                       // tuzak denetimi bağlantılarla birlikte yapılır
  metin = ham.replace(/https?:\/\/\S+/g, " ").trim();
  const tuzak = (e, m) => { const t = (e.durum === "yok" || e.durum === "dikkat") && IzanTuzak.bul(m); return t ? { ...e, durum: "tuzak", tuzak: t } : e; };
  if (metin.length >= 20 || IzanTuzak.bul(ham)) { const e = tuzak(metin.length >= 20 ? IzanEslestir.etiketle(metin) : { durum: "yok" }, ham); if (e.durum !== "yok" || !kartlar.length) kartlar.push(kart(e)); }
  if (dosya && dosya.type && dosya.type.startsWith("image/")) {
    try { const y = await gorselYazisi(dosya); kartlar.push(y.length >= 20 ? kart(tuzak(IzanEslestir.etiketle(y), y), "Görselde okunan yazı: “" + y.slice(0, 160) + "”") : kart(null, "Görselde okunabilir bir yazı bulunamadı")); }
    catch (e) { kartlar.push(`<div class="kart">Görsel okunamadı; internet bağlantınızı kontrol edin.</div>`); }
  }
  if (!kartlar.length) kartlar.push(`<div class="kart">Kontrol edilecek bir yazı ya da görsel gelmedi. Video paylaştıysanız videonun açıklamasını da kopyalayıp yapıştırın.</div>`);
  $("durum").textContent = ""; $("sonuc").innerHTML = kartlar.join("");
}
$("sonuc").addEventListener("click", (o) => { const b = o.target.closest("[data-oku]"); if (b) sesliOku(okunacak(SON[+b.dataset.oku])); });
// iOS kestirmesine yapıştırılacak kural
$("kural").onclick = async () => { const k = await (await fetch("ios_kural.txt")).text(); await navigator.clipboard.writeText(k); $("kural").textContent = "✓ Kural kopyalandı"; };
// Kullanılan telefona göre ilgili kurulum bölümü açık gelir
if (/android/i.test(navigator.userAgent)) $("android").open = true; else if (/iphone|ipad/i.test(navigator.userAgent)) $("ios").open = true;
// Hesabı çalınan kişinin yakınlarına göndereceği hazır uyarı
$("haber").onclick = () => { const ad = $("ad").value.trim();
  $("haber").href = "https://wa.me/?text=" + encodeURIComponent(`Merhaba, ben ${ad || "(adım)"}. Hesabım çalındı. Hesabımdan gelen mesajlara inanmayın, para ve kod göndermeyin, bağlantılara tıklamayın. Para gönderdiyseniz hemen bankanızı arayın. Beni telefonla arayıp sesimi duymadan işlem yapmayın.`); };
$("kontrol").onclick = () => kontrol($("metin").value, $("dosya").files[0]);
// Paylaş menüsünden gelenler servis işçisinde saklanır; sayfa açılınca okunur
(async () => {
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js");
  if (!new URLSearchParams(location.search).has("paylasim")) { arsiv(); return; }
  const c = await caches.open("izan-paylasim");
  const v = await c.match("veri"); const d = await c.match("dosya");
  const veri = v ? await v.json() : {}; const dosya = d ? await d.blob() : null;
  const metin = [veri.baslik, veri.metin].filter(Boolean).join(" ");
  $("metin").value = [metin, veri.adres].filter(Boolean).join(" ");
  await kontrol(metin, dosya);
  await c.delete("veri"); await c.delete("dosya"); history.replaceState(null, "", "./");
})();
