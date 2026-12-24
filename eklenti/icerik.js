// icerik.js — Açık sayfadaki başlıkları, sosyal medya gönderilerini ve görsellerdeki yazıları bulur,
// İzan'a sorar, doğrulanmış bir iddiayla eşleşenlerin yanına etiket koyar.
// Kullanıcının eklentiyi açmasına gerek yoktur: etiketler sayfanın içinde görünür.
//
// Neler taranır?
//   Yazı   : haber başlıkları ve Facebook, Instagram, X, YouTube, TikTok, LinkedIn, Reddit, Threads
//            gönderileri; WhatsApp Web, Telegram Web, Instagram, Messenger ve TikTok mesajları
//   Görsel : gönderilerdeki fotoğraflar ve video kapakları; içindeki yazı İzan sunucusunda okunur (OCR)
//   Video  : videonun üzerinde sağ tık > "İzan ile bu videoyu kontrol et" (konuşma yazıya çevrilir)
//
// Ek olarak
//   Taktik uyarısı   : arşivde olmayan yeni gönderide yanlış bilginin ikna taktikleri varsa "İzan: DİKKAT"
//   Paylaşmadan dur  : yanlış/dolandırıcılık/dikkat etiketli gönderide "Paylaş" düğmesine basılınca önce sorar
//   Nazikçe düzelt   : yanlışı paylaşan yakınına gönderilecek kibar bir mesaj ve doğrulama bağlantısı hazırlar
//   Sesli oku        : uyarıyı Türkçe sesli okur (gözü zayıf yaşlı kullanıcılar için)
//   Hesap tuzağı     : para, kod, uzaktan erişim isteyen mesajları ve sahte giriş sayfalarını tanır (tuzak.js);
//                      IBAN kopyalanırken, şüpheli bağlantıya ya da sahte sayfada şifre kutusuna basılırken durdurur
//   Yorumlar         : yorumda bir doğrulama yazısının bağlantısı varsa onu arşivde arar; yorumlarda itiraz
//                      varsa bunu karar olarak değil, yalnızca işaret olarak gösterir (yorumlar da yanılabilir)

// Sosyal medya gönderilerinin metnini taşıyan öğeler (siteler değiştikçe buraya eklenir)
const GONDERI = [
  '[data-ad-preview="message"]', '[data-ad-comet-preview="message"]', '[data-ad-rendering-role="story_message"]', // Facebook
  '[role="article"] [dir="auto"]',                     // Facebook, Threads, X (genel gönderi kutusu)
  '[data-testid="tweetText"]',                         // X
  'article h1', 'article span[dir="auto"]',            // Instagram açıklaması
  '#video-title', 'h1.ytd-watch-metadata', '#content-text', // YouTube başlık ve yorumlar
  '[data-e2e="video-desc"]', '[data-e2e="browse-video-desc"]', // TikTok
  '.update-components-text', '.feed-shared-update-v2__description', // LinkedIn
  'shreddit-post [slot="title"]', 'a[slot="title"]',   // Reddit
  '[data-e2e="comment-level-1"]', '[data-e2e="chat-item"] p', // TikTok yorumları ve mesajları
  'span.selectable-text.copyable-text',                // WhatsApp Web
  '.bubble .translatable-message', '.bubble .message', '.Message .text-content', // Telegram Web (iki sürümü)
  '[role="row"] [dir="auto"]'                          // Instagram ve Messenger mesajları
].join(", ");
// Kullanıcının kendi yazdığı mesajlar (WhatsApp Web, Telegram Web)
const KENDI = ".message-out, .bubble.is-out, .Message.own";
const BASLIK = 'h1, h2, h3, h4, [role="heading"], article a, a[href]';
const ETIKET_YAZI = { yanlis: "İzan: YANLIŞ", dogru: "İzan: DOĞRU", karisik: "İzan: KARIŞIK", dikkat: "İzan: DİKKAT", inceleme: "İzan: İDDİA İNCELENDİ", yok: "İzan: doğrulanmamış" };
const KARAR_YAZI = { yanlis: "yanlış", dogru: "doğru", karisik: "karışık / belirsiz" };
let ayar = { acik: true, hepsini_goster: false, gorseller: true, sunucu: "" };
let uyari = 0;

function gorunur(el) { const k = el.getBoundingClientRect(); return k.width > 0 && k.height > 0; }

// Sayfada okunabilir ve daha önce sorulmamış metinleri toplar (önce gönderiler, sonra başlıklar).
function adaylariTopla() {
  const gorulen = new Set(), liste = [];
  for (const [secici, enUzun] of [[GONDERI, 1000], [BASLIK, 280]]) {
    for (const el of document.querySelectorAll(secici)) {
      if (el.closest("[data-izan], .izan-etiket, .izan-kutu, .izan-panel")) continue;  // kendisi ya da kapsayıcısı sorulmuş
      if (el.querySelector("[data-izan]")) continue;                                   // içindeki metin sorulmuş
      const metin = (el.innerText || "").replace(/\s+/g, " ").trim();
      if (metin.length < 25 || metin.length > enUzun || gorulen.has(metin) || !gorunur(el)) continue;
      gorulen.add(metin); el.dataset.izan = "soruldu";
      liste.push({ el, metin: metin.slice(0, 600) });
      if (liste.length >= 150) return liste;
    }
  }
  return liste;
}

// Gönderilerdeki fotoğraflar ve video kapakları (küçük simgeler ve profil resimleri hariç)
function gorselleriTopla() {
  const liste = [];
  for (const el of document.querySelectorAll("img, video[poster]")) {
    if (el.dataset.izan || el.closest(".izan-kutu, .izan-panel")) continue;
    const adres = el.tagName === "VIDEO" ? el.poster : (el.currentSrc || el.src);
    const k = el.getBoundingClientRect();
    if (!adres || adres.startsWith("data:") || k.width < 180 || k.height < 120) continue;
    el.dataset.izan = "soruldu";
    liste.push({ el, adres });
    if (liste.length >= 8) break;          // görsel okumak yavaş: her taramada en çok 8
  }
  return liste;
}

// Etiketin üzerine gelince açılan açıklama kutusu.
// Uyarıyı Türkçe sesli okur (tarayıcının kendi konuşma özelliği; internet gerekmez).
function sesliOku(yazi) {
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(yazi); u.lang = "tr-TR"; u.rate = 0.9;
  speechSynthesis.speak(u);
}
// Yanlışı paylaşan yakına gönderilecek kibar mesaj: suçlamadan, kaynakla.
function duzeltmeMesaji(s) {
  return `Merhaba, paylaştığın “${s.eslesen_iddia}” konusunu doğrulama kuruluşları incelemiş` +
    (s.dolandiricilik ? ", bir dolandırıcılık girişimi olduğu anlaşılmış. Bağlantıya tıklamamak ve bilgi vermemek gerekiyor." : `, ${s.durum === "karisik" ? "doğruyla yanlış karışık çıkmış" : "doğru çıkmamış"}.`) +
    (s.gerekce ? ` Kısaca: “${s.gerekce}”` : "") + (s.adres ? ` Ayrıntısı burada: ${s.adres}` : "") + " Sevgiyle 🙂";
}
function dugme(yazi, is) {
  const b = document.createElement("button"); b.className = "izan-dugme"; b.textContent = yazi;
  b.addEventListener("click", (o) => { o.preventDefault(); o.stopPropagation(); is(b); }); return b;
}
function dugmeler(s, okunacak) {
  const d = document.createElement("div"); d.className = "izan-dugmeler";
  d.append(dugme("🔊 Sesli oku", () => sesliOku(okunacak)));
  if (s.durum === "yanlis" || s.durum === "karisik" || s.dolandiricilik)
    d.append(dugme("💬 Paylaşana nazikçe doğrusunu gönder", (b) => {
      const m = duzeltmeMesaji(s);
      navigator.clipboard?.writeText(m).catch(() => {});
      window.open("https://wa.me/?text=" + encodeURIComponent(m), "_blank");
      b.textContent = "✓ Mesaj hazırlandı (kopyalandı)";
    }));
  return d;
}

function kutuYap(s) {
  const k = document.createElement("div");
  k.className = "izan-kutu";
  const satir = (b, m) => { const p = document.createElement("p"); const g = document.createElement("b"); g.textContent = b; p.append(g, " " + m); return p; };
  if (s.durum === "tuzak") {
    const u = document.createElement("p"); u.className = "izan-tuzak-uyari"; u.textContent = s.tuzak.baslik;
    k.append(u, satir("Ne yapmalı?", s.tuzak.yap), satir("Neden?", s.tuzak.neden), dugmeler(s, `Dikkat. ${s.tuzak.baslik} ${s.tuzak.yap}`));
    return k;
  }
  if (s.durum === "dikkat") {
    const u = document.createElement("p"); u.className = "izan-dikkat-uyari";
    u.textContent = "Bu gönderi doğrulayıcıların arşivinde yok; İzan doğru ya da yanlış demiyor. " +
      (s.taktikler.some((t) => !t.yorum) ? "Ama yanlış bilgide sık görülen şu taktikleri içeriyor:" : "Ama şu uyarı işaretleri var:");
    k.append(u);
    for (const t of s.taktikler) k.append(satir(t.ad + ":", t.ipucu));
    const not = document.createElement("p"); not.className = "izan-not";
    not.textContent = "Paylaşmadan önce haberi resmî kurumların ya da doğrulama sitelerinin sayfalarında arayın.";
    k.append(not, dugmeler(s, "Dikkat. " + u.textContent + " " + s.taktikler.map((t) => t.ad + ". " + t.ipucu).join(" ")));
    return k;
  }
  if (s.dolandiricilik) {
    const u = document.createElement("p"); u.className = "izan-dolandiricilik-uyari";
    u.textContent = "Doğrulayıcılar bu iddiayı bir dolandırıcılık girişimi olarak incelemiş. Bağlantılara tıklamayın; kimlik, kart ya da şifre bilgilerinizi paylaşmayın.";
    k.append(u);
  }
  if (s.durum === "inceleme") {
    const u = document.createElement("p"); u.className = "izan-not";
    u.textContent = "Bu gönderi yanlış bilgiyi düzeltiyor ya da soru soruyor olabilir. Aşağıdaki karar gönderi için değil, iddia içindir."; k.append(u);
  }
  if (s.okunan_yazi && (s.kaynak_tur === "gorsel" || s.kaynak_tur === "video")) k.append(satir(s.kaynak_tur === "video" ? "Videoda duyulan:" : "Görselde okunan yazı:", "“" + s.okunan_yazi.slice(0, 160) + (s.okunan_yazi.length > 160 ? "…" : "") + "”"));
  k.append(satir(s.asil ? "Doğrulayıcıların iddia hakkındaki kararı:" : "Doğrulayıcıların kararı:", KARAR_YAZI[s.asil || s.durum]));
  k.append(satir("Eşleşen doğrulanmış iddia:", s.eslesen_iddia));
  if (s.gerekce) k.append(satir("Gerekçe:", "“" + s.gerekce + "”"));
  k.append(satir("Kaynak:", `${s.kaynak}${s.tarih && s.tarih !== "nan" ? ", " + s.tarih : ""}` + (s.yorumdan ? " · yorumdaki bağlantı" : ` · benzerlik ${s.benzerlik}`)));
  if (s.adres) { const a = document.createElement("a"); a.href = s.adres; a.target = "_blank"; a.textContent = "Doğrulama yazısını aç"; k.append(a); }
  const not = document.createElement("p"); not.className = "izan-not";
  not.textContent = s.yorumdan ? "Bu doğrulama, gönderinin altındaki bir yorumda paylaşılan bağlantıdan bulundu. Aynı konu olup olmadığını kaynağa bakarak kontrol edin."
    : "İzan bu içeriği daha önce doğrulanmış bir iddiaya benzetti. Aynı iddia olup olmadığını kaynağa bakarak kontrol edin.";
  const okunacak = (s.dolandiricilik ? "Dikkat, dolandırıcılık. Bağlantılara tıklamayın, bilgilerinizi paylaşmayın. " : "") +
    `Doğrulayıcıların iddia hakkındaki kararı: ${KARAR_YAZI[s.asil || s.durum]}. İddia: ${s.eslesen_iddia}. ` + (s.gerekce ? `Gerekçe: ${s.gerekce}` : "");
  k.append(not, dugmeler(s, okunacak));
  return k;
}

function etiketYap(s) {
  const e = document.createElement("span");
  e.className = "izan-etiket izan-" + (s.dolandiricilik ? "dolandiricilik" : s.durum);
  e.textContent = s.dolandiricilik ? "İzan: DOLANDIRICILIK" : s.durum === "tuzak" ? s.tuzak.etiket : ETIKET_YAZI[s.durum];
  if (s.durum !== "yok") {
    e.append(kutuYap(s));
    e.addEventListener("click", (olay) => { olay.preventDefault(); olay.stopPropagation(); e.classList.toggle("izan-acik"); });
  }
  if (s.durum === "yanlis" || s.durum === "karisik" || s.durum === "dikkat" || s.durum === "tuzak") uyari++;
  return e;
}

// Gönderinin tamamını kapsayan kutu (Paylaş düğmesi bunun içindedir)
const KAPSAYICI = '[role="article"], article, [data-testid="tweet"], [data-pagelet^="FeedUnit"], shreddit-post, .feed-shared-update-v2, ytd-watch-metadata, [data-e2e="recommend-list-item-container"]';
const RISKLI = new Set(["yanlis", "dolandiricilik", "dikkat", "tuzak"]);

function etiketKoy(el, s) {
  s = IzanEslestir.duzeltmeyseDegistir({ ...s, metin: s.metin || el.innerText || "" });      // sunucudan gelen sonuç için de geçerli
  const kap0 = el.closest(KAPSAYICI); if (kap0 && !kap0.izanMesaj) { kap0.izanMesaj = el; kap0.izanIlk = s; }
  if ((s.durum === "yok" || s.durum === "dikkat") && !el.closest(KENDI)) {      // kullanıcının kendi yazdığı mesaj hariç
    const t = IzanTuzak.bul([s.metin || el.innerText || "", ...[...el.querySelectorAll("a[href]")].map((a) => a.href)].join(" "));
    if (t) s = { ...s, durum: "tuzak", tuzak: t };
  }
  if (s.durum === "yok" && IzanEslestir.taktikler) {          // sunucudan gelen sonuçlarda da taktiklere bakılır
    const t = IzanEslestir.taktikler(s.metin || el.innerText || ""); if (t.length) s = { ...s, durum: "dikkat", taktikler: t };
  }
  if (s.durum === "yok" && !ayar.hepsini_goster) return;
  const e = etiketYap(s); el.insertAdjacentElement("beforeend", e);
  if (kap0 && kap0.izanMesaj === el) kap0.izanEtiket = e;
  const tur = s.dolandiricilik ? "dolandiricilik" : s.durum;
  if (RISKLI.has(tur)) { const kap = el.closest(KAPSAYICI) || el.parentElement || el; kap.dataset.izanRisk = tur; kap.izanSonuc = s; }
}

// ---- Gönderinin altındaki yorumlar ----
// Etiketsiz ya da "dikkat" etiketli gönderilerde yorumlara bakılır:
//  (1) yorumda doğrulama kuruluşunun bağlantısı varsa ve arşivdeyse doğrulayıcının kararı gösterilir;
//  (2) arşivde olmayan bir doğrulama bağlantısı ya da en az iki itiraz yorumu varsa bu bir işaret olarak eklenir.
function yorumlariIncele() {
  for (const kap of document.querySelectorAll(KAPSAYICI)) {
    const mesaj = kap.izanMesaj; if (!mesaj || !mesaj.isConnected) continue;
    if (["yanlis", "dogru", "karisik", "dolandiricilik", "tuzak"].includes(kap.dataset.izanRisk || (kap.izanIlk && kap.izanIlk.durum))) continue;
    const yorumlar = [...kap.querySelectorAll('[role="article"] [dir="auto"], [role="article"] span[dir="auto"]')]
      .filter((y) => !y.closest(".izan-etiket") && !mesaj.contains(y) && !y.contains(mesaj));
    const metinler = [...new Set(yorumlar.map((y) => (y.innerText || "").trim()).filter((m) => m.length > 2 && m.length < 600))];
    const adresler = [...new Set([...kap.querySelectorAll("a[href]")].filter((a) => !mesaj.contains(a) && !a.closest(".izan-etiket"))
      .map((a) => a.href).filter((h) => IzanEslestir.DOGRULAYICI.test(h) || /l\.php\?u=/.test(h)))];
    const itirazN = metinler.filter((m) => IzanEslestir.itiraz(m)).length;
    const imza = itirazN + "|" + adresler.join(",");
    if (imza === kap.izanYorumImza || (!itirazN && !adresler.length)) continue;
    kap.izanYorumImza = imza;
    const uygula = (bulunan) => {
      const arsivde = bulunan.find((b) => b && b.durum !== "bilinmiyor");
      let s;
      if (arsivde) s = arsivde;
      else {
        const isaret = [];
        const baglanti = bulunan.find((b) => b && b.durum === "bilinmiyor");
        if (baglanti) isaret.push({ yorum: true, ad: "Yorumda doğrulama bağlantısı", ipucu: "Bir yorumda doğrulama kuruluşunun yazısı paylaşılmış; açıp okuyun: " + baglanti.adres });
        if (itirazN >= 2) isaret.push({ yorum: true, ad: "Yorumlarda itiraz", ipucu: `${itirazN} yorumda bunun yanlış ya da sahte olduğu söyleniyor. Yorumlar da yanılabilir; karar vermeden önce kaynağa bakın.` });
        if (!isaret.length) return;
        const onceki = (kap.izanIlk && kap.izanIlk.taktikler) || IzanEslestir.taktikler(kap.izanIlk?.metin || mesaj.innerText || "");
        s = { metin: kap.izanIlk?.metin, durum: "dikkat", taktikler: [...onceki, ...isaret] };
      }
      kap.izanEtiket?.remove();
      delete kap.dataset.izanRisk;
      const e = etiketYap(s); mesaj.insertAdjacentElement("beforeend", e); kap.izanEtiket = e;
      const tur = s.dolandiricilik ? "dolandiricilik" : s.durum;
      if (RISKLI.has(tur)) { kap.dataset.izanRisk = tur; kap.izanSonuc = s; }
      sayaciGuncelle();
    };
    if (adresler.length) chrome.runtime.sendMessage({ tur: "adresler", adresler }, (c) => uygula(c && c.tamam ? c.sonuclar : []));
    else uygula([]);
  }
}

// ---- Paylaşmadan önce dur ----
// Yanlış, dolandırıcılık ya da dikkat etiketli bir gönderide Paylaş / Yeniden gönder / İlet düğmesine
// basılınca paylaşım bir kez durdurulur ve kullanıcıya sorulur ("doğruluk hatırlatması").
const PAYLAS = /payla[şs]|share|retweet|repost|yeniden g[öo]nder|yeniden yay[ıi]nla|alıntıla|ilet|forward|g[öo]nder/i;
function paylasDugmesi(hedef) {
  for (let el = hedef, i = 0; el && i < 6; el = el.parentElement, i++) {
    if (!(el.matches?.('button, [role="button"], a'))) continue;
    const ad = [el.getAttribute("aria-label"), el.getAttribute("data-testid"), el.getAttribute("title"), (el.innerText || "").slice(0, 40)].join(" ");
    if (PAYLAS.test(ad)) return el;
  }
  return null;
}
const DUR_YAZI = { yanlis: "Doğrulayıcılar bu gönderideki iddiayı yanlış bulmuş.",
  dolandiricilik: "Doğrulayıcılar bunu bir dolandırıcılık girişimi olarak incelemiş. Paylaşırsanız yakınlarınız da tuzağa düşebilir.",
  dikkat: "Bu gönderi doğrulanmamış ve yanlış bilgide sık görülen ikna taktikleri içeriyor.",
  tuzak: "Bu mesaj bir hesap ya da para tuzağı olabilir. Paylaşırsanız yakınlarınız da zarar görebilir." };
document.addEventListener("click", (o) => {
  if (!ayar.acik || o.target.closest?.(".izan-etiket, .izan-dur")) return;
  const d = paylasDugmesi(o.target); if (!d) return;
  const kap = d.closest("[data-izan-risk]"); if (!kap || kap.dataset.izanOnay) return;
  o.preventDefault(); o.stopImmediatePropagation();
  const tur = kap.dataset.izanRisk, s = kap.izanSonuc || {};
  document.querySelector(".izan-dur")?.remove();
  const p = document.createElement("div"); p.className = "izan-dur";
  const b = document.createElement("b"); b.textContent = "Paylaşmadan önce bir saniye";
  const m = document.createElement("p"); m.textContent = DUR_YAZI[tur] + " Yine de paylaşmak istiyor musunuz?";
  const vazgec = document.createElement("button"); vazgec.textContent = "Vazgeç"; vazgec.className = "izan-dur-ana";
  const yine = document.createElement("button"); yine.textContent = "Yine de paylaş";
  vazgec.onclick = () => p.remove();
  yine.onclick = () => { p.remove(); kap.dataset.izanOnay = "1"; d.click(); };
  p.append(b, m);
  if (s.adres) { const a = document.createElement("a"); a.href = s.adres; a.target = "_blank"; a.textContent = "Doğrulama yazısını aç"; p.append(a); }
  p.append(document.createElement("br"), vazgec, yine);
  document.body.append(p); vazgec.focus();
  chrome.runtime.sendMessage({ tur: "durdurma" });
}, true);

// ---- Para ya da şifre gitmeden önce dur ----
// (1) Uyarılı mesajdaki IBAN kopyalanırken, (2) uyarılı mesajdaki bağlantıya basılırken,
// (3) bir kurumu taklit eden sayfada şifre kutusuna girilirken kullanıcı bir kez durdurulur.
function durPaneli(baslik, yazi, ana, yine, devam) {
  document.querySelector(".izan-dur")?.remove();
  const p = document.createElement("div"); p.className = "izan-dur";
  const b = document.createElement("b"); b.textContent = baslik; const m = document.createElement("p"); m.textContent = yazi;
  const d1 = document.createElement("button"); d1.className = "izan-dur-ana"; d1.textContent = ana; d1.onclick = () => p.remove();
  const d2 = document.createElement("button"); d2.textContent = yine; d2.onclick = () => { p.remove(); devam(); };
  p.append(b, m, d1, d2); document.body.append(p); d1.focus();
  chrome.runtime.sendMessage({ tur: "durdurma" });
}
document.addEventListener("copy", (o) => {
  if (!ayar.acik) return;
  const secim = getSelection(), yazi = String(secim), dugum = secim.anchorNode;
  const el = dugum && (dugum.nodeType === 1 ? dugum : dugum.parentElement);
  if (!IzanTuzak.ibanVar(yazi) || !el?.closest('[data-izan-risk="tuzak"]')) return;
  o.preventDefault(); o.stopImmediatePropagation();
  durPaneli("Para göndermeden önce arayın", "Bu IBAN, sizden para isteyen bir mesajda geçiyor. Mesajı yazan kişinin hesabı çalınmış olabilir. Önce telefonla arayıp sesini duyun.",
    "Önce arayacağım", "Aradım, IBAN'ı kopyala", () => navigator.clipboard.writeText(yazi).catch(() => {}));
}, true);
document.addEventListener("click", (o) => {
  if (!ayar.acik) return;
  const a = o.target.closest?.("a[href]"); if (!a || a.closest(".izan-etiket, .izan-dur") || a.dataset.izanOnay) return;
  const s = a.closest('[data-izan-risk="tuzak"]')?.izanSonuc; if (s?.tuzak?.tur !== "baglanti") return;
  o.preventDefault(); o.stopImmediatePropagation();
  durPaneli("Bu bağlantıya tıklamayın", s.tuzak.neden + " " + s.tuzak.yap, "Vazgeç", "Yine de aç", () => { a.dataset.izanOnay = "1"; a.click(); });
}, true);
let sayfaOnay = false;
document.addEventListener("focusin", (o) => {
  if (!ayar.acik || sayfaOnay || o.target.type !== "password") return;
  const s = IzanTuzak.sahteAdres(location.hostname); if (!s || !s.taklit) return;
  o.target.blur();
  durPaneli("Şifrenizi yazmayın", `Bu sayfanın adresi "${s.alan}". Gerçek adres ${s.gercek}. Buraya yazdığınız şifre dolandırıcıya gidebilir.`, "Şifremi yazmayacağım", "Adresi kontrol ettim", () => { sayfaOnay = true; });
}, true);

// Görsel etiketi görselin sol üst köşesine konur.
function gorselEtiketiKoy(el, s) {
  if (s.durum === "yok") return;
  const kap = el.parentElement;
  if (getComputedStyle(kap).position === "static") kap.style.position = "relative";
  const e = etiketYap(s); e.classList.add("izan-gorsel-etiketi");
  kap.append(e);
}

function sayaciGuncelle() { chrome.runtime.sendMessage({ tur: "sayac", uyari }); }

async function tara() {
  if (!ayar.acik) return;
  yorumlariIncele();
  const adaylar = adaylariTopla();
  if (adaylar.length) {
    chrome.runtime.sendMessage({ tur: "etiketle", metinler: adaylar.map(a => a.metin) }, (c) => {
      if (!c || !c.tamam) return;          // sunucu kapalıysa sessizce geç
      const sonuc = new Map(c.sonuclar.map(s => [s.metin, s]));
      for (const a of adaylar) { const s = sonuc.get(a.metin); if (s) etiketKoy(a.el, s); }
      sayaciGuncelle(); yorumlariIncele();
    });
  }
  if (ayar.gorseller && ayar.sunucu) {       // görsellerdeki yazıyı okumak için İzan sunucusu gerekir
    for (const g of gorselleriTopla()) {
      chrome.runtime.sendMessage({ tur: "gorsel", adres: g.adres }, (c) => {
        if (c && c.tamam && c.sonuc) { gorselEtiketiKoy(g.el, c.sonuc); sayaciGuncelle(); }
      });
    }
  }
}

// Video kontrolünün sonucu sayfanın sağ alt köşesinde bir kutuda gösterilir.
function panelGoster(baslik, s) {
  document.querySelector(".izan-panel")?.remove();
  const p = document.createElement("div"); p.className = "izan-panel";
  const kapat = document.createElement("button"); kapat.textContent = "×"; kapat.onclick = () => p.remove();
  const b = document.createElement("b"); b.textContent = baslik;
  p.append(kapat, b);
  if (s && s.durum && s.durum !== "yok") { const e = etiketYap(s); e.classList.add("izan-acik"); p.append(e); }
  else if (s) { const m = document.createElement("p"); m.textContent = s.mesaj || "Videoda doğrulanmış bir iddiaya benzeyen bir şey bulunamadı. Bu, videonun doğru olduğu anlamına gelmez."; p.append(m); }
  document.body.append(p);
}

chrome.runtime.onMessage.addListener((m) => {
  if (m.tur === "video_basladi") panelGoster("İzan videoyu dinliyor… (bir iki dakika sürebilir)");
  if (m.tur === "video_sonuc") panelGoster("İzan video sonucu", m.sonuc || { mesaj: m.hata });
});

// Sayfa kaydırıldıkça yeni gönderiler gelir; değişiklik durduktan 1,5 sn sonra yeniden tara.
let bekle;
new MutationObserver(() => { clearTimeout(bekle); bekle = setTimeout(tara, 1500); })
  .observe(document.body, { childList: true, subtree: true });

chrome.storage.sync.get({ acik: true, hepsini_goster: false, gorseller: true, sunucu: "" }, (a) => { ayar = a; tara(); });
