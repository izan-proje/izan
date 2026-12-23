// arkaplan.js — Sayfadaki metinleri İzan arşivinde arar ve sonucu sayfaya geri verir.
// Kurulumdan sonra hiçbir ayar gerekmez: arama eklentinin içindeki arşivle, cihazda yapılır (eslestir.js);
// gezilen sayfalar hiçbir yere gönderilmez. İsteğe bağlı olarak bir İzan sunucusu adresi girilirse
// (Gelişmiş ayarlar) anlam benzerliği de kullanılır, görsellerdeki yazı ve videolardaki konuşma da okunur.
importScripts("eslestir.js");
const VARSAYILAN = { sunucu: "", acik: true, hepsini_goster: false, gorseller: true };
let dizinYukleniyor = null;
function dizinHazir() {                       // arşiv dizini ilk istekte bir kez yüklenir
  if (IzanEslestir.hazir()) return Promise.resolve();
  if (!dizinYukleniyor) dizinYukleniyor = fetch(chrome.runtime.getURL("arsiv_dizin.json")).then((r) => r.json()).then((d) => IzanEslestir.hazirla(d));
  return dizinYukleniyor;
}
async function yerelEtiketle(metinler) {
  await dizinHazir(); return { sonuclar: metinler.map((m) => IzanEslestir.etiketle(m)) };
}

const ayarAl = () => new Promise((t) => chrome.storage.sync.get(VARSAYILAN, t));
async function sunucuya(yol, veri) {
  const ayar = await ayarAl();
  if (!ayar.sunucu) throw new Error("sunucu yok");
  const yanit = await fetch(ayar.sunucu.replace(/\/$/, "") + yol, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(veri)
  });
  return yanit.json();
}

// Görseli indirip base64 metne çevirir (arka plan betiği her siteden görsel indirebilir).
async function gorselBase64(adres) {
  const blob = await (await fetch(adres)).blob();
  if (blob.size > 6e6) throw new Error("görsel çok büyük");
  const bayt = new Uint8Array(await blob.arrayBuffer());
  let ikili = ""; for (let i = 0; i < bayt.length; i += 0x8000) ikili += String.fromCharCode(...bayt.subarray(i, i + 0x8000));
  return btoa(ikili);
}

chrome.runtime.onMessage.addListener((mesaj, gonderen, cevapla) => {
  if (mesaj.tur === "etiketle") {
    sunucuya("/etiketle", { metinler: mesaj.metinler })
      .catch(() => yerelEtiketle(mesaj.metinler))           // sunucu yoksa ya da ulaşılamazsa cihazdaki arşiv
      .then((c) => cevapla({ tamam: true, ...c })).catch((e) => cevapla({ tamam: false, hata: String(e) }));
    return true; // cevap sonra gelecek
  }
  if (mesaj.tur === "gorsel") {
    gorselBase64(mesaj.adres)
      .then((b64) => sunucuya("/gorsel", { gorsel: b64, adres: mesaj.adres }))
      .then((c) => cevapla({ tamam: true, ...c })).catch((e) => cevapla({ tamam: false, hata: String(e) }));
    return true;
  }
  if (mesaj.tur === "adresler") {      // yorumlardaki doğrulama bağlantıları arşivde aranır
    dizinHazir().then(() => cevapla({ tamam: true, sonuclar: mesaj.adresler.map((x) => IzanEslestir.adresle(x)) }))
      .catch((e) => cevapla({ tamam: false, hata: String(e) }));
    return true;
  }
  if (mesaj.tur === "durdurma") {       // paylaşmadan önce uyarı sayısı (yalnızca sayı)
    chrome.storage.local.get({ durdurma: 0 }, (x) => chrome.storage.local.set({ durdurma: x.durdurma + 1 }));
  }
  if (mesaj.tur === "sayac") {          // simgenin üzerindeki sayı: sayfadaki uyarı sayısı
    chrome.action.setBadgeText({ tabId: gonderen.tab.id, text: mesaj.uyari ? String(mesaj.uyari) : "" });
    chrome.action.setBadgeBackgroundColor({ color: "#c0392b" });
  }
});

// Sağ tık menüsü: videodaki konuşmayı yazıya çevirip arşivde arar.
chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: "izan_video", title: "İzan ile bu videoyu kontrol et", contexts: ["video", "page", "link"] });
});
chrome.contextMenus.onClicked.addListener(async (bilgi, sekme) => {
  if (bilgi.menuItemId !== "izan_video") return;
  // Video dosyası doğrudan oynatılıyorsa onun adresi, değilse bağlantı ya da sayfa adresi (YouTube, Facebook, TikTok...)
  const adres = (bilgi.srcUrl && !bilgi.srcUrl.startsWith("blob:")) ? bilgi.srcUrl : (bilgi.linkUrl || bilgi.pageUrl);
  chrome.tabs.sendMessage(sekme.id, { tur: "video_basladi" });
  try {
    const c = await sunucuya("/video", { adres });
    chrome.tabs.sendMessage(sekme.id, { tur: "video_sonuc", sonuc: c.sonuc, hata: c.hata });
  } catch (e) {
    chrome.tabs.sendMessage(sekme.id, { tur: "video_sonuc", hata: "Videodaki konuşmayı yazıya çevirmek için İzan sunucusu gerekir (eklenti penceresi > Gelişmiş)." });
  }
});
