// acilir.js — Eklenti simgesine tıklanınca açılan küçük ayar penceresi.
const VARSAYILAN = { sunucu: "", acik: true, hepsini_goster: false, gorseller: true };
const $ = (id) => document.getElementById(id);

async function sunucuyuDene(adres) {
  if (!adres) {        // varsayılan: sunucusuz, arşiv eklentinin içinde
    $("durum").innerHTML = `<span class="iyi">Hazır.</span> Arşiv bu eklentinin içinde; okuduğunuz sayfalar hiçbir yere gönderilmez.`;
    return;
  }
  try {
    const c = await (await fetch(adres.replace(/\/$/, ""))).json();
    $("durum").innerHTML = `<span class="iyi">İzan sunucusuna bağlı.</span> Görseller ve videolar da okunur.`;
  } catch (e) {
    $("durum").innerHTML = `<span class="kotu">Sunucuya ulaşılamadı;</span> eklentinin içindeki arşiv kullanılıyor.`;
  }
}

chrome.storage.sync.get(VARSAYILAN, (a) => {
  $("acik").checked = a.acik; $("hepsi").checked = a.hepsini_goster; $("gorsel").checked = a.gorseller; $("sunucu").value = a.sunucu;
  sunucuyuDene(a.sunucu);
});
$("acik").onchange = (e) => chrome.storage.sync.set({ acik: e.target.checked });
$("gorsel").onchange = (e) => chrome.storage.sync.set({ gorseller: e.target.checked });
$("hepsi").onchange = (e) => chrome.storage.sync.set({ hepsini_goster: e.target.checked });
$("sunucu").onchange = (e) => { chrome.storage.sync.set({ sunucu: e.target.value }); sunucuyuDene(e.target.value); };

// Bu cihazda İzan'ın kaç kez paylaşımı durdurduğu (yalnızca sayı tutulur, içerik tutulmaz)
chrome.storage.local.get({ durdurma: 0 }, (a) => {
  if (a.durdurma) $("istatistik").textContent = `İzan bu tarayıcıda ${a.durdurma} kez “paylaşmadan önce bir saniye” dedi.`;
});
