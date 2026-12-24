// eslestir.js — İzan arşivinde, sunucusuz ve internetsiz arama (eklenti ve telefon sayfası birlikte kullanır).
// Metni Türkçe küçük harfe çevirir, 3–5 harflik parçalara böler (kod/araclar.py ve scikit-learn ile birebir aynı),
// arşivdeki doğrulanmış iddialarla benzerliğini ölçer. Benzerlik eşiğin üstündeyse doğrulayıcının kararını döndürür.
// Kullanıcının okuduğu sayfalar hiçbir yere gönderilmez; her şey cihazda olur.

const IzanEslestir = (() => {
  let D = null, ters = null, normlar = null;                  // dizin, ters dizin (parça -> [kayıt, ağırlık]), kayıt normları
  const DURUM = ["iddia", "durum", "gerekce", "kaynak", "tarih", "adres", "dolandiricilik"];

  const trKucuk = (s) => String(s).replace(/I/g, "ı").replace(/İ/g, "i").toLowerCase();
  function gonderiTemizle(s) {
    s = String(s).replace(/https?:\/\/\S+|www\.\S+/g, " ");
    s = s.replace(/(^|\s)@[\p{L}\p{N}_]+/gu, " ").replace(/#/g, " ");
    return s.replace(/\s+/g, " ").trim();
  }
  function aramaMetni(s) {
    s = String(s).replace(/’/g, "'").replace(/‘/g, "'").replace(/“/g, '"').replace(/”/g, '"').trim();
    s = s.replace(/[\s.!?…:;,]+$/u, "");
    s = s.replace(/\s*(iddiası|iddiaları|İddiası|İddiaları)$/u, "");
    s = s.replace(/^["\s]+|["\s]+$/gu, "");
    return trKucuk(s);
  }
  // scikit-learn analyzer="char_wb", ngram_range=(3,5) ile aynı
  function parcalar(metin) {
    const sayac = new Map();
    for (const k of metin.toLowerCase().replace(/\s\s+/g, " ").split(/\s+/).filter(Boolean)) {
      const w = Array.from(" " + k + " ");
      for (let n = 3; n <= 5; n++) {
        let o = 0; const ekle = (p) => sayac.set(p, (sayac.get(p) || 0) + 1);
        ekle(w.slice(o, o + n).join(""));
        while (o + n < w.length) { o++; ekle(w.slice(o, o + n).join("")); }
        if (o === 0) break;
      }
    }
    return sayac;
  }
  function vektor(metin) {                                       // sublinear tf × idf, L2 normlu
    const v = new Map(); let t = 0;
    for (const [p, c] of parcalar(metin)) { const idf = D.idf[p]; if (idf === undefined) continue; const a = (1 + Math.log(c)) * idf; v.set(p, a); t += a * a; }
    t = Math.sqrt(t) || 1; for (const [p, a] of v) v.set(p, a / t);
    return v;
  }
  function hazirla(dizin) {
    D = dizin; ters = new Map();
    D.kayit.forEach((k, i) => {
      for (const [p, a] of vektor(aramaMetni(k[0]))) { if (!ters.has(p)) ters.set(p, []); ters.get(p).push(i, a); }
    });
  }
  function enIyi(metin) {
    const q = vektor(aramaMetni(gonderiTemizle(metin))); const puan = new Float32Array(D.kayit.length);
    for (const [p, a] of q) { const l = ters.get(p); if (!l) continue; for (let j = 0; j < l.length; j += 2) puan[l[j]] += a * l[j + 1]; }
    let en = 0; for (let i = 1; i < puan.length; i++) if (puan[i] > puan[en]) en = i;
    return [en, puan[en]];
  }
  // Uzun metin (gönderi, görseldeki yazı) cümlelere bölünür; en çok benzeyen parça kullanılır (kod/sunucu.py de böyle yapar)
  function metinParcalari(metin) {
    metin = metin.replace(/\s+/g, " ").trim();
    const c = metin.split(/(?<=[.!?…])\s+|\n/).map((x) => x.trim()).filter((x) => x.length >= 15);
    const aday = [metin.slice(0, 300), ...c, ...c.slice(0, -1).map((x, i) => x + " " + c[i + 1])];
    return [...new Set(aday)].filter((a) => a.length >= 20).slice(0, 80).map((a) => a.slice(0, 300));
  }

  // ---- İkna taktikleri (kod/arama_ve_uyari.py bu kuralları ölçer) ----
  // Arşivde olmayan YENİ gönderilerde doğru/yanlış denmez; yanlış bilgide sık görülen taktikler gösterilir.
  const TAKTIK = [
    ["Paylaşım baskısı", "Doğru bilgi sizi acele ettirmez; paylaşmadan önce kaynağa bakın.",
     /hemen payla|payla[şs]ın|payla[şs]al[ıi]m|payla[şs]may[ıa]|yayal[ıi]m|yay[ıi]n l[üu]tfen|herkes duysun|duymayan kalmas[ıi]n|silinmeden|kald[ıi]r[ıi]lmadan|sevdikleriniz(e|i) (g[öo]nderin|uyar)|t[üu]m gruplara|acil payla/],
    ["Kaynaksız otorite", "Adı verilmeyen uzman ya da “tanıdık doktor” bir kaynak değildir.",
     /uzmanlar uyar|uzmanlar[ıi]n? a[çc][ıi]klad|bilim insanlar[ıi] (uyar|a[çc][ıi]kla|ke[şs]fet)|doktor (bir )?arkada[şs]|tan[ıi]d[ıi][ğg][ıi]m bir (doktor|polis|asker|hem[şs]ire)|g[üu]venilir bir kaynak|yetkili bir kaynak|i[çc]eriden bilgi|bir hem[şs]ire|abd'?li bilim|japon bilim|harvard/],
    ["“Saklanıyor” söylemi", "“Medya göstermiyor” sözü kanıt yerine geçmez; resmî kaynaklara bakın.",
     /medya (bunu )?(g[öo]stermiyor|yazm[ıi]yor|susuyor)|saklan[ıi]yor|gizleniyor|kimse (bunu )?(s[öo]ylemiyor|bilmiyor)|sans[üu]rlen|ger[çc]ekleri (a[çc][ıi]kl|g[öo]r)|uyan[ıi]n|uyuyan|haber yap[ıi]lm[ıi]yor|engellen(meden|iyor)/],
    ["Korku ve öfke dili", "Güçlü duygu uyandıran gönderiler daha az sorgulanır; sakin kalıp kontrol edin.",
     /(^|[^a-zçğıöşü])dikkat([^a-zçğıöşü]|$)|(^|[^a-zçğıöşü])[şs]ok([^a-zçğıöşü]|$)|inanamayacaks[ıi]n|felaket|katliam|zehirl|[öo]l[üu]me yol|kanser yap|tehlike alt[ıi]nda|korkun[çc]|vah[şs]et|rezalet|kan dondur/],
    ["Mucize vaadi", "“Kesin çözüm”, “%100 etkili” gibi vaatler bilimde nadirdir.",
     /mucize|%100|y[üu]zde ?y[üu]z|kesin (tedavi|[çc][öo]z[üu]m|olarak iyile)|an[ıi]nda iyile|tamamen iyile|doktorlar[ıi]n (bilmedi|sakl)|ila[çc]s[ıi]z tedavi/],
    ["Dolandırıcılık kalıbı", "Bedava ürün, para yardımı ya da çekiliş vaadiyle bilgi isteyen bağlantılara tıklamayın.",
     /bedava|[üu]cretsiz (hediye|internet|buzdolab|tablet)|hediye ([çc]eki|ediyor)|[çc]ekili[şs]|para yard[ıi]m[ıi]|linke t[ıi]kla|ba[şs]vurun|kazand[ıi]n[ıi]z|ilk \d+ ki[şs]i/],
  ];
  function taktikler(metin) {
    const m = String(metin).replace(/İ/g, "i").replace(/I/g, "ı").toLowerCase();
    const b = TAKTIK.filter((t) => t[2].test(m)).map((t) => ({ ad: t[0], ipucu: t[1] }));
    const harf = [...String(metin)].filter((c) => /\p{L}/u.test(c));
    if (!b.some((t) => t.ad === TAKTIK[3][0]) && harf.length > 30 &&
        (harf.filter((c) => c !== c.toLowerCase()).length / harf.length > 0.6 || (String(metin).match(/!/g) || []).length >= 3))
      b.push({ ad: TAKTIK[3][0], ipucu: TAKTIK[3][1] });
    return b;
  }

  // ---- Yorumlardaki doğrulama bağlantıları ----
  // Gönderinin altındaki yorumda bir doğrulama yazısının bağlantısı varsa, o yazı arşivde aranır.
  const DOGRULAYICI = /(teyit\.org|dogrulukpayi\.com|dogrula\.org|malumatfurus\.org|iletisim\.gov\.tr|factcheck\.|snopes\.com|fullfact\.org)/i;
  let adresHaritasi = null;
  function adresSade(a) {
    try {
      let u = new URL(a.startsWith("http") ? a : "https://" + a);
      if (/(^|\.)facebook\.com$/.test(u.hostname) && u.pathname.startsWith("/l.php") && u.searchParams.get("u")) u = new URL(u.searchParams.get("u"));
      return (u.hostname.replace(/^www\./, "") + u.pathname.replace(/\/+$/, "")).toLowerCase();
    } catch (e) { return ""; }
  }
  function adresle(a) {
    if (!adresHaritasi) { adresHaritasi = new Map(); D.kayit.forEach((k, i) => { if (k[5]) adresHaritasi.set(adresSade(k[5]), i); }); }
    const sade = adresSade(a); if (!sade || !DOGRULAYICI.test(sade)) return null;
    const i = adresHaritasi.get(sade);
    if (i === undefined) return { durum: "bilinmiyor", adres: a };
    const k = D.kayit[i];
    return { durum: k[1], karar: { yanlis: "Yanlış", dogru: "Doğru", karisik: "Belirsiz/Karışık" }[k[1]], benzerlik: 1, eslesen_iddia: k[0],
             gerekce: k[2], kaynak: k[3], tarih: k[4], adres: k[5], dolandiricilik: !!k[6], yorumdan: true };
  }
  // Yorumlarda itiraz: yorumlar da yanılabileceği için karar değil, yalnızca işaret olarak kullanılır.
  const ITIRAZ = /yalan|sahte|as[ıi]ls[ıi]z|do[ğg]ru de[ğg]il|fake|yalanland|uydurma|dolandır|inanmay[ıi]n|yanl[ıi][şs] (haber|bilgi)|palavra|dezenformasyon|teyit/i;
  const itiraz = (metin) => ITIRAZ.test(String(metin).replace(/İ/g, "i").replace(/I/g, "ı").toLowerCase());
  // ---- Yanlışı düzelten gönderiler ----
  // "Bu iddia yanlış" diyen ya da "… zararlı mı?" diye soran gönderi de arşivle eşleşir, ama kendisi yanlış bilgi yaymaz.
  // Böyle gönderide "YANLIŞ" yerine "İDDİA İNCELENDİ" yazılır; doğrulayıcının kararı yine gösterilir.
  const DUZELTME = /iddia[a-zçğıöşü]* .{0,30}(yanlış|doğru değil|asılsız|gerçek değil|yalan)|yalanla(dı|ndı|yarak|mış)|doğru değil|gerçek değil|gerçek dışı|gerçeği yansıtm|asılsız|montaj|uydurma|yalan haber|haber(ler)?i? (yalan|sahte)|teyit|dezenformasyon|şehir efsanesi|söylenti|dedikodu|bilinen yanlış|yanlış bilgi|sanılanın aksine|zararlı değil|(bilimsel|bir) (karşılığı|dayanağı|kanıtı?|açıklaması) (yok|bulunm)|iddia edil(di|iyor|miş)|iddiası(\s*https?:\S*)?\s*$|anlamına gelm(iyor|ez)|(^|\s)m[ıiuü](\s+yoksa[^?]*|dır|dir|dur|dür)?\s*\?/;
  const duzeltme = (metin) => DUZELTME.test(trKucuk(metin));
  function duzeltmeyseDegistir(s) {
    return (s.durum === "yanlis" || s.durum === "karisik") && !s.yorumdan && duzeltme(s.metin || "") ? { ...s, asil: s.durum, durum: "inceleme", dolandiricilik: false } : s;
  }
  function etiketle(metin) {
    let en = [-1, 0];
    for (const p of (metin.length > 300 ? metinParcalari(metin) : [metin])) { const s = enIyi(p); if (s[1] > en[1]) en = s; }
    if (en[0] < 0 || en[1] < D.esik) { const t = taktikler(metin); return t.length ? { metin, durum: "dikkat", taktikler: t } : { metin, durum: "yok" }; }
    const k = D.kayit[en[0]];
    return duzeltmeyseDegistir({ metin, durum: k[1], karar: { yanlis: "Yanlış", dogru: "Doğru", karisik: "Belirsiz/Karışık" }[k[1]],
             benzerlik: Math.round(en[1] * 100) / 100, eslesen_iddia: k[0], gerekce: k[2], kaynak: k[3], tarih: k[4],
             adres: k[5], dolandiricilik: !!k[6], yerel: true });
  }
  return { hazirla, etiketle, duzeltme, duzeltmeyseDegistir, taktikler, adresle, itiraz, DOGRULAYICI, hazir: () => D !== null, aramaMetni, gonderiTemizle, vektor };
})();
if (typeof module !== "undefined") module.exports = IzanEslestir;
