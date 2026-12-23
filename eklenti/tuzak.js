// tuzak.js — Hesap çalma ve "tanıdık hesabından para isteme" dolandırıcılığını tanır (eklenti ve telefon sayfası kullanır).
// AMAÇ   : Dolandırıcılığın üç anında uyarmak: (1) şifre/kod çalınırken, (2) telefona uzaktan erişim kurdurulurken,
//          (3) çalınan hesaptan arkadaşlardan para istenirken.
// GİRDİ  : bir mesajın metni ya da bir sayfanın adresi.   ÇIKTI: tuzak türü, nedeni ve ne yapılacağı (yoksa null).
// BASİTÇE: İzan "bu kişi dolandırıcı" demez; "para göndermeden önce telefonla ara" der. Her şey cihazda olur.
// Bu kuralların kaç tuzağı yakaladığı kod/arama_ve_uyari.py ile ölçülür.
const IzanTuzak = (() => {
  const HARF = { "ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "â": "a", "î": "i", "û": "u" };
  const sade = (s) => String(s).replace(/İ/g, "i").replace(/I/g, "i").toLowerCase().replace(/[çğıöşüâîû]/g, (c) => HARF[c]).replace(/\s+/g, " ").trim();

  const IBAN = /\btr ?\d{2}(?: ?\d){22}(?!\d)/;
  const PARA = /\biban|\bhavale|\beft\b|\bborc\b|\bodunc|\bpara(?:ya|yi|m|n)?\b|\d ?(?:bin ?)?(?:tl|lira)\b|\b\d+ ?bin\b|\bbin lira/;
  const ISTEK = /\b(?:gonder|yolla|at|aktar|yatir|ver|cikar|yap|hallet)(?:i?r|a?r|ebilir|abilir|iver|ıver)? ?m[iu]s[iu]n|\b(?:gonder|yolla|aktar|yatir)(?:sene|sana|in|iniz|ir|ebilir)?\b|\b(?:atsana|atabilir|verebilir|yapabilir|cikarabilir|gonderebilir|yollayabilir)|\blazim\b|\bihtiyac|\bsikisti|\brica (?:et|ed)|\bvar m[iu]\b/;
  const BASKI = /\bacil|\bhemen\b|\bsu an (?:ara|konus|musait)|\b(?:arama|konusam|acam)(?:iyor|a|am)|\btoplantida|\blimit|\bkart[iı]m (?:bloke|calis)|\bmobil banka|\buygulama(?:ya|m)? (?:gir|acil)|\b(?:yarin|aksam|aksama|haftaya|gun icinde) (?:geri|iade|yatir|gonder|ver|at)|\bkimseye (?:soyle|bahset)|\byeni numaram|\btelefonum (?:bozul|kiril|calin)|\bistemezdim/;
  const KOD = /\b(?:dogrulama|onay|guvenlik|sms|whatsapp|(?:6|alti|4|dort) haneli) (?:kod|sifre)|\bkod(?:u|unu)? (?:geldi|gelecek|geldiyse)|\bgelen (?:kod|sifre)|\bsifreni\b|\bkart(?:inin)? (?:numara|bilgi)|\bcvv\b/;
  const KOD_ISTEK = /\b(?:gonder|yolla|at|soyle|ilet|yaz|ver|paylas|oku)(?:r|ir|ar|er|sana|sene|in|iniz|yun|yunuz|iver|ebilir|abilir|eyebilir)?(?: ?m[iu]s[iu]n(?:iz)?)?\b/;
  const KOD_IYI = /paylasma|kimseyle|soylemeyin|vermeyin|gondermeyin|iletmeyin/;            // bankanın gerçek uyarısı
  const UZAKTAN = /\bany ?desk|\bteam ?viewer|\brust ?desk|\balpemix|\bekran(?:ini|inizi)? (?:paylas|yansit)|\buzaktan (?:erisim|baglan|destek)|\.apk\b|\bapk\b/;
  const YEM = /\bhesab(?:in|iniz)[a-z]* .{0,25}(?:kapat|askiya|silin|kisitla|durdur)|\btelif|\bmavi tik|\bbana oy|\boy ver(?:ir|sene|iver|ebilir)|\b(?:seni|sizi|hakkinda|hakkinizda) .{0,25}(?:sikayet|paylasmis)|\b(?:bu|bundaki|fotograftaki|videodaki|buradaki) sen mi|\bkargo(?:n|nuz)[a-z]* .{0,40}(?:adres|teslim edileme|odeme|gumruk)|\bhgs|\bceza(?:niz|n)\b|\bicra(?:niz|lik oldun| takib| dosya)|\bdogrula(?:mak|yin|)\b/;
  const YATIRIM = /\b\d+ ?(?:bin)? ?(?:tl|lira)? ?(?:koydum|yatirdim|attim|gonderdim).{0,40}\b(?:aldim|kazandim|cektim)|\bgaranti(?:li)? (?:kazanc|gelir)|\bbenim gibi (?:yatirim|kazan)|\b(?:gunluk|haftalik) .{0,20}(?:kazanc|kazandiri)/;

  // Sık taklit edilen kurumlar ve gerçek alan adları. Adında kurum geçen ama gerçek adres olmayan site şüphelidir.
  const KURUM = { instagram: ["instagram.com"], facebook: ["facebook.com", "fb.com"], whatsapp: ["whatsapp.com", "whatsapp.net"],
    telegram: ["telegram.org"], tiktok: ["tiktok.com"], netflix: ["netflix.com"], paypal: ["paypal.com"],
    edevlet: ["turkiye.gov.tr"], "e-devlet": ["turkiye.gov.tr"], turkiyegov: ["turkiye.gov.tr"], ptt: ["ptt.gov.tr", "pttavm.com", "turkiye.gov.tr"],
    ziraat: ["ziraatbank.com.tr", "ziraatkatilim.com.tr"], garantibbva: ["garantibbva.com.tr", "garanti.com.tr"], isbank: ["isbank.com.tr"],
    akbank: ["akbank.com", "akbank.com.tr"], yapikredi: ["yapikredi.com.tr"], vakifbank: ["vakifbank.com.tr"], halkbank: ["halkbank.com.tr"],
    denizbank: ["denizbank.com"], enpara: ["enpara.com"], papara: ["papara.com"], trendyol: ["trendyol.com"], hepsiburada: ["hepsiburada.com"], sahibinden: ["sahibinden.com"] };
  function alanAdi(adres) {
    const m = String(adres).toLowerCase().match(/^(?:https?:\/\/)?(?:[^\/@\s]*@)?([^\/\s:?#]+)/); return m ? m[1].replace(/^www\./, "").replace(/\.+$/, "") : "";
  }
  // Adres bir kurumu taklit ediyorsa kurumun adını, başka bir şüphe varsa kısa açıklamayı döndürür.
  function sahteAdres(adres) {
    const a = alanAdi(adres); if (!a) return null;
    if (/(?:^|\.)gov\.tr$|(?:^|\.)edu\.tr$/.test(a)) return null;
    for (const [ad, gercek] of Object.entries(KURUM)) {
      if (gercek.some((g) => a === g || a.endsWith("." + g))) return null;
    }
    for (const [ad, gercek] of Object.entries(KURUM)) {
      const re = ad.length <= 4 ? new RegExp("(?:^|[.-])" + ad + "(?:[.-]|$)") : new RegExp(ad);
      if (re.test(a)) return { taklit: ad, gercek: gercek[0], alan: a };
    }
    if (/^\d{1,3}(?:\.\d{1,3}){3}$/.test(a)) return { taklit: null, alan: a };
    if (/(?:^|\.)xn--/.test(a)) return { taklit: null, alan: a };
    return null;
  }
  const baglantilar = (metin) => String(metin).match(/(?:https?:\/\/|www\.)[^\s<>"]+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|info|xyz|site|online|top|shop|club|live|link|click|app|ly|gl|cc|io|co|me)(?:\.tr)?(?:\/[^\s<>"]*)?/gi) || [];

  const TUR = {
    para: { etiket: "İzan: ÖNCE ARA", baslik: "Bu mesajda sizden para isteniyor.",
      neden: "Çalınan hesaplardan arkadaşlara ve akrabalara bu tür mesajlar gönderiliyor. İzan mesajı gerçekten tanıdığınızın yazıp yazmadığını bilemez.",
      yap: "Para göndermeden önce bu kişiyi telefonla arayıp sesini duyun. Aynı sohbetten sormayın; karşınızdaki dolandırıcı olabilir." },
    kod: { etiket: "İzan: KODU VERME", baslik: "Bu mesajda sizden kod ya da şifre isteniyor.",
      neden: "Telefonunuza gelen kodu öğrenen kişi hesabınızı ya da banka uygulamanızı ele geçirebilir.",
      yap: "Kodu kimseye vermeyin; tanıdığınız istese de vermeyin. Banka ve kurumlar sizden kod istemez." },
    uzaktan: { etiket: "İzan: KURMA", baslik: "Bu mesaj telefonunuza erişim sağlayan bir uygulamadan söz ediyor.",
      neden: "Uzaktan erişim ve ekran paylaşma uygulamalarıyla dolandırıcı, telefonunuzdaki banka uygulamasını görüp kullanabilir.",
      yap: "Uygulamayı kurmayın, ekranınızı paylaşmayın. Bankanızı kartınızın arkasındaki numaradan kendiniz arayın." },
    baglanti: { etiket: "İzan: TIKLAMA", baslik: "Bu mesajdaki bağlantı şifrenizi çalmak için hazırlanmış olabilir.",
      neden: "Sahte giriş sayfaları gerçeğine çok benzer; yazdığınız şifre dolandırıcıya gider.",
      yap: "Bağlantıya tıklamayın. Hesabınızı uygulamadan ya da adresi kendiniz yazarak kontrol edin." },
    yatirim: { etiket: "İzan: ÖNCE ARA", baslik: "Bu mesaj kısa sürede yüksek kazanç vaat ediyor.",
      neden: "Çalınan hesaplardan \"ben kazandım, sen de kazan\" paylaşımları yapılıyor.",
      yap: "Para göndermeyin. Paylaşan kişiyi telefonla arayıp hesabının çalınıp çalınmadığını sorun." }
  };
  const KISA_NUMARA = /\b\d{4} ?'? ?(?:e|a|ye|ya|ne|na)\b/;       // "HEMEN yazıp 2222'ye gönderin" türü kurumsal SMS
  function bul(metin) {
    const m = sade(metin); if (m.length < 8) return null;
    const son = (tur, ek) => ({ tur, ...TUR[tur], ...ek });
    if (KOD.test(m) && KOD_ISTEK.test(m) && !KOD_IYI.test(m)) return son("kod");
    if (UZAKTAN.test(m)) return son("uzaktan");
    const b = baglantilar(metin);
    for (const x of b) { const s = sahteAdres(x); if (s) return son("baglanti", s.taklit ? { neden: `Bağlantının adresi "${s.alan}". Bu, gerçek adres olan ${s.gercek} değil. ` + TUR.baglanti.neden } : {}); }
    if (b.length && YEM.test(m)) return son("baglanti");
    if (KISA_NUMARA.test(m) && /\byaz/.test(m)) return null;
    if (m.length <= 500 && YATIRIM.test(m)) return son("yatirim");
    if (IBAN.test(m)) return son("para");
    if (m.length <= 500 && PARA.test(m) && ISTEK.test(m) && (/\biban|\bborc\b|\bodunc/.test(m) || BASKI.test(m))) return son("para");
    return null;
  }
  const ibanVar = (metin) => IBAN.test(sade(metin));
  return { bul, sahteAdres, ibanVar, sade };
})();
if (typeof module !== "undefined") module.exports = IzanTuzak;
