// ios_kurali.js — eklenti/tuzak.js kurallarını iOS Kestirmeler'deki "Eşleşen Metin" işlemine yapıştırılacak tek kurala çevirir.
// Çalıştırma: node telefon/ios_kurali.js   ÇIKTI: telefon/ios_kural.txt
// iOS 27'de "Bildirim" otomasyonu gelen mesajın metnini bu kuraldan geçirir; eşleşirse uyarı gösterir.
const fs = require("fs"), y = require("path"), m = { exports: {} };
const kod = fs.readFileSync(y.join(__dirname, "../eklenti/tuzak.js"), "utf8");
new Function("module", kod.replace("return { bul,", "return { K: { IBAN, PARA, ISTEK, BASKI, KOD, KOD_ISTEK, KOD_IYI, UZAKTAN, YEM, YATIRIM, KISA_NUMARA }, bul,"))(m);
const K = m.exports.K, HARF = { c: "cç", g: "gğ", i: "iıİ", o: "oö", s: "sş", u: "uü", a: "aâ" };
// Özgün kurallar şapkasız/noktasız metinde çalışır; burada her harf Türkçe karşılığıyla genişletilir.
function genislet(s) {
  let o = "", sinif = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === "\\") { o += c + s[++i]; continue; }
    if (c === "[") sinif = true; else if (c === "]") sinif = false;
    o += HARF[c] && !(sinif && (s[i + 1] === "-" || s[i - 1] === "-")) ? (sinif ? HARF[c] : `[${HARF[c]}]`) : c;
  }
  return o.replace(/ (?!\?)/g, "\\s+").replace(/ \?/g, "\\s*");
}
const k = Object.fromEntries(Object.entries(K).map(([a, r]) => [a, genislet(r.source).replace(/\[a-z\]/g, "\\w")]));
const var_ = (a) => `(?=.*(?:${a}))`, yok = (a) => `(?!.*(?:${a}))`;
const kural = "(?is)\\A(?:" + [
  var_(k.KOD) + var_(k.KOD_ISTEK) + yok(k.KOD_IYI), var_(k.UZAKTAN), var_(k.IBAN),
  var_("https?://|www\\.|\\w\\.(?:com|net|org|info|xyz|site|online|top|shop|club|live|link|click|app|ly)\\b") + var_(k.YEM),
  yok(k.KISA_NUMARA) + "(?!.{501})(?:" + var_(k.YATIRIM) + "|" + var_(k.PARA) + var_(k.ISTEK) + var_("\\b[iıİ]ban|\\bbor[cç]\\b|\\b[oö]d[uü]n[cç]|" + k.BASKI) + ")"
].join("|") + ").+";
fs.writeFileSync(y.join(__dirname, "ios_kural.txt"), kural); console.log("Kural:", kural.length, "karakter");
