"""
28_ek_veri_deneyi.py  —  DAHA FAZLA VERİ İŞE YARAR MI?
=====================================================

AMAÇ (bu dosya ne işe yarar?)
  Eğitim verisine iki yeni kaynak ekler ve karar modelinin aynı test setinde
  iyileşip iyileşmediğini ölçer:
    - teyit.org'un FCTR'de bulunmayan yaklaşık 2.700 analizi
    - Doğruluk Payı'nın "Doğru" ve "Kısmen Yanlış" sonuçlu doğrulamaları
      (FCTR'de en az örneği olan "Doğru" sınıfını büyütmek için)

BASİTÇE ANLATIRSAK
  Bir öğrenciye iki kat alıştırma sorusu verip aynı sınava sokmak gibi.
  Sınav soruları (test seti) hiç değişmez; yeni alıştırmaların arasında
  sınav sorusuna benzeyen olursa önceden atılır, yoksa kopya çekmiş oluruz.

NE GİRER? (girdi)
  - veri/egitim.csv, veri/test.csv, veri/fctr.csv
  - Hugging Face: HuntNes/teyit-analizleri (teyit.org analizleri; ilk çalıştırmada indirilir)
  - dogrulukpayi.com (ilk çalıştırmada sayfa sayfa, yavaşça indirilir; ~10 dakika)

NE ÇIKAR? (çıktı)
  - veri/teyit_ek.csv.gz, veri/dogrulukpayi_ek.csv (temizlenmiş ek veriler; Drive'da
    hazır durur, varsa yeniden indirilmez)
  - cikti/ek_veri.json
  - cikti/sekiller/ek_veri.png

NASIL ÇALIŞTIRILIR?
  python kod/28_ek_veri_deneyi.py   (Colab defteri; calistir.py içinde)

AYRINTILAR
  Sızıntıya karşı üç kural:
    1) FCTR'de adresi (URL) bulunan analizler atılır.
    2) FCTR'deki HERHANGİ bir iddiaya anlamca çok benzeyen (kosinüs >= 0,85) ek
       iddialar atılır; böylece test iddiasının kopyası eğitime giremez.
    3) Ek veri YALNIZCA eğitime eklenir. Eşik, eğitimde 5 katlı çapraz doğrulamayla
       seçilir. Test seti eskisiyle aynıdır.
  Etiket eşlemesi FCTR'deki ile aynıdır: Yanlış -> Yanlış, Doğru -> Doğru,
  Karma / Sonuçlandırılamadı / Kısmen Yanlış -> Belirsiz/Karışık.
  Doğruluk Payı metinlerinde hükmü açıkça söyleyen cümleler ("iddia doğru" gibi)
  ve sonucu özetleyebilen ara başlıklar kanıttan çıkarılır; FCTR kanıtlarında da
  bunlar yoktur. Böylece model
  cevabı kanıtın içinden okuyamaz. Ortak adreslerde iki kaynağın etiketleri karşılaştırılır.
  Deney asıl bölmede ve 5 farklı rastgele bölmede tekrarlanır.
"""
import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from ortak import tr_kucuk, arama_metni

V, C = f"{KOK}/veri", f"{KOK}/cikti"
S = ["Yanlış", "Doğru", "Belirsiz/Karışık"]
egitim = pd.read_csv(f"{V}/egitim.csv"); test = pd.read_csv(f"{V}/test.csv")
fctr = pd.concat([egitim, test], ignore_index=True)

# ---------------- 1) Ek veriyi indir ve temizle ----------------
# teyit.org analizlerini indirip FCTR ile çakışanları ve test iddialarına benzeyenleri atıyoruz.
TEYIT = f"{V}/teyit_ek.csv.gz"          # sıkıştırılmış dosya (Drive sınırına sığması için)
if not os.path.exists(TEYIT):
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer
    ham = pd.read_csv(hf_hub_download("HuntNes/teyit-analizleri", "teyit_analizleri.csv", repo_type="dataset"))
    adres = lambda u: re.sub(r"^https?://(www\.)?", "", str(u)).rstrip("/").lower()
    esle = {"Yanlış": "Yanlış", "Doğru": "Doğru", "Karma": "Belirsiz/Karışık", "Sonuçlandırılamadı": "Belirsiz/Karışık"}
    ham["kategori"] = ham["analiz_sonucu"].map(esle)
    ham["ortak"] = ham["link"].map(adres).isin(set(fctr["url"].map(adres)))
    # Ortak adreslerde etiketler tutuyor mu? (eşlemenin doğruluğunu kontrol eder)
    fk = dict(zip(fctr["url"].map(adres), fctr["kategori"]))
    o = ham[ham["ortak"] & ham["kategori"].notna()]
    uyum = round(100 * float((o["link"].map(adres).map(fk) == o["kategori"]).mean()), 1)
    ek = ham[~ham["ortak"] & ham["kategori"].notna()].copy()
    ek["claim"] = ek["başlık"].astype(str).str.strip(); ek["evidence"] = ek["içerik"].astype(str); ek["url"] = ek["link"]
    ek = ek[(ek["claim"].str.len() > 15) & (ek["evidence"].str.len() > 200)].drop_duplicates("claim")
    m = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    kod = lambda s: m.encode(s.map(arama_metni).tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    ek = ek[(kod(ek["claim"]) @ kod(fctr["claim"]).T).max(1) < 0.85]      # FCTR'ye benzeyenleri at
    E = kod(ek["claim"]); B = E @ E.T; np.fill_diagonal(B, 0); tut, atilan = [], set()
    for i in range(len(ek)):                                                # ek verinin kendi kopyalarını at
        if i in atilan: continue
        tut.append(i); atilan.update(np.where(B[i] >= 0.92)[0].tolist())
    ek = ek.iloc[tut][["claim", "evidence", "kategori", "url"]]
    ek.to_csv(TEYIT, index=False)
    json.dump({"etiket_uyumu_ortak_adreslerde": uyum, "ortak_adres_sayisi": int(len(o))}, open(f"{C}/ek_veri_temizlik.json", "w"))
ek = pd.read_csv(TEYIT)
temizlik = json.load(open(f"{C}/ek_veri_temizlik.json")) if os.path.exists(f"{C}/ek_veri_temizlik.json") else {}
print("Ek veri:", len(ek), ek["kategori"].value_counts().to_dict(), temizlik)


# ---------------- 1b) Doğruluk Payı: "Doğru" ve "Kısmen Yanlış" doğrulamaları ----------------
# Sitenin kendi liste servisinden adresleri alıp her sayfayı yavaşça (0,4 sn arayla) okuyoruz.
if not os.path.exists(f"{V}/dogrulukpayi_ek.csv"):
    import requests, html, time
    from sentence_transformers import SentenceTransformer
    oturum = requests.Session(); oturum.headers["User-Agent"] = "Mozilla/5.0 (lise arastirma projesi)"
    DP = "https://www.dogrulukpayi.com"
    temiz = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(s)))).strip()
    liste = []
    for kod_no, sonuc_adi in [("3", "Doğru"), ("2", "Kısmen Yanlış")]:
        sayfa = 0
        while True:
            r = oturum.get(f"{DP}/api/v3/list-contents/verification/50/{sayfa}", params={"filter-order": "desc", "filter-result": kod_no}, timeout=30).json()
            sonuc_listesi = r.get("results") if isinstance(r.get("results"), list) else []
            liste += [(x["slug"], sonuc_adi) for x in sonuc_listesi]
            if not sonuc_listesi or not r.get("nextPage"): break
            sayfa += 1; time.sleep(0.4)
    HUKUM = re.compile(r"iddia\w*\s+(tamamen\s+|kısmen\s+)?(doğru|yanlış)\b|(doğru|yanlış)\s+olduğu\s+(anlaşıl|görül|tespit)", re.I)
    cumleler = lambda t: re.split(r"(?<=[.!?])\s+", t)
    def blok_metni(b):
        d, t = b.get("data", {}), b.get("type")
        if t in ("paragraph", "quote"): return temiz(d.get("text", ""))   # ara başlıklar sonucu ele verebileceği için alınmaz
        if t == "list": return " ".join(temiz(x if isinstance(x, str) else x.get("content", "")) for x in d.get("items", []))
        return ""
    kayit = []
    for slug, sonuc_adi in liste:
        try:
            h = oturum.get(f"{DP}/dogruluk-kontrolu/{slug}", timeout=30).text
            c = json.loads(re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', h, re.S).group(1))["props"]["pageProps"]["content"]
            B = c["contentBlocks"]["blocks"]; bas = [b for b in B if b.get("type") == "verificationHead"]
            iddia = temiz(bas[0]["data"].get("claim", "")) if bas else ""
            metin = " ".join(x for x in (blok_metni(b) for b in B) if x)
            if len(iddia) < 15:                       # eski yazılarda iddia ilk cümlelerdedir
                cs = cumleler(metin); k = next((i for i, s in enumerate(cs[:4]) if "iddia edil" in s), None)
                if k is None: continue
                iddia, metin = " ".join(cs[:k + 1]), " ".join(cs[k + 1:])
            metin = " ".join(s for s in cumleler(metin) if not HUKUM.search(s) and s.strip() != temiz(c.get("result", "")))
            kayit.append({"claim": iddia, "evidence": metin, "url": f"{DP}/dogruluk-kontrolu/{slug}",
                          "kategori": "Doğru" if sonuc_adi == "Doğru" else "Belirsiz/Karışık"})
        except Exception as e:
            print("atlandı:", slug, e)
        time.sleep(0.4)
    dp = pd.DataFrame(kayit)
    adres = lambda u: re.sub(r"^https?://(www\.)?", "", str(u)).rstrip("/").lower()
    dp = dp[~dp["url"].map(adres).isin(set(fctr["url"].map(adres)))]
    dp = dp[(dp["claim"].str.len() > 15) & (dp["evidence"].str.len() > 200)].drop_duplicates("claim")
    m = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    kod = lambda s: m.encode(s.map(arama_metni).tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    teyit = pd.read_csv(TEYIT)
    dp = dp[(kod(dp["claim"]) @ kod(pd.concat([fctr["claim"], teyit["claim"]])).T).max(1) < 0.85]   # FCTR'ye ve teyit ek verisine benzeyenleri at
    dp.to_csv(f"{V}/dogrulukpayi_ek.csv", index=False)
dp = pd.read_csv(f"{V}/dogrulukpayi_ek.csv")
print("Doğruluk Payı ek veri:", len(dp), dp["kategori"].value_counts().to_dict())

# ---------------- 2) Model ve ölçüler ----------------
# Karar modeli İzan'dakiyle aynıdır: iddia + kanıt metni, TF-IDF + lojistik regresyon.
metin = lambda d: d["claim"] + " " + d["evidence"].astype(str)
def egit(tr):
    v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=tr_kucuk)
    m = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(v.fit_transform(metin(tr)), tr["kategori"])
    return lambda d: m.predict_proba(v.transform(metin(d)))[:, [list(m.classes_).index(s) for s in S]]
def karar(P, e): return np.where(P[:, 0] >= e, "Yanlış", np.array(S[1:])[P[:, 1:].argmax(1)])
def olc(y, t):
    y = np.asarray(y)
    return {"macroF1": float(f1_score(y, t, average="macro")),
            "yanlis_yakalama": 100 * float(np.mean(t[y == "Yanlış"] == "Yanlış")),
            "yanlis_alarm": 100 * float(np.mean(t[y == "Doğru"] == "Yanlış"))}
ESIK = np.round(np.arange(0.30, 0.96, 0.01), 2)

def deney(tr, te, ekd):
    """Eşiği eğitimde (kat dışı) seç, sonra testte eşiksiz ve eşikli sonuçları ölç."""
    tr = tr.reset_index(drop=True); oof = np.zeros((len(tr), 3))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(tr, tr["kategori"]):
        oof[b] = egit(tr.iloc[a] if ekd is None else pd.concat([tr.iloc[a], ekd]))(tr.iloc[b])
    ay = [(e, olc(tr["kategori"], karar(oof, e))) for e in ESIK]
    uygun = [r for r in ay if r[1]["yanlis_alarm"] <= 30] or ay
    e = max(uygun, key=lambda r: r[1]["yanlis_yakalama"])[0]
    P = egit(tr if ekd is None else pd.concat([tr, ekd]))(te)
    return {"esik": float(e), "esiksiz": olc(te["kategori"], np.array(S)[P.argmax(1)]), "esikli": olc(te["kategori"], karar(P, e))}

# ---------------- 3) Asıl bölme + 5 rastgele bölme ----------------
bolmeler = [("asil", egitim, test)] + [(f"bolme_{s}", *train_test_split(fctr, test_size=0.2, stratify=fctr["kategori"], random_state=s)) for s in range(1, 6)]
sonuc = {"ek_veri_sayisi": int(len(ek)), "ek_veri_siniflar": ek["kategori"].value_counts().to_dict(),
         "dp_sayisi": int(len(dp)), "dp_siniflar": dp["kategori"].value_counts().to_dict(), **temizlik}
VARYANT = [("yalniz_fctr", None), ("fctr_arti_ek", ek), ("fctr_arti_dp", dp), ("fctr_arti_ek_dp", pd.concat([ek, dp]))]
for ad, ekd in VARYANT:
    R = {b: deney(tr, te, ekd) for b, tr, te in bolmeler}
    ozet = {}
    for tur in ["esiksiz", "esikli"]:
        for k in ["macroF1", "yanlis_yakalama", "yanlis_alarm"]:
            x = [R[b][tur][k] for b in R if b != "asil"]
            ozet[f"{tur}_{k}"] = {"asil": round(R["asil"][tur][k], 3), "ort": round(float(np.mean(x)), 3), "sd": round(float(np.std(x)), 3)}
    sonuc[ad] = {"ozet": ozet, "bolmeler": R}
    print(ad, json.dumps(ozet, ensure_ascii=False))
# Her bölmede, tüm ek verili model yalnızca FCTR'li modelden iyi mi? (eşleştirilmiş karşılaştırma)
for k in ["esiksiz_macroF1", "esikli_macroF1"]:
    tur, olcu = k.split("_", 1)
    sonuc[f"tum_ek_daha_iyi_bolme_{k}"] = int(sum(sonuc["fctr_arti_ek_dp"]["bolmeler"][b][tur][olcu] > sonuc["yalniz_fctr"]["bolmeler"][b][tur][olcu]
                                                  for b in sonuc["yalniz_fctr"]["bolmeler"] if b != "asil"))
json.dump(sonuc, open(f"{C}/ek_veri.json", "w"), ensure_ascii=False, indent=2)

# ---------------- 4) Şekil ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
renk = {"yalniz_fctr": "#80868b", "fctr_arti_ek": "#8fbcef", "fctr_arti_dp": "#e8a33d", "fctr_arti_ek_dp": "#257de0"}
etiket = {"yalniz_fctr": f"Yalnızca FCTR ({len(egitim)})", "fctr_arti_ek": f"+ teyit.org (+{len(ek)})",
          "fctr_arti_dp": f"+ Doğruluk Payı (+{len(dp)})", "fctr_arti_ek_dp": f"+ ikisi birlikte (+{len(ek) + len(dp)})"}
SIRA_V = ["yalniz_fctr", "fctr_arti_ek", "fctr_arti_dp", "fctr_arti_ek_dp"]; G = 0.2
for a, (k, baslik) in zip(ax, [("macroF1", "Makro F1 (yüksek iyi)"), ("yanlis_yakalama", "Yanlış iddiaları yakalama, % (yüksek iyi)"),
                               ("yanlis_alarm", "Doğru iddiaya yanlış alarm, % (düşük iyi)")]):
    for j, tur in enumerate(["esiksiz", "esikli"]):
        for i, ad in enumerate(SIRA_V):
            o = sonuc[ad]["ozet"][f"{tur}_{k}"]; x = j + (i - 1.5) * G
            a.bar(x, o["ort"], G * 0.92, yerr=o["sd"], color=renk[ad], label=etiket[ad] if (j == 0 and k == "macroF1") else None,
                  error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#444"})
            yazi = f"{o['ort']:.2f}" if k == "macroF1" else f"{o['ort']:.0f}"
            a.text(x, o["ort"] + o["sd"] + (0.01 if k == "macroF1" else 1), yazi.replace(".", ","), ha="center", fontsize=7.5)
    a.set_xticks([0, 1]); a.set_xticklabels(["Eşiksiz", "Eğitimde seçilen eşikle"]); a.set_title(baslik, fontsize=10)
    if k == "macroF1": a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.text(0.5, -0.03, "Aynı test setleri; 5 rastgele bölmenin ortalaması (hata çubukları: bölmeler arası standart sapma). Ek veri yalnızca eğitime eklendi.",
         ha="center", fontsize=8.5, color="#444")
plt.tight_layout(); os.makedirs(f"{C}/sekiller", exist_ok=True)
plt.savefig(f"{C}/sekiller/ek_veri.png", dpi=300, bbox_inches="tight"); print("sekil kaydedildi")
