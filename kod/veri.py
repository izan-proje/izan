"""
veri.py — ADIM 1: BÜTÜN VERİYİ BİR KEZ İNDİR VE HAZIRLA
=======================================================

AMAÇ
  Projenin kullandığı bütün veriyi indirir, temizler ve veri/ klasörüne
  kaydeder. Bir dosya zaten varsa yeniden indirilmez; bu yüzden Colab'da
  ikinci çalıştırmadan itibaren internete hiç çıkılmaz.

BASİTÇE ANLATIRSAK
  Yemekten önce bütün malzemeyi bir kez alıp dolaba koyuyoruz. Sonraki
  adımlar markete gitmez, dolaptan alır.

NE GİRER? (yalnızca ilk çalıştırmada, internetten)
  - FCTR: 3238 Türkçe doğrulanmış iddia (github.com/firatcekinel/FCTR)
  - Resmî dezenformasyon bültenleri (Hugging Face: iletisim/dezenformasyon-bultenleri)
  - teyit.org analizleri (Hugging Face: HuntNes/teyit-analizleri)
  - Doğruluk Payı'nın "Doğru" ve "Kısmen Yanlış" doğrulamaları (dogrulukpayi.com, yavaşça)

NE ÇIKAR? (veri/ klasörü)
  - fctr.csv (ham), fctr_temiz.csv, egitim.csv (2590), test.csv (648)
  - bultenler.parquet (ham), bulten_test.csv (2510 yanlış iddia: dış test)
  - arsiv.csv (4362 iddia) ve arsiv_vektorleri.npy (her iddianın anlam vektörü)
  - teyit_ek.csv.gz ve dogrulukpayi_ek.csv (eğitime eklenebilecek ek veriler)
  - cikti/sonuclar/veri.json ve cikti/sekiller/veri_sinif_yil.png

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py veri

SIZINTIYA KARŞI ÖNLEMLER
  - Eğitim/test bölmesi bir kez yapılır (tohum 42) ve hiç değişmez.
  - Ek veride FCTR'de adresi bulunan ya da FCTR'deki herhangi bir iddiaya
    anlamca çok benzeyen (kosinüs ≥ 0,85) kayıtlar atılır.
  - Doğruluk Payı metinlerinden hükmü açıkça söyleyen cümleler ve ara
    başlıklar çıkarılır; FCTR kanıtlarında da bunlar yoktur.
"""
import os, re, json, time, html
import numpy as np, pandas as pd
from ortak import (VERI, ETIKET, AFET, SINIF_RENK, YAZI, arama_metni, anlam_vektoru, json_yaz,
                   sekil_hazirla, sekil_kaydet, TOHUM)

bilgi = {}

def indir(url, hedef):
    """Dosya yoksa indirir."""
    if not os.path.exists(hedef):
        import urllib.request
        print("İndiriliyor:", url); urllib.request.urlretrieve(url, hedef)
    return hedef

def hf_veri(depo, dosya, hedef):
    """Hugging Face'ten veri dosyası; yoksa bir kez indirir ve veri/ klasörüne kopyalar."""
    if not os.path.exists(hedef):
        import shutil
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(depo, dosya, repo_type="dataset"), hedef)
    return hedef

# Drive'a sıkıştırılmış yüklenen dosyalar (ör. egitim.csv.gz) ilk çalıştırmada bir kez açılır.
import gzip, shutil, glob
for gz in glob.glob(f"{VERI}/*.csv.gz"):
    if gz.endswith("teyit_ek.csv.gz"): continue        # bu dosya sıkıştırılmış hâliyle okunur
    if not os.path.exists(gz[:-3]):
        with gzip.open(gz, "rb") as a, open(gz[:-3], "wb") as b: shutil.copyfileobj(a, b)

adres = lambda u: re.sub(r"^https?://(www\.)?", "", str(u)).rstrip("/").lower()

# ---------------- 1) FCTR: temizle, 3 sınıfa indirge, bir kez böl ----------------
ham = pd.read_csv(indir("https://raw.githubusercontent.com/firatcekinel/FCTR/main/data/fctr.csv", f"{VERI}/fctr.csv"), sep="\t")
fctr = ham.dropna(subset=["claim", "label"]).copy()
fctr["claim"] = fctr["claim"].astype(str).str.strip()
fctr = fctr[fctr["claim"].str.len() > 5].copy()
fctr["kategori"] = fctr["label"].map(ETIKET).fillna("Belirsiz/Karışık")
fctr["tarih"] = pd.to_datetime(fctr["date"], dayfirst=True, errors="coerce")
fctr["afet"] = fctr["claim"].str.contains(AFET, case=False) | fctr["summary"].astype(str).str.contains(AFET, case=False)
if not os.path.exists(f"{VERI}/egitim.csv"):
    from sklearn.model_selection import train_test_split
    egitim, test = train_test_split(fctr.drop(columns=["tarih", "afet"]), test_size=0.2, random_state=TOHUM, stratify=fctr["kategori"])
    egitim.to_csv(f"{VERI}/egitim.csv", index=False); test.to_csv(f"{VERI}/test.csv", index=False)
fctr.to_csv(f"{VERI}/fctr_temiz.csv", index=False)
egitim, test = pd.read_csv(f"{VERI}/egitim.csv"), pd.read_csv(f"{VERI}/test.csv")
bilgi["fctr"] = {"n": len(fctr), "sinif": fctr["kategori"].value_counts().to_dict(), "egitim_n": len(egitim), "test_n": len(test),
                 "test_sinif": test["kategori"].value_counts().to_dict()}
print("FCTR:", bilgi["fctr"])

# ---------------- 2) Resmî bültenler: dış test kümesi ----------------
bulten = pd.read_parquet(hf_veri("iletisim/dezenformasyon-bultenleri", "data/train-00000-of-00001.parquet", f"{VERI}/bultenler.parquet"))
dis = bulten[bulten["claim"].str.len().between(40, 800)].copy()          # çok bozuk/birleşmiş kayıtları dışarıda bırak
dis = pd.DataFrame({"claim": dis["claim"], "evidence": dis["fact_check"], "kategori": "Yanlış",
                    "afet": dis["claim"].str.contains(AFET, case=False)})
dis.to_csv(f"{VERI}/bulten_test.csv", index=False)
bilgi["bulten_test"] = {"n": len(dis), "afet_n": int(dis["afet"].sum())}

# ---------------- 3) İzan'ın arşivi: FCTR + bültenlerden ayıklanan iddialar ----------------
if not os.path.exists(f"{VERI}/arsiv.csv"):
    temizle = lambda s: " ".join(str(s).replace("˿", " ").split())
    BASLIK = re.compile(r'[“”"]([^“”"]{10,200})[“”"]\s*(?:İddias|iddias)')
    satir = []
    for _, r in bulten.iterrows():
        metin = temizle(r["claim"]); b = list(BASLIK.finditer(metin)); buyuk = [x for x in b if "İddias" in x.group(0)]
        if not b or len(buyuk) > 4:          # başlık yok ya da içindekiler sayfası gibi uzun liste
            continue
        son = buyuk[-1] if buyuk else b[-1]
        kanit = re.sub(r"\s*\d{1,4}\s?—\s*", " ", metin[son.start():] + " " + temizle(r["fact_check"]))   # PDF sayfa numaraları
        satir.append({"claim": son.group(1).strip() + " iddiası", "evidence": kanit, "etiket": "Yanlış",
                      "kaynak": "Resmi bülten", "tarih": f"Bülten {r['bulletin_number']}"})
    b = pd.DataFrame(satir).drop_duplicates(subset="claim"); b = b[b["evidence"].str.len() > 80]
    f = pd.DataFrame({"claim": fctr["claim"], "evidence": fctr["evidence"].astype(str), "etiket": fctr["kategori"],
                      "tarih": fctr["date"], "kaynak": "FCTR"})
    arsiv = pd.concat([f, b], ignore_index=True)
    arsiv.to_csv(f"{VERI}/arsiv.csv", index=False)
arsiv = pd.read_csv(f"{VERI}/arsiv.csv")
if not os.path.exists(f"{VERI}/arsiv_vektorleri.npy"):
    np.save(f"{VERI}/arsiv_vektorleri.npy", anlam_vektoru(arsiv["claim"].map(arama_metni)).astype(np.float32))
bilgi["arsiv"] = arsiv["kaynak"].value_counts().to_dict()

# ---------------- 4) Ek veri: teyit.org ve Doğruluk Payı ----------------
# Bu veriler YALNIZCA sağlamlık deneyinde ("daha fazla veri işe yarar mı?") eğitime eklenir.
def benzerleri_at(ek, karsi, esik=0.85):
    """FCTR'deki (ya da verilen) herhangi bir iddiaya anlamca çok benzeyen ek kayıtları atar."""
    ek = ek[(ek["claim"].str.len() > 15) & (ek["evidence"].str.len() > 200)].drop_duplicates("claim")
    return ek[(anlam_vektoru(ek["claim"].map(arama_metni)) @ anlam_vektoru(karsi.map(arama_metni)).T).max(1) < esik]

if not os.path.exists(f"{VERI}/teyit_ek.csv.gz"):
    t = pd.read_csv(hf_veri("HuntNes/teyit-analizleri", "teyit_analizleri.csv", f"{VERI}/teyit_analizleri_ham.csv"))
    esle = {"Yanlış": "Yanlış", "Doğru": "Doğru", "Karma": "Belirsiz/Karışık", "Sonuçlandırılamadı": "Belirsiz/Karışık"}
    t["kategori"] = t["analiz_sonucu"].map(esle)
    ortak_adres = t["link"].map(adres).isin(set(fctr["url"].map(adres)))
    fk = dict(zip(fctr["url"].map(adres), fctr["kategori"])); o = t[ortak_adres & t["kategori"].notna()]
    bilgi["teyit_etiket_uyumu"] = {"ortak_adres": int(len(o)), "uyum_%": round(100 * float((o["link"].map(adres).map(fk) == o["kategori"]).mean()), 1)}
    ek = t[~ortak_adres & t["kategori"].notna()].assign(claim=lambda d: d["başlık"].astype(str).str.strip(),
                                                          evidence=lambda d: d["içerik"].astype(str), url=lambda d: d["link"])
    ek = benzerleri_at(ek[["claim", "evidence", "kategori", "url"]], fctr["claim"])
    E = anlam_vektoru(ek["claim"].map(arama_metni)); B = E @ E.T; np.fill_diagonal(B, 0); tut, atilan = [], set()
    for i in range(len(ek)):                                     # ek verinin kendi içindeki kopyalarını at
        if i in atilan: continue
        tut.append(i); atilan.update(np.where(B[i] >= 0.92)[0].tolist())
    ek.iloc[tut].to_csv(f"{VERI}/teyit_ek.csv.gz", index=False)
    json.dump(bilgi["teyit_etiket_uyumu"], open(f"{VERI}/teyit_etiket_uyumu.json", "w"))

if not os.path.exists(f"{VERI}/dogrulukpayi_ek.csv"):
    import requests
    oturum = requests.Session(); oturum.headers["User-Agent"] = "Mozilla/5.0 (lise arastirma projesi)"
    DP = "https://www.dogrulukpayi.com"
    temiz = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(s)))).strip()
    HUKUM = re.compile(r"iddia\w*\s+(tamamen\s+|kısmen\s+)?(doğru|yanlış)\b|(doğru|yanlış)\s+olduğu\s+(anlaşıl|görül|tespit)", re.I)
    cumleler = lambda t: re.split(r"(?<=[.!?])\s+", t)
    liste = []
    for kod_no, sonuc_adi in [("3", "Doğru"), ("2", "Kısmen Yanlış")]:   # sitenin kendi liste servisi
        sayfa = 0
        while True:
            r = oturum.get(f"{DP}/api/v3/list-contents/verification/50/{sayfa}",
                           params={"filter-order": "desc", "filter-result": kod_no}, timeout=30).json()
            sl = r.get("results") if isinstance(r.get("results"), list) else []
            liste += [(x["slug"], sonuc_adi) for x in sl]
            if not sl or not r.get("nextPage"): break
            sayfa += 1; time.sleep(0.4)
    kayit = []
    for slug, sonuc_adi in liste:                                       # her yazıyı 0,4 sn arayla oku
        try:
            h = oturum.get(f"{DP}/dogruluk-kontrolu/{slug}", timeout=30).text
            c = json.loads(re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', h, re.S).group(1))["props"]["pageProps"]["content"]
            B = c["contentBlocks"]["blocks"]; bas = [b for b in B if b.get("type") == "verificationHead"]
            iddia = temiz(bas[0]["data"].get("claim", "")) if bas else ""
            # Yalnızca paragraflar; ara başlıklar sonucu ele verebileceği için alınmaz.
            metin = " ".join(temiz(b["data"].get("text", "")) for b in B if b.get("type") in ("paragraph", "quote"))
            if len(iddia) < 15:                                         # eski yazılarda iddia ilk cümlelerdedir
                cs = cumleler(metin); k = next((i for i, s in enumerate(cs[:4]) if "iddia edil" in s), None)
                if k is None: continue
                iddia, metin = " ".join(cs[:k + 1]), " ".join(cs[k + 1:])
            metin = " ".join(s for s in cumleler(metin) if not HUKUM.search(s) and s.strip() != temiz(c.get("result", "")))
            kayit.append({"claim": iddia, "evidence": metin, "url": f"{DP}/dogruluk-kontrolu/{slug}",
                          "kategori": "Doğru" if sonuc_adi == "Doğru" else "Belirsiz/Karışık"})
        except Exception as e:
            print("atlandı:", slug, type(e).__name__)
        time.sleep(0.4)
    dp = pd.DataFrame(kayit); dp = dp[~dp["url"].map(adres).isin(set(fctr["url"].map(adres)))]
    teyit = pd.read_csv(f"{VERI}/teyit_ek.csv.gz")
    benzerleri_at(dp, pd.concat([fctr["claim"], teyit["claim"]])).to_csv(f"{VERI}/dogrulukpayi_ek.csv", index=False)

teyit, dp = pd.read_csv(f"{VERI}/teyit_ek.csv.gz"), pd.read_csv(f"{VERI}/dogrulukpayi_ek.csv")
bilgi["teyit_ek"] = {"n": len(teyit), "sinif": teyit["kategori"].value_counts().to_dict()}
bilgi["dogrulukpayi_ek"] = {"n": len(dp), "sinif": dp["kategori"].value_counts().to_dict()}
if os.path.exists(f"{VERI}/teyit_etiket_uyumu.json"):
    bilgi["teyit_etiket_uyumu"] = json.load(open(f"{VERI}/teyit_etiket_uyumu.json"))
json_yaz("veri", bilgi)

# ---------------- 5) Şekil: yıllara göre iddialar ve sınıfları ----------------
plt = sekil_hazirla()
tab = pd.crosstab(fctr["tarih"].dt.year, fctr["kategori"])[["Yanlış", "Belirsiz/Karışık", "Doğru"]]
fig, ax = plt.subplots(figsize=(7, 3.4)); alt = np.zeros(len(tab))
for s in tab.columns:
    ax.bar(tab.index.astype(int).astype(str), tab[s], bottom=alt, color=SINIF_RENK[s], label=s, width=0.6, edgecolor="white", linewidth=1.5)
    alt += tab[s].values
for x, t in zip(tab.index.astype(int).astype(str), alt): ax.text(x, t, str(int(t)), ha="center", va="bottom", fontsize=8.5)
ax.set_ylabel("İddia sayısı"); ax.legend(frameon=False, ncol=3, loc="upper left"); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title("FCTR: yıllara göre doğrulanan iddialar ve sınıfları")
sekil_kaydet(fig, "veri_sinif_yil")
