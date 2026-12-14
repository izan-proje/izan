"""
28_ek_veri_deneyi.py  —  DAHA FAZLA VERİ İŞE YARAR MI?
=====================================================

AMAÇ (bu dosya ne işe yarar?)
  Eğitim verisine teyit.org'un FCTR'de bulunmayan 2.700 civarı analizini
  ekler ve karar modelinin aynı test setinde iyileşip iyileşmediğini ölçer.

BASİTÇE ANLATIRSAK
  Bir öğrenciye iki kat alıştırma sorusu verip aynı sınava sokmak gibi.
  Sınav soruları (test seti) hiç değişmez; yeni alıştırmaların arasında
  sınav sorusuna benzeyen olursa önceden atılır, yoksa kopya çekmiş oluruz.

NE GİRER? (girdi)
  - veri/egitim.csv, veri/test.csv, veri/fctr.csv
  - Hugging Face: HuntNes/teyit-analizleri (teyit.org analizleri; ilk çalıştırmada indirilir)

NE ÇIKAR? (çıktı)
  - veri/teyit_ek.csv (temizlenmiş ek veri)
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
  Etiket eşlemesi: Yanlış -> Yanlış, Doğru -> Doğru, Karma / Sonuçlandırılamadı ->
  Belirsiz/Karışık. Ortak adreslerde iki kaynağın etiketleri karşılaştırılır.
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
if not os.path.exists(f"{V}/teyit_ek.csv"):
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
    ek.to_csv(f"{V}/teyit_ek.csv", index=False)
    json.dump({"etiket_uyumu_ortak_adreslerde": uyum, "ortak_adres_sayisi": int(len(o))}, open(f"{C}/ek_veri_temizlik.json", "w"))
ek = pd.read_csv(f"{V}/teyit_ek.csv")
temizlik = json.load(open(f"{C}/ek_veri_temizlik.json")) if os.path.exists(f"{C}/ek_veri_temizlik.json") else {}
print("Ek veri:", len(ek), ek["kategori"].value_counts().to_dict(), temizlik)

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
sonuc = {"ek_veri_sayisi": int(len(ek)), "ek_veri_siniflar": ek["kategori"].value_counts().to_dict(), **temizlik}
for ad, ekd in [("yalniz_fctr", None), ("fctr_arti_ek", ek)]:
    R = {b: deney(tr, te, ekd) for b, tr, te in bolmeler}
    ozet = {}
    for tur in ["esiksiz", "esikli"]:
        for k in ["macroF1", "yanlis_yakalama", "yanlis_alarm"]:
            x = [R[b][tur][k] for b in R if b != "asil"]
            ozet[f"{tur}_{k}"] = {"asil": round(R["asil"][tur][k], 3), "ort": round(float(np.mean(x)), 3), "sd": round(float(np.std(x)), 3)}
    sonuc[ad] = {"ozet": ozet, "bolmeler": R}
    print(ad, json.dumps(ozet, ensure_ascii=False))
json.dump(sonuc, open(f"{C}/ek_veri.json", "w"), ensure_ascii=False, indent=2)

# ---------------- 4) Şekil ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
renk = {"yalniz_fctr": "#80868b", "fctr_arti_ek": "#257de0"}
etiket = {"yalniz_fctr": f"Yalnızca FCTR ({len(egitim)} eğitim)", "fctr_arti_ek": f"FCTR + teyit.org ek veri (+{len(ek)})"}
for a, (k, baslik) in zip(ax, [("macroF1", "Makro F1 (yüksek iyi)"), ("yanlis_yakalama", "Yanlış iddiaları yakalama, % (yüksek iyi)"),
                               ("yanlis_alarm", "Doğru iddiaya yanlış alarm, % (düşük iyi)")]):
    for j, tur in enumerate(["esiksiz", "esikli"]):
        for i, ad in enumerate(["yalniz_fctr", "fctr_arti_ek"]):
            o = sonuc[ad]["ozet"][f"{tur}_{k}"]; x = j + (i - 0.5) * 0.36
            a.bar(x, o["ort"], 0.34, yerr=o["sd"], color=renk[ad], label=etiket[ad] if (j == 0 and k == "macroF1") else None,
                  error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#444"})
            yazi = f"{o['ort']:.2f}" if k == "macroF1" else f"{o['ort']:.0f}"
            a.text(x, o["ort"] + o["sd"] + (0.01 if k == "macroF1" else 1), yazi.replace(".", ","), ha="center", fontsize=8.5)
    a.set_xticks([0, 1]); a.set_xticklabels(["Eşiksiz", "Eğitimde seçilen eşikle"]); a.set_title(baslik, fontsize=10)
fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.text(0.5, -0.03, "Aynı test setleri; 5 rastgele bölmenin ortalaması (hata çubukları: bölmeler arası standart sapma). Ek veri yalnızca eğitime eklendi.",
         ha="center", fontsize=8.5, color="#444")
plt.tight_layout(); os.makedirs(f"{C}/sekiller", exist_ok=True)
plt.savefig(f"{C}/sekiller/ek_veri.png", dpi=300, bbox_inches="tight"); print("sekil kaydedildi")
