"""
11_guclendirme.py  -  PROJEYI GUCLENDIREN UC EK ANALIZ
======================================================
A) KISAYOLU KAPATMAK: Deney 1 kara kutunun platform adini ezberledigini
   gosterdi. Peki bunu duzeltebilir miyiz? Iki yol deniyoruz:
   - Maskeleme: egitimde ve testte platform adlarini "PLATFORM" ile
     degistirmek (model platform adini hic goremez).
   - Karsi-olgusal veri cogaltma: egitimdeki her platformlu iddianin,
     platform adi degistirilmis kopyalarini AYNI etiketle egitime eklemek.
     Model boylece "platform adi karari degistirmez" dersini verilerden
     ogrenir. Sonra Deney 1'deki testi yeniden yapariz.
B) ANLAM TABANLI GEREKCE OLCUTU: Deney 2'de kelime ortusmesi kullandik;
   ayni anlami farkli kelimelerle anlatan cumleler dusuk puan alabilirdi.
   Burada cumleleri cok dilli dil modeliyle anlam vektorlerine cevirip
   uzman ozetiyle kosinus benzerligini olcuyoruz.
C) GUVEN ARALIKLARI: Bulgularin rastlanti olmadigini gostermek icin
   onyukleme (bootstrap, 2000 tekrar) ile %95 guven araliklari hesaplariz.
"""
import sys, os, re, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy.stats import wilcoxon
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1

random.seed(42); rng = np.random.default_rng(42)
egitim = pd.read_csv(f"{KOK}/veri/egitim.csv"); test = pd.read_csv(f"{KOK}/veri/test.csv")
PLATFORMLAR = ["Twitter", "Instagram", "Facebook", "TikTok", "YouTube", "WhatsApp", "Telegram"]
desen = re.compile(r"\b(" + "|".join(PLATFORMLAR) + r")", re.IGNORECASE)
sonuc = {}

def kur(metinler, y):
    v = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=tr_kucuk)
    m = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(v.fit_transform(metinler), y)
    return v, m

def platform_testi(v, m, onisle=lambda s: s):
    """Deney 1'in aynisi: platform adi degisince ve rastgele kelime degisince karar ne siklikla degisiyor."""
    o = test[test["claim"].str.contains(desen)]
    sozluk = [k for k in v.get_feature_names_out() if " " not in k and len(k) > 3 and not desen.search(k)]
    tahmin = lambda xs: m.predict(v.transform([onisle(x) for x in xs]))
    pl, rs = [], []                      # her iddia icin degisen deneme sayisi / 6
    for metin in o["claim"]:
        asil = tahmin([metin])[0]
        bul = desen.search(metin).group(1)
        yeni = [desen.sub(p, metin) for p in PLATFORMLAR if p.lower() != bul.lower()]
        pl.append(np.mean(tahmin(yeni) != asil))
        kel = [k for k in re.findall(r"\w+", metin) if len(k) > 3 and not desen.search(k)]
        yeni = [re.sub(r"\b" + re.escape(random.choice(kel)) + r"\b", random.choice(sozluk), metin, count=1) for _ in range(6)]
        rs.append(np.mean(tahmin(yeni) != asil))
    return np.array(pl), np.array(rs)

def ga(x, fonk=np.mean, n=2000):
    """Onyukleme ile %95 guven araligi."""
    b = [fonk(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]

# ---------------- A) Kisayolu kapatmak ----------------
from huggingface_hub import hf_hub_download
dmm = pd.read_parquet(hf_hub_download("iletisim/dezenformasyon-bultenleri", "data/train-00000-of-00001.parquet", repo_type="dataset"))
dmm = dmm[dmm["claim"].str.len().between(40, 800)]
maske = lambda s: desen.sub("PLATFORM", str(s))

v0, m0 = kur(egitim["claim"], egitim["kategori"])                       # Deney 1'deki kara kutu
v1, m1 = kur(egitim["claim"].map(maske), egitim["kategori"])            # maskeleme
cog = [egitim]
for p in PLATFORMLAR:                                                    # karsi-olgusal veri cogaltma
    k = egitim[egitim["claim"].str.contains(desen)].copy()
    k["claim"] = k["claim"].map(lambda s: desen.sub(p, s)); cog.append(k)
cog = pd.concat(cog).drop_duplicates(subset=["claim"])
v2, m2 = kur(cog["claim"], cog["kategori"])

A = {}
for ad, v, m, on in [("kara_kutu", v0, m0, lambda s: s), ("maskeleme", v1, m1, maske), ("veri_cogaltma", v2, m2, lambda s: s)]:
    pl, rs = platform_testi(v, m, on)
    A[ad] = {"test_macroF1": round(f1_score(test["kategori"], m.predict(v.transform(test["claim"].map(on))), average="macro"), 3),
             "platform_degisim_orani": round(100 * pl.mean(), 1), "platform_ga95": [round(100 * x, 1) for x in ga(pl)],
             "rastgele_degisim_orani": round(100 * rs.mean(), 1), "rastgele_ga95": [round(100 * x, 1) for x in ga(rs)],
             "dis_test_yanlis_yakalama": round(100 * float(np.mean(m.predict(v.transform(dmm["claim"].map(on))) == "Yanlış")), 1)}
    print(f"A [{ad}]", A[ad])
sonuc["A_kisayol_kapatma"] = A

# ---------------- B) Anlam tabanli gerekce olcutu ----------------
from sentence_transformers import SentenceTransformer
dil = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
from izan_cekirdek import Izan
iz = Izan(f"{KOK}/cikti")
k = joblib.load(f"{KOK}/cikti/karar_modeli.joblib"); km, kv = k["model"], k["vek"]
satirlar = []
for _, r in test.iterrows():
    cs = cumlelere_bol(r["evidence"])
    if len(cs) < 3: continue
    karar = km.predict(kv.transform([r["claim"] + " " + str(r["evidence"])]))[0]
    std = int(np.argmax(kv.transform(cs) @ km.coef_[list(km.classes_).index(karar)]))
    _, izn = iz.gerekce_sec(r["claim"], r["evidence"])
    satirlar.append((cs, std, izn, str(r["summary"]), r["claim"]))
ozet_v = dil.encode([s[3] for s in satirlar], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
B = {"izan": [], "standart_xai": [], "ilk": [], "son": [], "rastgele": [], "ust_sinir": []}
tum = [c for s in satirlar for c in s[0]]
tum_v = dil.encode(tum, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
i0 = 0
for (cs, std, izn, _, _), ov in zip(satirlar, ozet_v):
    b = tum_v[i0:i0 + len(cs)] @ ov; i0 += len(cs)
    B["izan"].append(b[izn]); B["standart_xai"].append(b[std]); B["ilk"].append(b[0]); B["son"].append(b[-1])
    B["rastgele"].append(b.mean()); B["ust_sinir"].append(b.max())
B = {k2: np.array(v_) for k2, v_ in B.items()}
fark = B["izan"] - B["standart_xai"]
sonuc["B_anlamsal_olcut"] = {"n": len(satirlar), "ortalama_kosinus": {k2: round(float(v_.mean()), 3) for k2, v_ in B.items()},
                             "izan_eksi_standart": round(float(fark.mean()), 3), "izan_eksi_standart_ga95": ga(fark),
                             "p_izan_vs_standart": float(wilcoxon(B["izan"], B["standart_xai"]).pvalue),
                             "p_izan_vs_rastgele": float(wilcoxon(B["izan"], B["rastgele"]).pvalue),
                             "p_izan_vs_ilk": float(wilcoxon(B["izan"], B["ilk"]).pvalue)}
print("B", sonuc["B_anlamsal_olcut"])
np.save(f"{KOK}/cikti/anlamsal_skorlar.npy", np.vstack([B[k2] for k2 in ["izan", "standart_xai", "ilk", "son", "rastgele", "ust_sinir"]]))

# ---------------- C) Kelime ortusmesi olcutu icin guven araliklari ----------------
ik, sk = [], []
for cs, std, izn, ozet, iddia in satirlar:
    duz = kelimeler(ozet) - kelimeler(iddia)
    ik.append(f1(kelimeler(cs[izn]), duz)); sk.append(f1(kelimeler(cs[std]), duz))
ik, sk = np.array(ik), np.array(sk)
sonuc["C_guven_araliklari"] = {"izan_duzeltici_F1": round(float(ik.mean()), 3), "izan_ga95": ga(ik),
                               "standart_duzeltici_F1": round(float(sk.mean()), 3), "standart_ga95": ga(sk),
                               "fark_ga95": ga(ik - sk)}
print("C", sonuc["C_guven_araliklari"])
json.dump(sonuc, open(f"{KOK}/cikti/guclendirme_sonuc.json", "w"), ensure_ascii=False, indent=2)
