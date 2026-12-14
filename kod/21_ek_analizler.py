"""
21_ek_analizler.py  —  BASİT YÖNTEMLERLE KARŞILAŞTIRMA VE DENGELİ ÖLÇÜTLER
==========================================================================

AMAÇ (bu dosya ne işe yarar?)
  İzan'ın gerekçe seçicisini yalnızca iddia ve kanıtı kullanan basit
  yöntemlerle karşılaştırır; farkların büyüklüğünü (etki büyüklüğü) ve
  modellerin dengeli ölçütlerini hesaplar. Test verisi burada yalnızca son
  değerlendirme için kullanılır.

BASİTÇE ANLATIRSAK
  "İzan iyi, ama çok basit bir yöntem de aynı işi yapmaz mıydı?" sorusuna
  cevap. En uzun cümleyi ya da iddiaya en benzeyen cümleyi seçmek gibi basit
  yollarla yarıştırıyoruz.

NE GİRER? (girdi)
  - veri/egitim.csv
  - veri/test.csv
  - cikti/model.joblib
  - cikti/karar_modeli.joblib
  - cikti/deney1_sonuc.json
  - cikti/deney3_sonuc.json

NE ÇIKAR? (çıktı)
  - cikti/ek_analizler.json
  - cikti/sekiller/ek_baseline.png

NASIL ÇALIŞTIRILIR?
  python kod/21_ek_analizler.py   (Colab defteri, adım 9b)

AYRINTILAR
  Bir juri uyesinin sorabilecegi uc soruya sayiyla cevap veriyoruz:

  A) "Gerekce seciciniz basit bir yontemden daha mi iyi?"
     Gercek kullanimda dogrulayicinin ozeti elimizde YOKTUR. Bu yuzden adil
     basit yontemler, yalnizca iddiayi ve kanit metnini kullanan yontemlerdir:
       - iddiaya kelimece en benzeyen cumle
       - iddiaya anlamca en benzeyen cumle (cok dilli dil modeli)
       - en uzun cumle
     Not: "ozete en benzeyen cumle" ozeti gordugu icin hile sayilir; raporda
     bu zaten "ust sinir" olarak verilmistir.

  B) Ablasyon (ozellik gruplarini cikarma) bu dosyada YAPILMAZ.
     Ablasyon tasarim kararlarini etkiledigi icin test verisiyle yapilmamalidir;
     ayri dosyada (26_ablasyon.py, Izan_Ablasyon.ipynb) yalnizca egitim verisinde
     5 katli capraz dogrulamayla yapilmistir. Burada test verisi yalnizca son
     karsilastirma icin bir kez kullanilir.

  C) "Farklar ne kadar buyuk?"  -> etki buyuklukleri
     - Eslestirilmis karsilastirmalarda: Cohen d_z ve sirali-iki-serili korelasyon (r)
     - Oranlarda: Cohen h

  D) "Model dengeli olcutlerde nasil?"  -> dengeli dogruluk, sinif bazinda
     kesinlik/duyarlilik, ozgulluk ve PR-AUC
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1
import json, numpy as np, pandas as pd, joblib
from scipy.sparse import hstack, csr_matrix
from scipy.stats import wilcoxon, rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, precision_recall_fscore_support,
                             average_precision_score, f1_score, confusion_matrix)

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(42)

# ---------------- 0) Veriyi oku ve her kanıt metnini cümlelere ayır ----------------
egitim = pd.read_csv(f"{KOK}/veri/egitim.csv"); test = pd.read_csv(f"{KOK}/veri/test.csv")

def belge_cumleleri(df):
    """06 ile ayni: her kanit metnini cumlelerine ayirir, cumle bazli puanlari hesaplar."""
    s = []
    for bi, r in df.reset_index(drop=True).iterrows():
        cs = cumlelere_bol(r["evidence"])
        if len(cs) < 3: continue
        ik = kelimeler(r["claim"]); duz = kelimeler(r["summary"]) - ik
        for j, c in enumerate(cs):
            ck = kelimeler(c)
            s.append({"belge": bi, "sira": j, "n": len(cs), "cumle": c, "iddia": r["claim"],
                      "iddia_benzerlik": f1(ck, ik), "skor_duzeltici": f1(ck, duz)})
    return pd.DataFrame(s)

E, T = belge_cumleleri(egitim), belge_cumleleri(test)
E["etiket"] = (E.groupby("belge")["skor_duzeltici"].transform("max") == E["skor_duzeltici"]).astype(int)

# ---------------------------------------------------------------- IZAN GERECE SECICISI (son hali)
# Ozellikler ve ayarlar onceden sabitlenmistir; test verisine bakilarak secilmemistir.
def ozellikler(D, vek, fit=False):
    X = vek.fit_transform(D["cumle"]) if fit else vek.transform(D["cumle"])
    ek = np.c_[D["sira"] / D["n"], (D["sira"] == 0).astype(float), D["iddia_benzerlik"], np.log1p(D["cumle"].str.len())]
    return hstack([X, csr_matrix(ek.astype(float))]).tocsr()

vek = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, preprocessor=tr_kucuk)
secici = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5, random_state=42).fit(ozellikler(E, vek, fit=True), E["etiket"])
T["_p"] = secici.predict_proba(ozellikler(T, vek))[:, 1]

def sec(skor_sutunu):
    """Her belgede skor_sutunu en yuksek cumlenin duzeltici-F1 puani."""
    return T.loc[T.groupby("belge")[skor_sutunu].idxmax(), ["belge", "skor_duzeltici"]].set_index("belge")["skor_duzeltici"]
izan = sec("_p")
print(f"Izan gerekce secicisi (test): {izan.mean():.3f}")

# ---------------------------------------------------------------- A) BASIT YONTEMLER
T["uzunluk"] = T["cumle"].str.len()
from sentence_transformers import SentenceTransformer
dm = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
cv = dm.encode(T["cumle"].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
iddialar = T.drop_duplicates("belge")[["belge", "iddia"]]
iv = dict(zip(iddialar["belge"], dm.encode(iddialar["iddia"].tolist(), normalize_embeddings=True)))
T["iddia_anlam"] = [float(cv[i] @ iv[b]) for i, b in enumerate(T["belge"])]

# Standart XAI (06'daki karar modelinin kelime agirliklari) - ayni sekilde yeniden hesaplanir
km = joblib.load(f"{KOK}/cikti/karar_modeli.joblib")
test["girdi"] = test["claim"] + " " + test["evidence"].astype(str)
karar = km["model"].predict(km["vek"].transform(test["girdi"]))
sinif = list(km["model"].classes_)
katki = km["vek"].transform(T["cumle"]) @ km["model"].coef_.T
T["xai"] = katki[np.arange(len(T)), [sinif.index(karar[b]) for b in T["belge"]]]

yontemler = {
    "Izan gerekce secicisi": izan,
    "Iddiaya anlamca en benzeyen cumle": sec("iddia_anlam"),
    "Iddiaya kelimece en benzeyen cumle": sec("iddia_benzerlik"),
    "En uzun cumle": sec("uzunluk"),
    "Standart XAI": sec("xai"),
    "Ilk cumle": T[T["sira"] == 0].set_index("belge")["skor_duzeltici"],
    "Rastgele cumle (beklenen)": T.groupby("belge")["skor_duzeltici"].mean(),
}

# ---------------------------------------------------------------- C) ETKI BUYUKLUKLERI
def eslestirilmis(a, b, n_boot=2000):
    d = np.asarray(a) - np.asarray(b)
    dz = d.mean() / d.std(ddof=1)
    nz = d[d != 0]; r_ = rankdata(np.abs(nz))
    r_rb = (r_[nz > 0].sum() - r_[nz < 0].sum()) / r_.sum()     # sirali iki serili korelasyon
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return {"fark": round(float(d.mean()), 3), "fark_ga95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            "cohen_dz": round(float(dz), 2), "r_rank_biserial": round(float(r_rb), 2), "p_wilcoxon": float(wilcoxon(a, b).pvalue)}

karsilastirma = {}
for ad, s in yontemler.items():
    if ad == "Izan gerekce secicisi": continue
    s = s.reindex(izan.index)
    karsilastirma[ad] = eslestirilmis(izan.values, s.values)
    print(f"Izan - {ad:36s}: {karsilastirma[ad]}")


def cohen_h(p1, p2): return round(float(abs(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))), 2)
d1 = json.load(open(f"{KOK}/cikti/deney1_sonuc.json")); d3 = json.load(open(f"{KOK}/cikti/deney3_sonuc.json"))
oran_etkileri = {
    "deney1_platform_vs_rastgele": cohen_h(d1["platform_degisimi_karar_degisim_orani"] / 100, d1["rastgele_degisim_karar_degisim_orani"] / 100),
    "deney3_bulten_izan_vs_karakutu": cohen_h(d3["dis_test_iddia_kanit"]["yanlis_isaretleme_orani"] / 100, d3["dis_test_sadece_iddia"]["yanlis_isaretleme_orani"] / 100),
}
print("Cohen h:", oran_etkileri)

# ---------------------------------------------------------------- D) DENGELI OLCUTLER
kk = joblib.load(f"{KOK}/cikti/model.joblib"); kv = joblib.load(f"{KOK}/cikti/vektorlestirici.joblib")
y = test["kategori"].values
def dengeli(model, X):
    p = model.predict(X); pr = model.predict_proba(X); sn = list(model.classes_)
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=sn, zero_division=0)
    cm = confusion_matrix(y, p, labels=sn)
    ozgulluk = {s: round(float(cm[np.arange(len(sn)) != i][:, np.arange(len(sn)) != i].sum() / cm[np.arange(len(sn)) != i].sum()), 3) for i, s in enumerate(sn)}
    return {"macroF1": round(float(f1_score(y, p, average="macro")), 3),
            "dengeli_dogruluk": round(float(balanced_accuracy_score(y, p)), 3),
            "sinif": {s: {"kesinlik": round(float(P[i]), 3), "duyarlilik": round(float(R[i]), 3), "F1": round(float(F[i]), 3),
                          "ozgulluk": ozgulluk[s], "PR_AUC": round(float(average_precision_score(y == s, pr[:, i])), 3),
                          "sans_duzeyi_PR_AUC": round(float(np.mean(y == s)), 3)} for i, s in enumerate(sn)}}
dengeli_sonuc = {"kara_kutu": dengeli(kk, kv.transform(test["claim"])),
                 "izan_karar_modeli": dengeli(km["model"], km["vek"].transform(test["girdi"]))}
print(json.dumps(dengeli_sonuc, ensure_ascii=False, indent=1))

sonuc = {"n_belge": int(len(izan)),
         "yontem_ortalamalari": {ad: round(float(s.reindex(izan.index).mean()), 3) for ad, s in yontemler.items()},
         "izan_vs_yontemler": karsilastirma,
         "oran_etki_buyuklukleri_cohen_h": oran_etkileri,
         "dengeli_olcutler": dengeli_sonuc}
json.dump(sonuc, open(f"{KOK}/cikti/ek_analizler.json", "w"), ensure_ascii=False, indent=2)

# ---------------------------------------------------------------- SEKIL
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, a = plt.subplots(figsize=(7.2, 4.0))
TR = {"Izan gerekce secicisi": "İzan gerekçe seçicisi", "Iddiaya anlamca en benzeyen cumle": "İddiaya anlamca\nen benzeyen cümle",
      "Iddiaya kelimece en benzeyen cumle": "İddiaya kelimece\nen benzeyen cümle", "En uzun cumle": "En uzun cümle",
      "Standart XAI": "Standart XAI", "Ilk cumle": "İlk cümle", "Rastgele cumle (beklenen)": "Rastgele cümle"}
veri = sonuc["yontem_ortalamalari"]; ad = list(veri)[::-1]; d = [veri[k] for k in ad]
renk = ["#257de0" if k.startswith("Izan") else "#80868b" for k in ad]
a.barh([TR[k] for k in ad], d, color=renk, height=0.62)
for i, val in enumerate(d): a.text(val + 0.003, i, f"{val:.3f}".replace(".", ","), va="center", fontsize=9)
a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",")))
a.set_title("Gerekçe seçimi: İzan ve basit yöntemler (test seti)", fontsize=11); a.set_xlabel("Doğrulayıcının düzeltici bilgisiyle örtüşme (F1)"); a.set_xlim(0, max(d) * 1.2)
plt.tight_layout(); plt.savefig(f"{KOK}/cikti/sekiller/ek_baseline.png", dpi=300); print("sekil kaydedildi")
