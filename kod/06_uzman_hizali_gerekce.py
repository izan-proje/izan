"""
06_uzman_hizali_gerekce.py  —  İZAN'IN GEREKÇE SEÇİCİSİ (DENEY 2b)
==================================================================

AMAÇ (bu dosya ne işe yarar?)
  Doğrulayıcı özetlerinden öğrenen gerekçe seçiciyi eğitir; standart XAI,
  ilk, son ve rastgele cümle ile karşılaştırır. İzan'ın karar modelini de
  kaydeder.

BASİTÇE ANLATIRSAK
  Öğrenciye iyi cevap örnekleri göstererek "iyi gerekçe neye benzer" diye
  öğretmek gibi. Eğitim verisinde, uzman özetine en çok benzeyen cümleyi
  "iyi gerekçe" sayıp modele bunu buldurmayı öğretiyoruz.

NE GİRER? (girdi)
  - veri/egitim.csv
  - veri/test.csv
  - cikti/deney2_sonuc.json

NE ÇIKAR? (çıktı)
  - cikti/deney2b_sonuc.json
  - cikti/gerekce_secici.joblib
  - cikti/karar_modeli.joblib (İzan karar modeli)

NASIL ÇALIŞTIRILIR?
  python kod/06_uzman_hizali_gerekce.py   (Colab defteri, adım 6)

AYRINTILAR
  DENEY 2'nin bulgusu: standart aciklama yontemi (modelin kelime
  agirliklari) kanit metninden icerigi bos cumleler seciyor; secimi
  rastgele cumleden daha iyi degil.

  IZAN'IN YONTEMI: Gerekceyi, uzmanlarin gerekce yazma bicimini ornek alarak
  secmek. Egitim setinde her kanit metninin hangi cumlesinin uzman ozetine
  en cok benzedigini biliyoruz. Bir "gerekce secici" model, bir cumlenin
  gerekce olup olmayacagini bu orneklerden ogrenir.

  DEGERLENDIRME OLCUTU (daha adil olan): Uzman ozetinde iddianin kendisini
  tekrar eden kelimeleri cikariyoruz; geriye "duzeltici bilgi" kaliyor
  (ör. "2021'de degistirildi", "Umman'daki sulama sistemi"). Iyi bir
  gerekce iddiayi tekrar etmemeli, bu duzeltici bilgiyi yakalamali.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1
import re, json, random
import numpy as np, pandas as pd, joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.stats import wilcoxon

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # proje ana klasoru (kod/ klasorunun bir ustu)
random.seed(42)
MAKS_CUMLE = 40


# ---------------- 1) Her kanıt metnini cümlelerine ayır ve her cümleyi puanla ----------------
# skor_duzeltici: cümlenin, doğrulayıcı özetindeki YENİ bilgiye (iddiayı tekrar etmeyen kısma) benzerliği.
def belge_cumleleri(df):
    satirlar = []
    for bi, r in df.reset_index(drop=True).iterrows():
        cs = cumlelere_bol(r["evidence"])
        if len(cs) < 3: continue
        iddia_k = kelimeler(r["claim"])
        duzeltici = kelimeler(r["summary"]) - iddia_k   # ozetteki yeni bilgi
        ozet_k = kelimeler(r["summary"])
        for j, c in enumerate(cs):
            ck = kelimeler(c)
            satirlar.append({"belge": bi, "sira": j, "n": len(cs), "cumle": c,
                             "iddia_benzerlik": f1(ck, iddia_k),
                             "skor_duzeltici": f1(ck, duzeltici),
                             "skor_ozet": f1(ck, ozet_k)})
    return pd.DataFrame(satirlar)

# ---------------- 2) Eğitim verisinde "iyi gerekçe" etiketini oluştur ----------------
egitim = pd.read_csv(f"{KOK}/veri/egitim.csv"); test = pd.read_csv(f"{KOK}/veri/test.csv")
E, T = belge_cumleleri(egitim), belge_cumleleri(test)
# Etiket: her belgede uzmanin duzeltici bilgisine en cok benzeyen cumle = 1
E["etiket"] = (E.groupby("belge")["skor_duzeltici"].transform("max") == E["skor_duzeltici"]).astype(int)

# ---------------- 3) Gerekçe seçiciyi eğit ----------------
# Özellikler: cümlenin kelimeleri + metindeki yeri + ilk cümle mi + iddiaya benzerliği + uzunluğu.
vek = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, preprocessor=tr_kucuk)
def ozellik(D, fit=False):
    X = vek.fit_transform(D["cumle"]) if fit else vek.transform(D["cumle"])
    ek = np.c_[D["sira"] / D["n"], (D["sira"] == 0), D["iddia_benzerlik"], np.log1p(D["cumle"].str.len())]
    return hstack([X, csr_matrix(ek.astype(float))]).tocsr()

secici = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5, random_state=42)
secici.fit(ozellik(E, fit=True), E["etiket"])
T["olasilik"] = secici.predict_proba(ozellik(T))[:, 1]

# ---------------- 4) İzan karar modelini eğit ve standart XAI gerekçesini hesapla ----------------
# Deney 2'deki standart yontemi (kelime agirliklari) ayni olcutle tekrar hesapla
d2 = json.load(open(f"{KOK}/cikti/deney2_sonuc.json"))
tum_vek = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=tr_kucuk)
egitim["girdi"] = egitim["claim"] + " " + egitim["evidence"].astype(str)
Xg = tum_vek.fit_transform(egitim["girdi"])
karar_modeli = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(Xg, egitim["kategori"])
test["girdi"] = test["claim"] + " " + test["evidence"].astype(str)
karar = karar_modeli.predict(tum_vek.transform(test["girdi"]))
siniflar = list(karar_modeli.classes_)
Xc = tum_vek.transform(T["cumle"])
sinif_idx = np.array([siniflar.index(karar[b]) for b in T["belge"]])
tum_katki = Xc @ karar_modeli.coef_.T          # (cumle sayisi x sinif sayisi)
T["agirlik_katkisi"] = tum_katki[np.arange(len(T)), sinif_idx]

# ---------------- 5) Yöntemleri aynı ölçütle karşılaştır ----------------
def degerlendir(olcut):
    s = {"izan": [], "standart_xai": [], "ilk": [], "son": [], "rastgele": [], "ust_sinir": []}
    for b, g in T.groupby("belge"):
        g = g.reset_index(drop=True)
        s["izan"].append(g.loc[g["olasilik"].idxmax(), olcut])
        s["standart_xai"].append(g.loc[g["agirlik_katkisi"].idxmax(), olcut])
        s["ilk"].append(g.loc[0, olcut]); s["son"].append(g.loc[len(g) - 1, olcut])
        s["rastgele"].append(g[olcut].mean())   # rastgele cumlenin beklenen degeri
        s["ust_sinir"].append(g[olcut].max())
    return s

sonuc = {}
for olcut in ["skor_duzeltici", "skor_ozet"]:
    s = degerlendir(olcut)
    ort = {k: round(float(np.mean(v)), 3) for k, v in s.items()}
    p_izan_rast = wilcoxon(s["izan"], s["rastgele"]).pvalue
    p_izan_std = wilcoxon(s["izan"], s["standart_xai"]).pvalue
    p_izan_ilk = wilcoxon(s["izan"], s["ilk"]).pvalue
    sonuc[olcut] = {"ortalama": ort, "p_izan_vs_rastgele": float(p_izan_rast),
                    "p_izan_vs_standart": float(p_izan_std), "p_izan_vs_ilk": float(p_izan_ilk),
                    "izan_standarttan_iyi_orani": round(100 * float(np.mean(np.array(s["izan"]) > np.array(s["standart_xai"]))), 1)}
    print(f"\nOlcut: {olcut}  (n={len(s['izan'])} belge)")
    print("  ortalama F1:", ort)
    print(f"  p (Izan vs rastgele)={p_izan_rast:.1e}  p (Izan vs standart XAI)={p_izan_std:.1e}  p (Izan vs ilk cumle)={p_izan_ilk:.1e}")
    print(f"  Izan'in standart XAI'den iyi oldugu belge orani: %{sonuc[olcut]['izan_standarttan_iyi_orani']}")

# ---------------- 6) Örnekleri ve modelleri kaydet ----------------
# Ornek: ayni belge icin iki yontemin secimi
ornekler = []
for b, g in list(T.groupby("belge"))[:60]:
    r = test.reset_index(drop=True).loc[b]
    if r["kategori"] != "Yanlış": continue
    ornekler.append({"iddia": r["claim"],
                     "standart_xai_gerekcesi": g.loc[g["agirlik_katkisi"].idxmax(), "cumle"],
                     "izan_gerekcesi": g.loc[g["olasilik"].idxmax(), "cumle"],
                     "uzman_ozeti": str(r["summary"])[:250]})
for o in ornekler[3:6]: print("\n", json.dumps(o, ensure_ascii=False, indent=1))
sonuc["ornekler"] = ornekler[:10]
json.dump(sonuc, open(f"{KOK}/cikti/deney2b_sonuc.json", "w"), ensure_ascii=False, indent=2)
joblib.dump({"secici": secici, "vek": vek}, f"{KOK}/cikti/gerekce_secici.joblib")
joblib.dump({"model": karar_modeli, "vek": tum_vek}, f"{KOK}/cikti/karar_modeli.joblib")
