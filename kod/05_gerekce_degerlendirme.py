"""
05_gerekce_degerlendirme.py  —  DENEY 2a: STANDART AÇIKLAMA UZMANA BENZİYOR MU?
==============================================================================

AMAÇ (bu dosya ne işe yarar?)
  İddia + kanıt okuyan bir model kurar; standart açıklama yönteminin (kelime
  ağırlıkları) seçtiği gerekçe cümlesini doğrulayıcının özetiyle
  karşılaştırır.

BASİTÇE ANLATIRSAK
  Bir yapay zekâ "yanlış" dediğinde, gösterdiği cümle gerçekten nedenini
  anlatıyor mu? Bunu, işin uzmanı olan doğrulayıcının yazdığı özetle
  karşılaştırarak puanlıyoruz.

NE GİRER? (girdi)
  - veri/egitim.csv
  - veri/test.csv

NE ÇIKAR? (çıktı)
  - cikti/deney2_sonuc.json

NASIL ÇALIŞTIRILIR?
  python kod/05_gerekce_degerlendirme.py   (Colab defteri, adım 6)

AYRINTILAR
  SORU: Model iddiayi kanit metniyle birlikte okudugunda, kararini en cok
  dayandirdigi kanit cumlesi, uzman dogrulayicinin yazdigi gerekce
  ozetiyle ne kadar ortusuyor?

  ADIMLAR:
   1) Iddia + kanit metnini birlikte okuyan model egitilir (TF-IDF + LR).
   2) Her test ornegi icin kanit metni cumlelere bolunur. Dogrusal modelde
      bir cumlenin karara katkisi = sinif agirliklari x cumlenin kelime
      vektoru. En yuksek katkili cumle "modelin gerekcesi" olarak secilir.
   3) Secilen cumle ile uzman ozeti arasindaki benzerlik olculur
      (kelime ortusmesi F1). Karsilastirma icin uc temel cizgi:
      ilk cumle, son cumle, rastgele cumle. Ust sinir: ozete en benzeyen
      cumle (kehanet / oracle).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1
import re, json, random
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # proje ana klasoru (kod/ klasorunun bir ustu)
random.seed(42)




# Seçilen cümlenin doğrulayıcı özetine kelime olarak ne kadar benzediği (0-1).
def ortusme_f1(a, b):
    return f1(kelimeler(a), kelimeler(b))

# ---------------- 1) İddia + kanıt okuyan modeli eğit ----------------
egitim = pd.read_csv(f"{KOK}/veri/egitim.csv")
test = pd.read_csv(f"{KOK}/veri/test.csv")
egitim["girdi"] = egitim["claim"] + " " + egitim["evidence"].astype(str)
test["girdi"] = test["claim"] + " " + test["evidence"].astype(str)

vek = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2,
                      sublinear_tf=True, preprocessor=tr_kucuk)
Xe, Xt = vek.fit_transform(egitim["girdi"]), vek.transform(test["girdi"])
model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
model.fit(Xe, egitim["kategori"])
tahmin = model.predict(Xt)
mf1 = f1_score(test["kategori"], tahmin, average="macro")
print(f"Iddia + kanit modeli Macro F1: {mf1:.3f}")
print(classification_report(test["kategori"], tahmin, digits=3))

# ---------------- 2) Her kanıt metni için gerekçe cümlelerini seç ve puanla ----------------
# Standart yöntem: modelin tahmin ettiği sınıfa en çok katkı yapan cümle.
# Karşılaştırma: ilk cümle, son cümle, rastgele cümle ve ulaşılabilecek en iyi cümle (üst sınır).
siniflar = list(model.classes_)
sonuc = {"secilen": [], "ilk": [], "son": [], "rastgele": [], "oracle": []}
ornek_gosterim = []
for i, row in test.reset_index(drop=True).iterrows():
    cumleler = cumlelere_bol(row["evidence"])
    if len(cumleler) < 3: continue
    c = siniflar.index(tahmin[i])
    katkilar = vek.transform(cumleler) @ model.coef_[c]   # her cumlenin tahmin edilen sinifa katkisi
    secilen = cumleler[int(np.argmax(katkilar))]
    ozet = row["summary"]
    sonuc["secilen"].append(ortusme_f1(secilen, ozet))
    sonuc["ilk"].append(ortusme_f1(cumleler[0], ozet))
    sonuc["son"].append(ortusme_f1(cumleler[-1], ozet))
    sonuc["rastgele"].append(np.mean([ortusme_f1(random.choice(cumleler), ozet) for _ in range(5)]))
    sonuc["oracle"].append(max(ortusme_f1(s, ozet) for s in cumleler))
    if len(ornek_gosterim) < 3 and row["kategori"] == "Yanlış":
        ornek_gosterim.append({"iddia": row["claim"], "secilen_gerekce": secilen, "uzman_ozeti": str(ozet)[:300]})

# ---------------- 3) Ortalamaları hesapla ----------------
n = len(sonuc["secilen"])
ozet_tablo = {k: round(float(np.mean(v)), 3) for k, v in sonuc.items()}
# Secilen cumle rastgele cumleden kac ornekte daha iyi?
kazanma = float(np.mean(np.array(sonuc["secilen"]) > np.array(sonuc["rastgele"])))
print(f"\nDegerlendirilen ornek: {n}")
print("Uzman ozetiyle ortalama kelime ortusmesi (F1):", ozet_tablo)
print(f"Modelin gerekcesi rastgele cumleden daha iyi oldugu orneklerin orani: %{100*kazanma:.1f}")

# Istatistiksel test: secilen vs rastgele (eslestirilmis, Wilcoxon)
from scipy.stats import wilcoxon
p = wilcoxon(sonuc["secilen"], sonuc["rastgele"]).pvalue
print(f"Wilcoxon isaretli siralar testi p-degeri (secilen vs rastgele): {p:.2e}")

for o in ornek_gosterim[:2]:
    print("\n---", json.dumps(o, ensure_ascii=False, indent=1))

# ---------------- 4) Sonuçları kaydet ----------------
json.dump({"iddia_kanit_macro_f1": round(mf1, 3), "n": n, "ortusme": ozet_tablo,
           "rastgeleden_iyi_orani": round(100 * kazanma, 1), "wilcoxon_p": float(p),
           "ornekler": ornek_gosterim},
          open(f"{KOK}/cikti/deney2_sonuc.json", "w"), ensure_ascii=False, indent=2)
