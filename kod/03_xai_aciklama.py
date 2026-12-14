"""
03_xai_aciklama.py  —  KARA KUTUNUN İÇİNE BAK (SHAP)
====================================================

AMAÇ (bu dosya ne işe yarar?)
  Kara kutu modelin hangi kelimelere bakarak karar verdiğini gösterir: hem
  genel olarak (her sınıf için en etkili kelimeler) hem tek tek örneklerde
  (SHAP).

BASİTÇE ANLATIRSAK
  Bir öğrenciye "Bu cevabı neden verdin?" diye sormak gibi. Cevap bize
  modelin "twitter", "instagram" gibi ilgisiz kelimelere baktığını gösterdi;
  Deney 1 buradan doğdu.

NE GİRER? (girdi)
  - cikti/model.joblib
  - cikti/vektorlestirici.joblib
  - cikti/test_tahminli.csv

NE ÇIKAR? (çıktı)
  - Ekrana açıklamalar (dosya üretmez)

NASIL ÇALIŞTIRILIR?
  python kod/03_xai_aciklama.py   (Colab defteri, adım 4)

AYRINTILAR
  AMAC: Modelin "neden bu karari verdigini" aciklamak - projenin XAI
        (Aciklanabilir Yapay Zeka) bolumu burasi.

  OGRETMEN NOTU: XAI'de iki tur aciklama vardir, ikisini de gosteriyoruz:
    1) KURESEL (global) aciklama: "Model genel olarak hangi kelimelere
       onem veriyor?" -> Butun veri seti icin gecerli bir ozet.
    2) YEREL (local) aciklama: "Bu TEK iddia icin model neden boyle
       karar verdi?" -> Tek bir ornek uzerinden, SHAP ile.

  NEDEN SHAP? SHAP (SHapley Additive exPlanations), oyun teorisinden gelen
    "Shapley degeri" kavramini kullanir: her kelimenin tahmine ne kadar
    katki yaptigini adil bir sekilde paylastirir (butun kelime
    kombinasyonlarini teorik olarak dusunup ortalama katkiyi hesaplar).
    Lojistik Regresyon gibi DOGRUSAL modellerde bu hesap kapali-formda
    (exact, yaklaşıksız) ve çok hızlı yapılabilir - bu yuzden
    shap.LinearExplainer kullaniyoruz (buyuk dil modellerinde kullanilan
    shap.Explainer/DeepExplainer çok daha yavas olurdu, 2 CPU'luk makinemizde
    bu secim onemli).
"""

import os
import pandas as pd
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # proje ana klasoru (kod/ klasorunun bir ustu)
import numpy as np
import joblib
import shap

# Kaydedilmiş kara kutu modeli, vektörleştiriciyi ve test verisini oku.
MODEL_KLASORU = f"{KOK}/cikti"

model = joblib.load(f"{MODEL_KLASORU}/model.joblib")
vektorlestirici = joblib.load(f"{MODEL_KLASORU}/vektorlestirici.joblib")
test_df = pd.read_csv(f"{MODEL_KLASORU}/test_tahminli.csv")

kelime_adlari = np.array(vektorlestirici.get_feature_names_out())
siniflar = model.classes_  # ['Belirsiz/Karışık', 'Doğru', 'Yanlış'] (alfabetik)

# =================================================================
# BOLUM 1: KURESEL ACIKLAMA
# Lojistik Regresyon dogrusal oldugu icin, her kelimenin her sinif
# icin agirlik katsayisi (coef_) dogrudan "bu kelime bu sinifi ne
# kadar destekliyor" anlamina gelir - ekstra hesaplama gerekmez.
# =================================================================
print("=" * 70)
print("KURESEL ACIKLAMA: Her sinif icin en etkili ilk 10 kelime/ikili")
print("=" * 70)
for i, sinif in enumerate(siniflar):
    katsayilar = model.coef_[i]
    en_etkili_idx = np.argsort(katsayilar)[-10:][::-1]
    print(f"\n[{sinif}] sinifini EN COK destekleyen kelimeler:")
    for idx in en_etkili_idx:
        print(f"   {kelime_adlari[idx]:30s}  agirlik={katsayilar[idx]:.3f}")

# =================================================================
# BOLUM 2: YEREL ACIKLAMA (SHAP ile tek ornek uzerinden)
# =================================================================
print("\n" + "=" * 70)
print("YEREL ACIKLAMA (SHAP): Ornek iddialar uzerinden")
print("=" * 70)

X_test_vektor = vektorlestirici.transform(test_df["claim"])

# LinearExplainer icin "arka plan" verisi gerekiyor (ortalama/referans
# nokta - SHAP degerleri bu referansa gore "fark" olarak hesaplanir)
aciklayici = shap.LinearExplainer(model, X_test_vektor, feature_names=kelime_adlari)

# 3 ornek secelim: biri Yanlis, biri Dogru, biri Belirsiz tahmin edilen
ornek_indeksler = []
for sinif in siniflar:
    tahminler = model.predict(X_test_vektor)
    eslesen = np.where(tahminler == sinif)[0]
    if len(eslesen) > 0:
        ornek_indeksler.append(eslesen[0])

for idx in ornek_indeksler:
    iddia_metni = test_df.iloc[idx]["claim"]
    tahmin = model.predict(X_test_vektor[idx])[0]
    gercek = test_df.iloc[idx]["kategori"]

    print(f"\n--- Iddia: \"{iddia_metni[:100]}...\" ")
    print(f"    Gercek etiket: {gercek}  |  Model tahmini: {tahmin}")

    sinif_idx = list(siniflar).index(tahmin)
    shap_degerleri = aciklayici.shap_values(X_test_vektor[idx])
    # shap_degerleri sekli: (1, kelime_sayisi, sinif_sayisi) ya da (1, kelime_sayisi)
    if shap_degerleri.ndim == 3:
        degerler = shap_degerleri[0, :, sinif_idx]
    else:
        degerler = shap_degerleri[0]

    aktif_kelimeler_idx = X_test_vektor[idx].nonzero()[1]
    katki_listesi = [(kelime_adlari[k], degerler[k]) for k in aktif_kelimeler_idx]
    katki_listesi.sort(key=lambda x: abs(x[1]), reverse=True)

    print(f"    Modelin '{tahmin}' tahminine en cok katki yapan kelimeler:")
    for kelime, katki in katki_listesi[:5]:
        yon = "destekliyor (+)" if katki > 0 else "zayiflatiyor (-)"
        print(f"       '{kelime}': {katki:+.4f}  [{yon}]")

print("\n" + "=" * 70)
print("NOT: Bu ciktilar, raporda 'Sekil X: SHAP ile model aciklamasi'")
print("olarak gorsellestirilebilir (shap.plots.bar, shap.plots.waterfall).")
print("=" * 70)
