"""
02_model_egitimi.py  —  KARA KUTU MODELİ EĞİT
=============================================

AMAÇ (bu dosya ne işe yarar?)
  Yalnızca iddia metnini okuyarak "Yanlış / Doğru / Belirsiz" diyen temel
  modeli (kara kutu) eğitir ve test setinde başarısını ölçer.

BASİTÇE ANLATIRSAK
  Model, binlerce örneğe bakıp hangi kelimelerin hangi sonuca işaret
  ettiğini öğrenir; tıpkı çok soru çözen bir öğrencinin ipuçlarını fark
  etmesi gibi. Sonra hiç görmediği sınav sorularında denenir.

NE GİRER? (girdi)
  - veri/egitim.csv
  - veri/test.csv

NE ÇIKAR? (çıktı)
  - cikti/model.joblib (kara kutu model)
  - cikti/vektorlestirici.joblib (metni sayıya çeviren araç)
  - cikti/test_tahminli.csv

NASIL ÇALIŞTIRILIR?
  python kod/02_model_egitimi.py   (Colab defteri, adım 4)

AYRINTILAR
  AMAC: Turkce iddia metinlerinden "Dogru / Yanlis / Belirsiz-Karisik"
        tahmini yapan bir temel (baseline) siniflandirma modeli kurmak.

  NEDEN TF-IDF + Lojistik Regresyon ile basliyoruz (BERT/derin ogrenme DEGIL)?
    - Hizli ve ucuzdur; her bilgisayarda calisir. Buyuk dil modeli (BERTurk) ayrica
      12_berturk.py dosyasinda ayni testlerden gecirilir.
    - PEDAGOJIK NEDEN: Ogrencilerin once "basit ama yorumlanabilir" bir model
      gormesi, XAI (aciklanabilir yapay zeka) bolumune gecildiginde "model hangi
      kelimelere bakarak karar veriyor" sorusunu somut olarak gorebilmelerini
      saglar. TF-IDF + Lojistik Regresyon'da her kelimenin agirligi dogrudan
      okunabilir - bu "kutunun icini acmak" icin ideal bir baslangic noktasi.
    - Bu bir taban cizgisidir (baseline); BERTurk ile karsilastirma 12_berturk.py'dedir.
"""

import os
import pandas as pd
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # proje ana klasoru (kod/ klasorunun bir ustu)
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib

# ---------------------------------------------------------------
# ADIM 0: Eğitim ve test verisini oku
# ---------------------------------------------------------------
VERI_KLASORU = f"{KOK}/veri"
MODEL_KLASORU = f"{KOK}/cikti"

egitim_df = pd.read_csv(f"{VERI_KLASORU}/egitim.csv")
test_df = pd.read_csv(f"{VERI_KLASORU}/test.csv")

# ---------------------------------------------------------------
# ADIM 1: Metni sayisal ozelliklere donustur (TF-IDF)
# ---------------------------------------------------------------
# TF-IDF: "Term Frequency - Inverse Document Frequency"
#   - Bir kelime bir iddiada SIK geciyorsa (Term Frequency yuksek) ONEMLI olabilir
#   - Ama o kelime TUM iddialarda geciyorsa (ör. "bir", "ve") pek ayirt edici
#     degildir - Inverse Document Frequency bu kelimelerin agirligini dusurur.
# ngram_range=(1,2): sadece tek kelimelere degil, "x hesabi", "resmi degil"
#   gibi iki kelimelik kaliplara da bakariz - bu disinformasyon kaliplarini
#   yakalamada onemli (ör. "paylasildigi iddia edildi" kalibi).
vektorlestirici = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,          # en az 2 belgede gecmeyen kelimeleri at (gurultu azaltma)
    sublinear_tf=True,  # kelime tekrarinin etkisini logaritmik olcekle (asiri agirliklandirmayi onler)
)

X_egitim = vektorlestirici.fit_transform(egitim_df["claim"])
X_test = vektorlestirici.transform(test_df["claim"])
y_egitim = egitim_df["kategori"]
y_test = test_df["kategori"]

print(f"Ozellik (kelime/ikili-kelime) sayisi: {X_egitim.shape[1]}")

# ---------------------------------------------------------------
# ADIM 2: Modeli egit
# ---------------------------------------------------------------
# class_weight="balanced": ONEMLI! Veri setinde "Yanlis" sinifi %86.
# Bu agirlik olmadan model "her zaman Yanlis de" diyerek bile %86 dogruluk
# (accuracy) elde edebilir - ama bu ISE YARAMAZ bir model olur çünkü
# "Dogru" ve "Belirsiz" ornekleri hic tanimayi ogrenmez. class_weight
# azinlik siniflarina otomatik olarak daha fazla "ceza agirligi" vererek
# bunu engeller.
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    C=1.0,
    random_state=42,
)
model.fit(X_egitim, y_egitim)

# ---------------------------------------------------------------
# ADIM 3: Degerlendirme
# ---------------------------------------------------------------
# NEDEN ACCURACY YETERLI DEGIL? Dengesiz veri setinde accuracy yaniltici
# olabilir (yukarida acikladigimiz gibi). Bunun yerine MACRO F1 kullaniyoruz:
# her sinifin F1 skorunu AYRI AYRI hesaplayip ortalamasini alir - yani
# "Dogru" sinifindaki basari, "Yanlis" sinifindakiyle ESIT AGIRLIKTA sayilir.
tahminler = model.predict(X_test)
macro_f1 = f1_score(y_test, tahminler, average="macro")

print(f"\n=== TEST SETI SONUCLARI ===")
print(f"Macro F1 Skoru: {macro_f1:.4f}\n")
print(classification_report(y_test, tahminler, digits=3))

print("Karmasiklik Matrisi (Confusion Matrix):")
etiketler = sorted(y_test.unique())
cm = confusion_matrix(y_test, tahminler, labels=etiketler)
cm_df = pd.DataFrame(cm, index=[f"Gercek:{e}" for e in etiketler],
                         columns=[f"Tahmin:{e}" for e in etiketler])
print(cm_df)

# ---------------------------------------------------------------
# ADIM 4: Modeli ve vektorlestiriciyi kaydet (XAI adiminda kullanilacak)
# ---------------------------------------------------------------
joblib.dump(model, f"{MODEL_KLASORU}/model.joblib")
joblib.dump(vektorlestirici, f"{MODEL_KLASORU}/vektorlestirici.joblib")
test_df.to_csv(f"{MODEL_KLASORU}/test_tahminli.csv", index=False)
print(f"\nModel ve vektorlestirici kaydedildi: {MODEL_KLASORU}/")
