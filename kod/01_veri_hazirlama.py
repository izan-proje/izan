"""
01_veri_hazirlama.py  —  VERİYİ TEMİZLE VE BÖL
==============================================

AMAÇ (bu dosya ne işe yarar?)
  Ham veriyi temizler, 8 etiketi 3 sınıfa (Yanlış, Doğru, Belirsiz/Karışık)
  indirger ve veriyi %80 eğitim, %20 test olarak bir kez böler.

BASİTÇE ANLATIRSAK
  Bir öğretmen sınav hazırlarken soruların bir kısmını ders için, bir
  kısmını sınav için ayırır ve sınav sorularını derste göstermez. Biz de
  verinin %20'sini "sınav" (test) için kilitliyoruz; model onları eğitimde
  hiç görmez.

NE GİRER? (girdi)
  - veri/fctr.csv

NE ÇIKAR? (çıktı)
  - veri/egitim.csv (2590 iddia)
  - veri/test.csv (648 iddia)

NASIL ÇALIŞTIRILIR?
  python kod/01_veri_hazirlama.py   (Colab defteri, adım 3)

AYRINTILAR
  AMAC: FCTR (Turkce Fact-Checking) veri setini okuyup, TUBITAK projesi icin
        kullanilabilir, temiz ve dengeli bir egitim/test seti haline getirmek.

  OGRETMEN NOTU: Bu script'i ogrencilere adim adim anlatirken su sirayi izleyin:
    1) Ham veriyi oku ve goster (df.head(), df['label'].value_counts())
    2) Neden 8 sinifi 3 sinifa indirgiyoruz? (azinlik siniflarla model guvenilir
       ogrenemez - "az ornekli sinif" problemi, sinifta canli ornekle anlatilabilir)
    3) Egitim/test ayirirken neden 'stratify' kullaniyoruz? (her iki kumede de
       sinif oranlarini korumak icin - rastgele bolme dengesizligi bozabilir)
"""

import os
import pandas as pd
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # proje ana klasoru (kod/ klasorunun bir ustu)
from sklearn.model_selection import train_test_split

GIRIS_DOSYASI = f"{KOK}/veri/fctr.csv"
CIKTI_KLASORU = f"{KOK}/veri"

# ---------------------------------------------------------------
# ADIM 1: Veriyi oku
# ---------------------------------------------------------------
df = pd.read_csv(GIRIS_DOSYASI, sep="\t")
print(f"Ham veri boyutu: {df.shape[0]} satir, {df.shape[1]} sutun")
print(f"Sutunlar: {list(df.columns)}")

# ---------------------------------------------------------------
# ADIM 2: Eksik/bozuk kayitlari temizle
# ---------------------------------------------------------------
# claim (iddia metni) veya label bos olan satirlari at - bunlar modele
# ogretilecek bir sey icermiyor.
onceki_boyut = len(df)
df = df.dropna(subset=["claim", "label"]).copy()
df["claim"] = df["claim"].astype(str).str.strip()
df = df[df["claim"].str.len() > 5]  # çok kısa/boş metinleri at
print(f"Temizlik sonrasi: {len(df)} satir (atilan: {onceki_boyut - len(df)})")

# ---------------------------------------------------------------
# ADIM 3: 8 etiketi 3 anlamli sinifa indirgeme
# ---------------------------------------------------------------
# NEDEN? Orijinal veride bazi siniflarin (ör. "cogunlukla dogru": 6 ornek)
# ornek sayisi o kadar az ki, bir makine ogrenmesi modeli bu sinifi
# guvenilir sekilde ogrenemez. Gercek dunya doğrulama kuruluslari da
# genelde 3-5 kademeli bir olcek kullanir (PolitiFact'in "Truth-O-Meter"
# olcegi gibi). Biz de pedagojik ve istatistiksel olarak sağlam bir
# ucluye indirgiyoruz:
ETIKET_HARITASI = {
    "yanlış": "Yanlış",
    "çoğunlukla yanlış": "Yanlış",
    "doğru": "Doğru",
    "çoğunlukla doğru": "Doğru",
    "karma": "Belirsiz/Karışık",
    "kismen yanliş": "Belirsiz/Karışık",
    "yarı doğru": "Belirsiz/Karışık",
    "sonuçlandırılamadı": "Belirsiz/Karışık",
}
df["kategori"] = df["label"].map(ETIKET_HARITASI)
print("\n3 sinifa indirgenmis dagilim:")
print(df["kategori"].value_counts())
print(f"\nYuzdelik dagilim:\n{(df['kategori'].value_counts(normalize=True) * 100).round(1)}")

# ---------------------------------------------------------------
# ADIM 4: Egitim / test ayrimi (stratified - oran korunarak)
# ---------------------------------------------------------------
egitim_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,       # tekrarlanabilirlik icin sabit tohum degeri
    stratify=df["kategori"]  # her sinifin orani iki kumede de ayni kalsin
)
print(f"\nEgitim seti: {len(egitim_df)} kayit")
print(f"Test seti:   {len(test_df)} kayit")

# ---------------------------------------------------------------
# ADIM 5: Kaydet
# ---------------------------------------------------------------
egitim_df.to_csv(f"{CIKTI_KLASORU}/egitim.csv", index=False)
test_df.to_csv(f"{CIKTI_KLASORU}/test.csv", index=False)
print("\nKaydedildi: egitim.csv, test.csv")
