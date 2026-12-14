"""
04_kisayol_testi.py  —  DENEY 1: MODEL KOPYA ÇEKİYOR MU?
========================================================

AMAÇ (bu dosya ne işe yarar?)
  İddiadaki platform adını (Twitter, Instagram...) değiştirince kara kutunun
  kararı değişiyor mu, ölçer. Karşılaştırma için rastgele bir kelime de
  değiştirilir.

BASİTÇE ANLATIRSAK
  Bir iddia Twitter'da da Instagram'da da paylaşılsa doğruluğu değişmez.
  Eğer yalnızca platform adını değiştirince modelin cevabı değişiyorsa,
  model konuyu değil platform adını ezberlemiş demektir; yani kopya
  çekiyordur.

NE GİRER? (girdi)
  - cikti/model.joblib
  - cikti/vektorlestirici.joblib
  - veri/test.csv

NE ÇIKAR? (çıktı)
  - cikti/deney1_sonuc.json (karar değişim oranları)

NASIL ÇALIŞTIRILIR?
  python kod/04_kisayol_testi.py   (Colab defteri, adım 5)

AYRINTILAR
  SORU: Sadece iddia metniyle egitilen model, iddianin dogrulugunu mu
  ogreniyor, yoksa "twitter", "instagram" gibi konuyla ilgisiz ipucu
  kelimelerini mi ezberliyor?

  YONTEM (karsi-olgusal test): Bir iddiada SADECE platform adini
  degistiririz (Twitter -> Instagram gibi). Iddianin dogrulugu platforma
  gore degismez. Model kararini degistiriyorsa, karari iddianin icerigine
  degil platform adina dayaniyor demektir (kisayol ogrenme).

  KONTROL GRUBU: Ayni iddialarda platform adi yerine RASTGELE bir kelimeyi
  baska bir rastgele kelimeyle degistiririz. Platform degisimi, rastgele
  degisimden belirgin sekilde daha fazla karar degistiriyorsa, platform
  kelimeleri modelin "kara kutusunda" ozel bir agirlik tasiyor demektir.
"""
import os
import re, random, json
import numpy as np, pandas as pd, joblib

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # proje ana klasoru (kod/ klasorunun bir ustu)

# ---------------- 1) Kara kutu modeli ve test verisini yükle ----------------
model = joblib.load(f"{KOK}/cikti/model.joblib")
vek = joblib.load(f"{KOK}/cikti/vektorlestirici.joblib")
test = pd.read_csv(f"{KOK}/veri/test.csv")
random.seed(42)

# ---------------- 2) Platform adı geçen iddiaları bul ----------------
PLATFORMLAR = ["Twitter", "Instagram", "Facebook", "TikTok", "YouTube", "WhatsApp", "Telegram"]
desen = re.compile(r"\b(" + "|".join(PLATFORMLAR) + r")", re.IGNORECASE)

ornekler = test[test["claim"].str.contains(desen)].copy()
print(f"Test setinde platform adi gecen iddia: {len(ornekler)} / {len(test)}")

# Bir metin listesi için modelin kararını ve güvenini veren küçük yardımcı.
def tahmin(metinler):
    X = vek.transform(metinler)
    return model.predict(X), model.predict_proba(X).max(axis=1)

# Değişiklik yapmadan önce modelin asıl kararı.
asil_tahmin, _ = tahmin(ornekler["claim"])

# ---------------- 3) Asıl deney: yalnızca platform adını değiştir ----------------
# --- Platform degisimi: her iddia icin bulunan platformu diger 6 platformla degistir
degisen_platform, toplam_platform = 0, 0
iddia_bazinda_degisti = []
for metin, asil in zip(ornekler["claim"], asil_tahmin):
    bulunan = desen.search(metin).group(1)
    alternatifler = [p for p in PLATFORMLAR if p.lower() != bulunan.lower()]
    yeni_metinler = [desen.sub(p, metin) for p in alternatifler]
    yeni, _ = tahmin(yeni_metinler)
    farkli = int((yeni != asil).sum())
    degisen_platform += farkli
    toplam_platform += len(alternatifler)
    iddia_bazinda_degisti.append(farkli > 0)

# ---------------- 4) Kontrol grubu: rastgele bir kelimeyi değiştir ----------------
# Platform değişimi kararı rastgele bir değişimden çok daha sık değiştiriyorsa, model platforma bakıyordur.
# --- Kontrol: platform olmayan rastgele bir kelimeyi rastgele bir kelimeyle degistir
sozluk = [k for k in vek.get_feature_names_out() if " " not in k and len(k) > 3 and not desen.search(k)]
degisen_kontrol, toplam_kontrol = 0, 0
iddia_bazinda_kontrol = []
for metin, asil in zip(ornekler["claim"], asil_tahmin):
    kelimeler = [k for k in re.findall(r"\w+", metin) if len(k) > 3 and not desen.search(k)]
    yeni_metinler = []
    for _ in range(6):  # platform testiyle ayni sayida degisim
        hedef = random.choice(kelimeler)
        yeni_metinler.append(re.sub(r"\b" + re.escape(hedef) + r"\b", random.choice(sozluk), metin, count=1))
    yeni, _ = tahmin(yeni_metinler)
    farkli = int((yeni != asil).sum())
    degisen_kontrol += farkli
    toplam_kontrol += len(yeni_metinler)
    iddia_bazinda_kontrol.append(farkli > 0)

# ---------------- 5) Sonuçları hesapla ve kaydet ----------------
sonuc = {
    "platform_gecen_iddia_sayisi": int(len(ornekler)),
    "platform_degisimi_karar_degisim_orani": round(100 * degisen_platform / toplam_platform, 1),
    "rastgele_degisim_karar_degisim_orani": round(100 * degisen_kontrol / toplam_kontrol, 1),
    "platform_en_az_bir_kez_degisen_iddia_yuzdesi": round(100 * np.mean(iddia_bazinda_degisti), 1),
    "rastgele_en_az_bir_kez_degisen_iddia_yuzdesi": round(100 * np.mean(iddia_bazinda_kontrol), 1),
}
print(json.dumps(sonuc, ensure_ascii=False, indent=2))

# Hangi platform hangi sinifa itiyor? (modelin katsayilari)
isimler = list(vek.get_feature_names_out())
print("\nPlatform kelimelerinin sinif agirliklari (katsayi):")
for p in PLATFORMLAR:
    if p.lower() in isimler:
        i = isimler.index(p.lower())
        print(f"  {p:10s}", {s: round(float(model.coef_[j][i]), 2) for j, s in enumerate(model.classes_)})
json.dump(sonuc, open(f"{KOK}/cikti/deney1_sonuc.json", "w"), ensure_ascii=False, indent=2)
