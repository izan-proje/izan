"""
modeller.py — ADIM 2: BÜTÜN MODELLERİ BİR KEZ EĞİT, AYARLARI SEÇ
===============================================================

AMAÇ
  Projedeki her model burada, bir kez eğitilir ve cikti/modeller/ klasörüne
  kaydedilir. Bütün eşikler ve arama ayarları da burada, YALNIZCA eğitim
  verisi kullanılarak seçilir. Sonraki deneyler bu kayıtlı modelleri kullanır;
  hiçbiri modeli yeniden eğitmez.

BASİTÇE ANLATIRSAK
  Öğrenciyi bir kez çalıştırıp sınava hazırlıyoruz. Sınav (test verisi) bu
  dosyada hiç açılmaz; bütün ayarlar alıştırma sorularıyla (eğitim verisi)
  yapılır.

NE GİRER?
  veri/egitim.csv, veri/fctr_temiz.csv, veri/arsiv.csv, veri/arsiv_vektorleri.npy

NE ÇIKAR? (cikti/modeller/)
  kara_kutu        : yalnızca iddia metnini okuyan model (Deney 1'in konusu)
  karar            : iddia + kanıtı okuyan İzan karar modeli
  gerekce_secici   : doğrulayıcı özetlerinden öğrenen gerekçe seçici (Deney 2)
  gerekceli_karar  : yalnızca iddia + gerekçe cümlesine bakan ikinci model (tutarlılık denetimi)
  kara_kutu_tum, karar_tum : aynı modellerin bütün FCTR ile eğitilmiş hâli (dış test için)
  oof_karar.npy    : eğitim verisinde katlar dışı olasılıklar (eşik seçimi için)
  ayarlar.json     : karar eşiği, güven eşiği, arama ağırlığı ve arama eşiği

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py modeller
"""
import json
import numpy as np
from ortak import (MODEL, SINIFLAR, oku, iddia_kanit, metin_modeli, kara_kutu, model_kaydet, cumle_tablosu,
                   secici_egit, gerekceli_metin, oof_olasilik, esikli_karar, esik_sec, arsiv_sorgulari, arama_puanlari,
                   arama_olc, VERI)

egitim, fctr, arsiv = oku("egitim"), oku("fctr"), oku("arsiv")
y = egitim["kategori"].values
ayar = {}

# ---------------- 1) Kara kutu ve İzan karar modeli ----------------
model_kaydet("kara_kutu", kara_kutu(egitim["claim"], y))
karar = metin_modeli(iddia_kanit(egitim), y); model_kaydet("karar", karar)
model_kaydet("kara_kutu_tum", kara_kutu(fctr["claim"], fctr["kategori"]))           # dış test (bültenler) için
model_kaydet("karar_tum", metin_modeli(iddia_kanit(fctr), fctr["kategori"]))
print("Kara kutu ve karar modelleri kaydedildi.")

# ---------------- 2) Gerekçe seçici ----------------
secici = secici_egit(cumle_tablosu(egitim)); model_kaydet("gerekce_secici", secici)
print("Gerekçe seçici kaydedildi.")

# ---------------- 3) Gerekçeli karar modeli: yalnızca iddia + seçilen gerekçe cümlesi ----------------
model_kaydet("gerekceli_karar", metin_modeli(gerekceli_metin(secici, egitim), y))
print("Gerekçeli karar modeli kaydedildi.")

# ---------------- 4) Karar eşiği ve güven eşiği (katlar dışı, yalnızca eğitim verisi) ----------------
# Eşik: doğru iddialara yanlış alarm en fazla %30 iken yanlış iddiaları en çok yakalayan değer.
oof = oof_olasilik(iddia_kanit(egitim), y); np.save(f"{MODEL}/oof_karar.npy", oof)
esik, tablo = esik_sec(oof, y)
ayar["karar_esigi"] = esik
ayar["karar_esigi_makroF1"] = max(tablo, key=lambda r: r["macroF1"])["esik"]
# Güven eşiği: eşikli kararlarda modelin kendi kararına verdiği olasılığın en düşük %20'si "düşük güven" sayılır.
k_oof = esikli_karar(oof, esik)
guven = oof[np.arange(len(oof)), [SINIFLAR.index(k) for k in k_oof]]
ayar["guven_esigi"] = round(float(np.quantile(guven, 0.20)), 3)
print("Karar eşiği:", esik, "| güven eşiği:", ayar["guven_esigi"])

# ---------------- 5) Arşiv araması: karma ağırlık ve benzerlik eşiği ----------------
# Sorgular, doğrulayıcı özetinin ilk cümlesidir (iddiadan farklı kelimelerle yazılmış).
# Sorguların rastgele yarısı AYAR kümesidir; burada yalnızca o yarı kullanılır, diğer yarı ürün testindedir.
V = np.load(f"{VERI}/arsiv_vektorleri.npy")
sor, hed = arsiv_sorgulari(fctr)
B_anlam, B_kar = arama_puanlari(sor, arsiv["claim"], V)
kopya = (V[hed] @ V.T) >= 0.85                                   # hedef iddia ve arşivdeki kopyaları
ayar_maske = np.random.default_rng(0).random(len(hed)) < 0.5
tarama = {w: arama_olc((1 - w) * B_anlam + w * B_kar, kopya, ayar_maske)["ilk1"] for w in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}
w = max(tarama, key=tarama.get); B = (1 - w) * B_anlam + w * B_kar
uygun = [(t, arama_olc(B, kopya, ayar_maske, t)) for t in np.round(np.arange(0.20, 0.96, 0.025), 3)]
uygun = [(t, s) for t, s in uygun if s["yanlis_kabul"] <= 0.10]       # arşivde olmayan iddiada yanlış eşleşme ≤ %10
ayar["arama_agirlik"] = float(w)
ayar["arama_esigi"] = float(max(uygun, key=lambda x: x[1]["dogru_kabul"] - x[1]["yanlis_kabul"])[0])
ayar["arama_agirlik_taramasi"] = {str(k): round(100 * v, 1) for k, v in tarama.items()}
print("Arama ağırlığı:", w, "| arama eşiği:", ayar["arama_esigi"])

json.dump(ayar, open(f"{MODEL}/ayarlar.json", "w"), ensure_ascii=False, indent=2)
print("Kaydedildi: cikti/modeller/ayarlar.json")
