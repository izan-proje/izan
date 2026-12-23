"""
modelleri_egit.py: Deneylerde kullanılan modelleri bir kez eğitir ve kaydeder

Çıktı (cikti/modeller/):
  iddia_modeli      : yalnızca iddiayı okuyan model
  karar_modeli      : iddiayı ve doğrulama yazısını okuyan basit karar modeli
  iddia_modeli_tum, karar_modeli_tum : aynı modellerin bütün FCTR ile eğitilmiş hâli (bülten testi için)
  secici            : gerekçe cümlesini seçen model
  gerekce_modeli    : yalnızca iddiaya ve seçilen gerekçeye bakan denetim modeli
"""
import pandas as pd
from araclar import (oku, ek_veri, iddia_ve_kanit, iddia_modeli, karar_modeli, kelime_modeli,
                     cumle_tablosu, secici_egit, gerekce_bul, model_kaydet)

egitim, test, fctr = oku("egitim.csv"), oku("test.csv"), oku("fctr_temiz.csv")

# ---------- 1) Yalnızca iddiayı okuyan model ----------
model_kaydet("iddia_modeli", iddia_modeli(egitim["claim"], egitim["kategori"]))
model_kaydet("iddia_modeli_tum", iddia_modeli(fctr["claim"], fctr["kategori"]))

# ---------- 2) İddiayı ve doğrulama yazısını okuyan karar modeli ----------
buyuk = pd.concat([egitim, ek_veri(test)])                                        # eğitim verisi + ek doğrulamalar
model_kaydet("karar_modeli", karar_modeli(iddia_ve_kanit(buyuk), buyuk["kategori"]))
buyuk = pd.concat([fctr, oku("teyit_ek.csv.gz"), oku("dogrulukpayi_ek.csv")])     # bülten testi için bütün veri
model_kaydet("karar_modeli_tum", karar_modeli(iddia_ve_kanit(buyuk), buyuk["kategori"]))

# ---------- 3) Gerekçe seçici ----------
secici = secici_egit(cumle_tablosu(egitim))
model_kaydet("secici", secici)

# ---------- 4) Denetim modeli: karar yalnızca gerekçe cümlesine bakılarak da çıkıyor mu? ----------
metinler = []
for _, r in egitim.iterrows():
    cumleler, sira, _ = gerekce_bul(secici, r["claim"], r["evidence"])
    metinler.append(r["claim"] + " " + (cumleler[sira] if cumleler else ""))      # iddia + en iyi cümle
model_kaydet("gerekce_modeli", kelime_modeli(metinler, egitim["kategori"]))
print("Modeller kaydedildi.")
