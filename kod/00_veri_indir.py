"""
00_veri_indir.py  —  VERİYİ İNDİR
=================================

AMAÇ (bu dosya ne işe yarar?)
  Projenin ana veri seti FCTR'yi (3238 Türkçe doğrulanmış iddia) internetten
  indirir.

BASİTÇE ANLATIRSAK
  Deney yapmadan önce malzemeyi almamız gerekir. Bu dosya, üç Türk doğrulama
  kuruluşunun incelediği iddiaların listesini bilgisayara indirir.

NE GİRER? (girdi)
  - İnternet (FCTR deposu: github.com/firatcekinel/FCTR)

NE ÇIKAR? (çıktı)
  - veri/fctr.csv

NASIL ÇALIŞTIRILIR?
  python kod/00_veri_indir.py   (Colab defteri, adım 3)

AYRINTILAR
  Kaynak: Cekinel, Karagoz ve Coltekin (2024) - https://github.com/firatcekinel/FCTR
"""
import os, urllib.request
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Veri ve çıktı klasörlerini oluştur (yoksa).
os.makedirs(f"{KOK}/veri", exist_ok=True); os.makedirs(f"{KOK}/cikti", exist_ok=True)
hedef = f"{KOK}/veri/fctr.csv"

# Dosya daha önce indirildiyse tekrar indirme.
if not os.path.exists(hedef):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/firatcekinel/FCTR/main/data/fctr.csv", hedef)
print("Hazir:", hedef, os.path.getsize(hedef) // 1024, "KB")
