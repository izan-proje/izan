"""
00_veri_indir.py - Ilk calistirilacak dosya: FCTR veri setini indirir.
Kaynak: Cekinel, Karagoz ve Coltekin (2024) - https://github.com/firatcekinel/FCTR
"""
import os, urllib.request
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(f"{KOK}/veri", exist_ok=True); os.makedirs(f"{KOK}/cikti", exist_ok=True)
hedef = f"{KOK}/veri/fctr.csv"
if not os.path.exists(hedef):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/firatcekinel/FCTR/main/data/fctr.csv", hedef)
print("Hazir:", hedef, os.path.getsize(hedef) // 1024, "KB")
