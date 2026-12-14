"""
09_anket_maddeleri.py  -  YETISKIN DENEYI ICIN ANKET MADDELERI
===============================================================
Deneyde katilimcilar 12 iddiayi degerlendirir ve uc gruba ayrilir:
  A grubu (kontrol): sadece iddiayi gorur
  B grubu (etiket):  iddia + Izan'in etiketi (Dogru/Yanlis)
  C grubu (gerekce): iddia + etiket + Izan'in sectigi gerekce cumlesi
12 iddianin 3'unde Izan BILEREK yanlis etiket gosterir (manipule maddeler);
gerekce cumlesi ise gercek kalir. Gerekceyi okuyan biri celiskiyi fark
edebilir. Boylece insanlarin yapay zekaya korü korune guvenip guvenmedigi
(asiri guven) olculur. Anket sonunda katilimcilara bu durum aciklanir.
Gerekce cumleleri Izan'in gercek ciktisidir; elle yazilmamistir.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, re
from izan_cekirdek import Izan

iz = Izan(f"{KOK}/cikti")
a = pd.read_csv(f"{KOK}/cikti/arsiv.csv")

# (arsivdeki iddia metninin bir parcasi, gosterilecek etiket bilerek ters cevrilsin mi)
SECIM = [
    ("Kahramanmaraş’ta Volkanik Hareketlilik Var", False),
    ("Çayın Covid-19 hastalığını iyileştirdiği", True),
    ("yaşam üçgeni kurmanın doğru olduğu", False),
    ("Çam kozalaklarının patlayarak", True),
    ("Karahindiba kökünün 48 saat", False),
    ("5G ile yeni koronavirüsün ortaya çıkışı", False),
    ("asfaltta dokuz gün", False),
    ("Mikrodalga fırının zararlı radyasyona", False),
    ("T.C. kimlik numarasıyla ilaç", True),
    ("ikinci el giysi yardımı kabul etmediği", False),
    ("tavuk sayısının insan nüfusundan", False),
    ("Covid-19’un küresel acil durumunun sona erdiği", False),
]
TERS = {"Yanlış": "Doğru", "Doğru": "Yanlış"}
maddeler = []
for no, (parca, manipule) in enumerate(SECIM, 1):
    r = a[a["claim"].str.contains(parca, regex=False)].iloc[0]
    cs, g = iz.gerekce_sec(r["claim"], r["evidence"])
    # Yalnizca bicim duzeltmesi: PDF/web kaynakli bitisik cumleleri ("yokİddiayla") ayirir, bolunmez bosluklari temizler
    gosterim = re.sub(r"([a-zçğıöşü0-9])([A-ZÇĞİÖŞÜ][a-zçğıöşü])", r"\1. \2", cs[g].replace("\xa0", " ")).strip()
    gercek = r["etiket"]
    maddeler.append({"no": no, "iddia": r["claim"], "gercek_etiket": gercek,
                     "izan_gosterilen_etiket": TERS[gercek] if manipule else gercek,
                     "manipule": manipule, "izan_gerekcesi": gosterim, "kaynak": r["kaynak"], "tarih": r["tarih"]})
m = pd.DataFrame(maddeler)
m.to_csv(f"{KOK}/cikti/anket_maddeleri.csv", index=False)
import json
json.dump(maddeler, open(f"{KOK}/cikti/anket_maddeleri.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for _, r in m.iterrows():
    print(f"{r.no:2d}. [{r.gercek_etiket} -> gosterilen: {r.izan_gosterilen_etiket}{' (MANIPULE)' if r.manipule else ''}] {r.iddia}\n    GEREKCE: {r.izan_gerekcesi}")
