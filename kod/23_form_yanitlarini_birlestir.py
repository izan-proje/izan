"""
23_form_yanitlarini_birlestir.py  -  GOOGLE FORM + KAGIT YANITLARINI BIRLESTIRIR
================================================================================
Kullanim:
  python kod/23_form_yanitlarini_birlestir.py  <google_form_yanitlari.csv>  [kagit_yanitlari.csv]
Cikti: 4_Anket_Verisi/anket_verisi_birlesik.csv   (19_anket_analizi.py bu dosyayi okur)

Google Formlar'da: Yanitlar -> uc nokta -> "Yanitlari indir (.csv)".
Kagit formlar 4_Anket_Verisi/anket_veri_sablonu.csv bicimiyle ayri bir dosyaya girilir.

Analize ALINMAYANLAR (sayilari ekrana yazilir):
  - Katilim kosulunu saglamadigini belirtenler
  - "Izin vermiyorum" diyenler
Google Formlar ayni basliktaki sorulari sirayla verir; A, B ve C bolumlerindeki
12'ser iddia bu siradan ayirt edilir. Formun sorulari elle degistirilirse bu kod
hata verir; formu kod/22_google_form_olustur.py'nin urettigi haliyle kullanin.
"""
import sys, os, csv
import pandas as pd
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def zaman(s):
    """'14:05:00' ya da '14:05' -> dakika"""
    try:
        p = [int(x) for x in str(s).strip().split(":")]
        return p[0] * 60 + p[1] + (p[2] / 60 if len(p) > 2 else 0)
    except Exception:
        return None

def google_oku(yol):
    with open(yol, encoding="utf-8-sig") as f:
        satirlar = list(csv.reader(f))
    bas, veri = satirlar[0], satirlar[1:]
    def bul(metin, bas_konum=0):
        for i in range(bas_konum, len(bas)):
            if bas[i].strip().startswith(metin): return i
        raise SystemExit(f"Sutun bulunamadi: '{metin}'. Form elle degistirilmis olabilir.")
    i_kosul, i_yas = bul("Katılım koşulları"), bul("Yaşınız")
    i_sm, i_haber, i_yz = bul("Sosyal medyayı"), bul("Haberleri"), bul("Daha önce bir yapay zekâ")
    i_bas = bul("Başlama saati")
    try: i_grup = bul("Zarfınızdan")          # formun ilk surumundeki soru basligi
    except SystemExit: i_grup = bul("Kartınızda")
    # A, B, C bolumleri: grup sorusundan sonra 3 x 12 x (karar, eminlik) = 72 sutun
    ilk = bul("1. ", i_grup + 1)
    bolum = {h: ilk + k * 24 for k, h in enumerate("ABC")}
    for h, b in bolum.items():
        if not (bas[b].startswith("1. ") and bas[b + 22].startswith("12. ") and bas[b + 1].startswith("Ne kadar")):
            raise SystemExit(f"{h} bolumunun sutunlari beklenen sirada degil.")
    i_bit, i_izin = bul("Bitiş saati"), bul("Bu açıklamayı okuduktan sonra")
    kayit, elenen = [], {"kosul": 0, "izin_yok": 0, "eksik": 0}
    for r in veri:
        if not r or not any(r): continue
        if not r[i_kosul].startswith("Evet"): elenen["kosul"] += 1; continue
        if r[i_izin].startswith("İzin vermiyorum"): elenen["izin_yok"] += 1; continue
        h = r[i_grup].strip()
        if h not in bolum: elenen["eksik"] += 1; continue
        b = bolum[h]
        s1, s2 = zaman(r[i_bas]), zaman(r[i_bit])
        sure = None if s1 is None or s2 is None else round((s2 - s1) % (24 * 60), 1)
        k = {"kaynak": "google", "form": h, "yas": r[i_yas], "sosyal_medya": r[i_sm], "haber_kaynagi": r[i_haber],
             "yz_deneyimi": r[i_yz], "sure_dakika": sure}
        for n in range(12):
            k[f"m{n+1}_karar"] = r[b + 2 * n]; k[f"m{n+1}_emin"] = int(r[b + 2 * n + 1]) if r[b + 2 * n + 1] else None
        kayit.append(k)
    print(f"Google Form: {len(kayit)} gecerli yanit; elenen: {elenen}")
    return pd.DataFrame(kayit)

g = google_oku(sys.argv[1])
parcalar = [g]
if len(sys.argv) > 2:
    k = pd.read_csv(sys.argv[2], encoding="utf-8-sig"); k["kaynak"] = "kagit"
    print(f"Kagit: {len(k)} yanit"); parcalar.append(k.drop(columns=["katilimci_no"], errors="ignore"))
d = pd.concat(parcalar, ignore_index=True)
d.insert(0, "katilimci_no", range(1, len(d) + 1))
d.to_csv(f"{KOK}/4_Anket_Verisi/anket_verisi_birlesik.csv", index=False, encoding="utf-8-sig")
print("Gruplara gore:", d["form"].value_counts().to_dict(), "| Yazildi: 4_Anket_Verisi/anket_verisi_birlesik.csv")
