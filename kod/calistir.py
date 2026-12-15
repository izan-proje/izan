"""
calistir.py — BÜTÜN ADIMLARI SIRAYLA ÇALIŞTIRIR VE HER ÇALIŞMAYI KAYDEDER
=========================================================================

AMAÇ
  Projenin adımlarını doğru sırayla çalıştırır. Her çalıştırma için
  calismalar/<tarih-saat>/ klasörü açılır; içine o çalışmanın sonuçları,
  şekilleri, her adımın ekran çıktısı ve süresi kaydedilir. Böylece Colab
  kaç kez çalıştırılırsa çalıştırılsın hiçbir sonuç kaybolmaz.

ADIMLAR (sırayla)
  veri       veriyi bir kez indirir ve hazırlar (sonraki çalıştırmalarda internete çıkmaz)
  modeller   bütün modelleri bir kez eğitir, eşikleri yalnızca eğitim verisinde seçer
  deney1     kara kutu model doğru nedene mi bakıyor? (kısayol testi)
  deney2     gösterilen gerekçe uzmanın gerekçesine benziyor mu?
  deney3     karar ne kadar güvenilir, İzan ne zaman uyarmalı?
  saglamlik  sızıntı, ezber, ablasyon, 5 bölmede tekrar, ek veri (~15–20 dk)
  urun       İzan'ın arşiv araması ve şemalar
  anket      anket ve uzman maddeleri, Google Form kodu
  berturk    büyük dil modeli (GPU, ~15 dk)
  gorsel     Deney 5–6: görseller (ilk çalıştırmada internet, 1–2 saat; sonra saniyeler)

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py                  # bütün adımlar
  python kod/calistir.py --hizli          # berturk ve gorsel hariç
  python kod/calistir.py deney2 deney3    # yalnızca bu adımlar

ÇALIŞMA KLASÖRÜ (calismalar/<tarih-saat>/)
  ozet.md          ana sonuçlar ve adım süreleri (okunması kolay)
  calisma.json     bilgisayar, kütüphane sürümleri, her adımın süresi ve durumu
  sonuclar/        o çalışmanın sonuç dosyaları (.json)
  sekiller/        o çalışmanın şekilleri (.png)
  loglar/          her adımın ekran çıktısı (hata olursa hata mesajı da burada)
"""
import os, sys, json, time, shutil, subprocess, platform, glob, argparse
from datetime import datetime
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{KOK}/kod")
from ortak import SONUC, SEKIL, TOHUM

SIRA = {"veri": "veri.py", "modeller": "modeller.py", "deney1": "deney1_kisayol.py", "deney2": "deney2_gerekce.py",
        "deney3": "deney3_karar.py", "saglamlik": "saglamlik.py", "urun": "urun.py", "anket": "anket.py hazirla",
        "berturk": "berturk.py", "gorsel": "gorsel.py"}
AGIR = {"berturk", "gorsel"}
try:
    from zoneinfo import ZoneInfo
    simdi = lambda: datetime.now(ZoneInfo("Europe/Istanbul"))
except Exception:
    simdi = datetime.now

ap = argparse.ArgumentParser()
ap.add_argument("adimlar", nargs="*")
ap.add_argument("--hizli", action="store_true", help="berturk ve gorsel adımlarını atla")
arg = ap.parse_args()
secilen = arg.adimlar or [a for a in SIRA if not (arg.hizli and a in AGIR)]
bilinmeyen = [a for a in secilen if a not in SIRA]
if bilinmeyen:
    sys.exit(f"Bilinmeyen adım: {bilinmeyen}. Geçerli adımlar: {', '.join(SIRA)}")

# ---------------- 1) Çalışma klasörü ----------------
KOSU = f"{KOK}/calismalar/{simdi():%Y-%m-%d_%H-%M}"
for k in ["sonuclar", "sekiller", "loglar"]:
    os.makedirs(f"{KOSU}/{k}", exist_ok=True)
def surum(paket):
    try:
        from importlib.metadata import version
        return version(paket)
    except Exception:
        return None
try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip() or "yok"
except Exception:
    gpu = "yok"
bilgi = {"calisma": os.path.basename(KOSU), "rastgelelik_tohumu": TOHUM, "adimlar": [],
         "bilgisayar": {"python": platform.python_version(), "isletim_sistemi": platform.platform(), "gpu": gpu, "islemci_sayisi": os.cpu_count(),
                        "kutuphaneler": {p: surum(p) for p in ["scikit-learn", "numpy", "pandas", "scipy", "torch", "transformers",
                                                               "sentence-transformers", "matplotlib", "gradio"]}}}

# ---------------- 2) Adımları sırayla çalıştır ----------------
print(f"Çalışma klasörü: {KOSU}\nAdımlar: {', '.join(secilen)}\n")
for adim in secilen:
    bas = simdi(); t0 = time.time(); komut = SIRA[adim].split()
    print(f"▶ {adim} başladı ({bas:%H:%M:%S})", flush=True)
    with open(f"{KOSU}/loglar/{adim}.txt", "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-u", f"{KOK}/kod/{komut[0]}", *komut[1:]], cwd=KOK, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for satir in p.stdout:                                  # ekrana da yaz, log dosyasına da
            print("   " + satir, end=""); log.write(satir)
        p.wait()
    durum = "tamam" if p.returncode == 0 else f"HATA (kod {p.returncode})"
    bilgi["adimlar"].append({"adim": adim, "baslangic": bas.isoformat(timespec="seconds"), "sure_sn": round(time.time() - t0, 1), "durum": durum})
    print(f"■ {adim}: {durum}, {bilgi['adimlar'][-1]['sure_sn']} sn\n", flush=True)
    for yol in glob.glob(f"{SONUC}/*.json"): shutil.copy2(yol, f"{KOSU}/sonuclar/")
    for yol in glob.glob(f"{SEKIL}/*.png"): shutil.copy2(yol, f"{KOSU}/sekiller/")
    json.dump(bilgi, open(f"{KOSU}/calisma.json", "w"), ensure_ascii=False, indent=2)
    if adim in ("veri", "modeller") and p.returncode != 0:
        print("Bu adım olmadan sonraki adımlar çalışamaz; durduruldu."); break

# ---------------- 3) Okunması kolay özet ----------------
def al(dosya, *yol):
    try:
        d = json.load(open(f"{SONUC}/{dosya}.json"))
        for k in yol: d = d[k]
        return d
    except Exception:
        return None
S = [("Kara kutu Makro F1 (test)", al("deney3", "basari", "kara_kutu", "macroF1")),
     ("İzan karar modeli Makro F1 (test)", al("deney3", "basari", "izan", "macroF1")),
     ("Deney 1: platform adı değişince karar değişimi (%)", al("deney1", "kara_kutu", "platform_degisim")),
     ("Deney 1: rastgele kelime değişince karar değişimi (%)", al("deney1", "kara_kutu", "rastgele_degisim")),
     ("Deney 2: İzan gerekçesi (F1)", al("deney2", "skor_duzeltici", "ortalama", "izan")),
     ("Deney 2: standart XAI gerekçesi (F1)", al("deney2", "skor_duzeltici", "ortalama", "standart_xai")),
     ("Deney 3: bültenlerde yakalama, kara kutu (%)", al("deney3", "dis_test", "kara_kutu", "yakalama")),
     ("Deney 3: bültenlerde yakalama, İzan (%)", al("deney3", "dis_test", "izan", "yakalama")),
     ("Yanlış alarm, eşiksiz (%)", al("deney3", "esik", "esiksiz", "yanlis_alarm")),
     ("Yanlış alarm, eşikli (%)", al("deney3", "esik", "esikli", "yanlis_alarm")),
     ("Uyarı: yakalanan hata, birleşik (%)", al("deney3", "uyari", "birlesik_izan", "yakalanan_hata_%")),
     ("Arşiv araması: doğru iddia ilk sırada (%)", al("urun", "sinav", "karma", "ilk1")),
     ("5 bölme: İzan gerekçesi (F1)", al("saglamlik", "tekrar", "ozet", "gerekce_izan", "ortalama")),
     ("Ek veri (ikisi birlikte): 5 bölme Makro F1, eşikli", al("saglamlik", "ek_veri", "fctr_ikisi", "ozet", "esikli_macroF1", "ort")),
     ("BERTurk (iddia + kanıt) Makro F1", al("berturk", "iddia_kanit", "macroF1")),
     ("Deney 5: görsellerde CLIP eşleşme, hepsi birden (%)", al("gorsel", "bozulmalar", "Hepsi birden (kırp + yazı + sıkıştır)", "clip_ilk1"))]
md = [f"# İzan — çalışma {bilgi['calisma']}", "", f"Bilgisayar: GPU {gpu} · Python {platform.python_version()} · rastgelelik tohumu {TOHUM}", "",
      "## Ana sonuçlar", "", "| Ölçüt | Değer |", "|---|---|"] + [f"| {a} | {'—' if d is None else d} |" for a, d in S]
md += ["", "## Adımlar", "", "| Adım | Başlangıç | Süre (sn) | Durum |", "|---|---|---|---|"]
md += [f"| {a['adim']} | {a['baslangic'][11:19]} | {a['sure_sn']} | {a['durum']} |" for a in bilgi["adimlar"]]
md += ["", f"Toplam süre: {sum(a['sure_sn'] for a in bilgi['adimlar']) / 60:.1f} dakika. Her adımın ekran çıktısı loglar/ klasöründedir."]
open(f"{KOSU}/ozet.md", "w", encoding="utf-8").write("\n".join(md))
hatali = [a["adim"] for a in bilgi["adimlar"] if a["durum"] != "tamam"]
print(f"Bitti. Özet: {KOSU}/ozet.md" + (f"\nHATALI ADIMLAR: {', '.join(hatali)} (ayrıntı loglar/ klasöründe)" if hatali else ""))
