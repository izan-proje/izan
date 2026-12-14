"""
calistir.py  —  ADIMLARI ÇALIŞTIR VE HER ÇALIŞTIRMAYI TARİH-SAATLİ KLASÖRE KAYDET
==============================================================================

AMAÇ (bu dosya ne işe yarar?)
  Projenin kod dosyalarını sırayla çalıştırır. Her çalıştırma (koşu) için
  tarih ve saat adlı ayrı bir klasör açar; o koşunun bütün sonuç dosyalarını,
  şekillerini, ekran çıktılarını (log), her adımın süresini, hata olup
  olmadığını ve kullanılan bilgisayarın bilgilerini oraya kaydeder.

BASİTÇE ANLATIRSAK
  Laboratuvar defteri gibi düşün: her deneyde tarihi yazar, ne yaptığını,
  ne kadar sürdüğünü ve ne bulduğunu not edersin. Proje birden çok kez
  çalıştırılacağı için her koşu kendi sayfasına (klasörüne) yazılır; eski
  sonuçların üstüne yazılmaz, istediğimiz zaman karşılaştırabiliriz.

NE GİRER? (girdi)
  - Çalıştırılacak adımların numaraları (ör. 04 05) ya da "hepsi"
  - kod/ klasöründeki dosyalar

NE ÇIKAR? (çıktı)
  5_Calisma_Sonuclari/<YYYY-AA-GG_SS-DD>/ klasörü:
    - ozet.md               : ana sonuçlar tablosu ve adım süreleri (okunacak ilk dosya)
    - kosu_bilgisi.json     : her adımın başlangıcı, süresi, durumu; bilgisayar ve kütüphane bilgileri
    - sonuclar/             : cikti/ altındaki bütün sonuç dosyaları (.json, .csv)
    - sekiller/             : o koşuda üretilen bütün şekiller (.png)
    - loglar/<adim>.txt     : her adımın ekran çıktısı (hata olursa hata mesajı da burada)

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py hepsi            # bütün adımlar, yeni koşu klasörü
  python kod/calistir.py 04 05            # yalnızca bu adımlar
  python kod/calistir.py hepsi --hizli    # BERTurk (12) ve görsel arşiv (15) hariç
  Aynı Colab oturumunda art arda çağrılan adımlar aynı koşu klasörüne yazılır.
  Yeni bir koşu başlatmak için: python kod/calistir.py --yeni_kosu ...
"""
import os, sys, json, time, shutil, subprocess, platform, glob, argparse
from datetime import datetime
try:
    from zoneinfo import ZoneInfo
    SAAT = ZoneInfo("Europe/Istanbul")
except Exception:
    SAAT = None

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = f"{KOK}/cikti"
os.makedirs(f"{C}/sekiller", exist_ok=True)

# Adımların sırası (Colab defteriyle aynı). Dosyası olmayan adım (ör. GitHub sürümünde anket araçları) atlanır.
SIRA = ["00_veri_indir", "01_veri_hazirlama", "02_model_egitimi", "03_xai_aciklama", "04_kisayol_testi",
        "05_gerekce_degerlendirme", "06_uzman_hizali_gerekce", "07_zaman_ve_afet", "08_arsiv_olustur",
        "14_arsiv_degerlendirme", "11_guclendirme", "16_saglamlik_kontrolleri", "17_once_gerekce_sonra_karar",
        "18_uzman_maddeleri", "21_ek_analizler", "24_esik_analizi", "09_anket_maddeleri", "25_tutarlilik_denetimi",
        "26_ablasyon", "27_tekrar_ve_hata_analizi", "28_ek_veri_deneyi", "12_berturk", "15_gorsel_arsiv", "10_sekiller", "13_ek_sekiller"]
AGIR = {"12_berturk", "15_gorsel_arsiv"}

def simdi():
    return datetime.now(SAAT) if SAAT else datetime.now()

# ---------------- 1) Hangi adımlar çalışacak? ----------------
ap = argparse.ArgumentParser()
ap.add_argument("adimlar", nargs="*", default=["hepsi"])
ap.add_argument("--hizli", action="store_true", help="BERTurk ve görsel arşiv adımlarını atla")
ap.add_argument("--yeni_kosu", action="store_true", help="Yeni bir tarih-saatli koşu klasörü aç")
arg = ap.parse_args()
mevcut = [a for a in SIRA if os.path.exists(f"{KOK}/kod/{a}.py")]
if "hepsi" in arg.adimlar:
    secilen = [a for a in mevcut if not (arg.hizli and a in AGIR)]
else:
    secilen = [a for a in mevcut if any(a.startswith(n) for n in arg.adimlar)]

# ---------------- 2) Koşu klasörünü bul ya da aç ----------------
isaret = f"{C}/.son_kosu"
if not arg.yeni_kosu and os.path.exists(isaret) and time.time() - os.path.getmtime(isaret) < 12 * 3600:
    KOSU = open(isaret).read().strip()          # aynı oturumda devam eden koşu
else:
    KOSU = f"{KOK}/5_Calisma_Sonuclari/{simdi():%Y-%m-%d_%H-%M}"
open(isaret, "w").write(KOSU)
for k in ["sonuclar", "sekiller", "loglar"]:
    os.makedirs(f"{KOSU}/{k}", exist_ok=True)
bilgi_yolu = f"{KOSU}/kosu_bilgisi.json"
bilgi = json.load(open(bilgi_yolu)) if os.path.exists(bilgi_yolu) else {"kosu": os.path.basename(KOSU), "adimlar": []}

# ---------------- 3) Bilgisayar ve kütüphane bilgileri ----------------
def gpu_adi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "yok"
    except Exception:
        return "yok"
def surum(paket):
    try:
        from importlib.metadata import version
        return version(paket)
    except Exception:
        return None
bilgi["bilgisayar"] = {"python": platform.python_version(), "isletim_sistemi": platform.platform(), "gpu": gpu_adi(),
                       "islemci_sayisi": os.cpu_count(),
                       "kutuphaneler": {p: surum(p) for p in ["scikit-learn", "numpy", "pandas", "scipy", "torch", "transformers",
                                                              "sentence-transformers", "shap", "matplotlib", "gradio"]}}
bilgi["rastgelelik_tohumu"] = 42

# ---------------- 4) Adımları sırayla çalıştır ----------------
def kopyala():
    """O ana kadar üretilen sonuç ve şekilleri koşu klasörüne kopyalar (modeller büyük olduğu için kopyalanmaz)."""
    for yol in glob.glob(f"{C}/*.json") + glob.glob(f"{C}/*.csv"):
        if os.path.getsize(yol) < 20 * 1024 * 1024:
            shutil.copy2(yol, f"{KOSU}/sonuclar/")
    for yol in glob.glob(f"{C}/sekiller/*.png"):
        shutil.copy2(yol, f"{KOSU}/sekiller/")

print(f"Koşu klasörü: {KOSU}\nÇalışacak adımlar: {', '.join(secilen)}\n")
for adim in secilen:
    bas = simdi(); t0 = time.time()
    print(f"▶ {adim} başladı ({bas:%H:%M:%S})", flush=True)
    with open(f"{KOSU}/loglar/{adim}.txt", "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, f"{KOK}/kod/{adim}.py"], cwd=KOK, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for satir in p.stdout:                       # ekrana da yaz, log dosyasına da
            print("   " + satir, end=""); log.write(satir)
        p.wait()
    sure = round(time.time() - t0, 1)
    durum = "tamam" if p.returncode == 0 else f"HATA (kod {p.returncode})"
    bilgi["adimlar"].append({"adim": adim, "baslangic": bas.isoformat(timespec="seconds"), "sure_sn": sure, "durum": durum})
    print(f"■ {adim}: {durum}, {sure} sn\n", flush=True)
    kopyala()
    json.dump(bilgi, open(bilgi_yolu, "w"), ensure_ascii=False, indent=2)

# ---------------- 5) Okunması kolay özet (ozet.md) ----------------
def oku(ad):
    try: return json.load(open(f"{C}/{ad}"))
    except Exception: return None
def al(d, *yol):
    try:
        for k in yol: d = d[k]
        return d
    except Exception:
        return None
S = [("Kara kutu Makro F1 (test)", al(oku("ek_analizler.json"), "dengeli_olcutler", "kara_kutu", "macroF1")),
     ("İzan karar modeli Makro F1 (test)", al(oku("ek_analizler.json"), "dengeli_olcutler", "izan_karar_modeli", "macroF1")),
     ("Genel doğruluk, eşikli karar (test) (%)", al(oku("tutarlilik_denetimi.json"), "S1_S2", "tum", "karar_dogruluk_%")),
     ("Yanlış iddiaları yakalama, eşikli (test) (%)", al(oku("esik_analizi.json"), "esik_alarm_en_fazla_30", "yanlis_yakalama")),
     ("Deney 1: platform adı değişince karar değişimi (%)", al(oku("deney1_sonuc.json"), "platform_degisimi_karar_degisim_orani")),
     ("Deney 1: rastgele kelime değişince karar değişimi (%)", al(oku("deney1_sonuc.json"), "rastgele_degisim_karar_degisim_orani")),
     ("Deney 2: İzan gerekçesi (F1)", al(oku("deney2b_sonuc.json"), "skor_duzeltici", "ortalama", "izan")),
     ("Deney 2: standart XAI gerekçesi (F1)", al(oku("deney2b_sonuc.json"), "skor_duzeltici", "ortalama", "standart_xai")),
     ("Deney 3: bültenlerde yakalama, kara kutu (%)", al(oku("deney3_sonuc.json"), "dis_test_sadece_iddia", "yanlis_isaretleme_orani")),
     ("Deney 3: bültenlerde yakalama, İzan (%)", al(oku("deney3_sonuc.json"), "dis_test_iddia_kanit", "yanlis_isaretleme_orani")),
     ("Yanlış alarm, eşiksiz (%)", al(oku("esik_analizi.json"), "standart_karar_argmax", "yanlis_alarm_dogru_iddialarda")),
     ("Yanlış alarm, eşikli (%)", al(oku("esik_analizi.json"), "esik_alarm_en_fazla_30", "yanlis_alarm_dogru_iddialarda")),
     ("Tutarlılık: uyarısız kararlarda doğruluk (%)", al(oku("tutarlilik_denetimi.json"), "S1_S2", "tutarli_uyarisiz", "karar_dogruluk_%")),
     ("Tutarlılık: uyarılı kararlarda hata kaç kat sık", al(oku("tutarlilik_denetimi.json"), "uyarili_kayitlarda_hata_kati")),
     ("Arşiv araması: doğru iddia ilk sırada (%)", al(oku("arsiv_degerlendirme.json"), "sinav", "karma", "ilk1")),
     ("5 bölme ortalaması: İzan gerekçesi (F1)", al(oku("tekrar_ve_hata.json"), "ozet", "gerekce_izan_F1", "ortalama")),
     ("Ek veri (+teyit.org): 5 bölme Makro F1", al(oku("ek_veri.json"), "fctr_arti_ek", "ozet", "esikli_macroF1", "ort")),
     ("Ek veri (+teyit.org): 5 bölme yanlış alarm %", al(oku("ek_veri.json"), "fctr_arti_ek", "ozet", "esikli_yanlis_alarm", "ort")),
     ("BERTurk (iddia + kanıt) Makro F1", al(oku("berturk_sonuc.json"), "berturk_iddia_kanit", "test_macroF1"))]
md = [f"# İzan — koşu {bilgi['kosu']}", "",
      f"Bilgisayar: GPU {bilgi['bilgisayar']['gpu']} · Python {bilgi['bilgisayar']['python']} · rastgelelik tohumu 42", "",
      "## Ana sonuçlar", "", "| Ölçüt | Değer |", "|---|---|"]
md += [f"| {a} | {('—' if d is None else d)} |" for a, d in S]
md += ["", "## Adımlar", "", "| Adım | Başlangıç | Süre (sn) | Durum |", "|---|---|---|---|"]
md += [f"| {a['adim']} | {a['baslangic'][11:19]} | {a['sure_sn']} | {a['durum']} |" for a in bilgi["adimlar"]]
toplam = sum(a["sure_sn"] for a in bilgi["adimlar"])
md += ["", f"Toplam süre: {toplam / 60:.1f} dakika. Her adımın ekran çıktısı loglar/ klasöründedir."]
open(f"{KOSU}/ozet.md", "w", encoding="utf-8").write("\n".join(md))
hatali = [a["adim"] for a in bilgi["adimlar"] if a["durum"] != "tamam"]
print(f"Bitti. Özet: {KOSU}/ozet.md" + (f"\nHATALI ADIMLAR: {', '.join(hatali)} (ayrıntı loglar/ klasöründe)" if hatali else ""))
