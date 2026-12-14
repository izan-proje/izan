"""
izan_web.py  -  IZAN'IN INTERNET VE GORSEL ARACLARI (deneysel)
==============================================================
Bu dosyadaki ozellikler internet baglantisi ister (Colab'da calisir).

1) INTERNETTEN KANIT ARAMA: Iddia arsivde yoksa Izan internette kanit arar.
   Once dogrulama kuruluslarinin sitelerinde, sonra genel aramada arar.
   Buldugu her sayfanin KAYNAK TURUNU belirler:
     - Dogrulama kurulusu (ör. teyit.org, dogrulukpayi.com, dogrula.org)
     - Resmi kurum (.gov.tr, .gov, uluslararasi kuruluslar)
     - Universite (.edu.tr, .edu)
     - Ansiklopedi (Vikipedi)
     - Dogrulanmamis kaynak (digerleri) -> kullanici UYARILIR
   Guvenilir kaynak varsa ona oncelik verilir. Sayfanin ana metni cikarilir ve
   Izan'in karar modeli ile gerekce secicisine verilir. Kaynak baglantisi
   her zaman gosterilir: karar kullanicinin kontrolundedir.

2) VIDEODAN ANAHTAR KARELER: Profesyonel dogrulayicilarin yaptigi gibi,
   videodaki sahne degisimlerinden onemli kareler cikarilir.

3) TERSINE GORSEL ARAMA BAGLANTILARI: Her fotograf/kare icin Google Lens,
   Yandex, Bing ve TinEye'da tek tikla arama. Kullanici goruntunun ilk ne
   zaman, nerede yayimlandigini gorur ("eski goruntu yeni diye paylasilmis mi?").
   Izan goruntunun sahte olup olmadigina KENDISI karar vermez.

4) FOTOGRAF BILGISI (EXIF): Dosyada cekim tarihi / konum bilgisi varsa gosterilir.
   Sosyal medya bu bilgiyi cogu zaman siler; o durumda "bilgi yok" denir.
"""
import os, re, glob, subprocess, tempfile
from urllib.parse import urlparse, quote

DOGRULAMA = ["teyit.org", "dogrulukpayi.com", "dogrula.org", "aa.com.tr/tr/teyithatti", "malumatfurus.org"]
ULUSLARARASI = ["who.int", "un.org", "unicef.org", "europa.eu", "nasa.gov", "usgs.gov"]


def kaynak_turu(url):
    """Bir web sayfasinin kaynak turunu ve guvenilirlik onceligini dondurur (dusuk sayi = once)."""
    u = url.lower(); alan = urlparse(u).netloc.replace("www.", "")
    if any(d in u for d in DOGRULAMA):
        return "Doğrulama kuruluşu", 0
    if alan.endswith(".gov.tr") or alan.endswith(".gov") or any(alan.endswith(d) for d in ULUSLARARASI):
        return "Resmî kurum", 1
    if alan.endswith(".edu.tr") or alan.endswith(".edu"):
        return "Üniversite", 2
    if alan.endswith("wikipedia.org"):
        return "Ansiklopedi", 3
    return "Doğrulanmamış kaynak", 9


def web_kanit_ara(iddia, en_fazla=8):
    """
    Iddia icin internette kanit sayfalari arar. Her sonuc:
    {"url", "baslik", "tur", "oncelik", "metin"} biciminde dondurulur.
    Internet yoksa ya da arama basarisiz olursa bos liste doner (uygulama cokmez).
    """
    try:
        from ddgs import DDGS
        import trafilatura
    except ImportError:
        return []
    sorgular = [f"{iddia} site:teyit.org OR site:dogrulukpayi.com OR site:dogrula.org",
                f"{iddia} doğru mu"]
    bulunan, gorulen = [], set()
    try:
        with DDGS() as ara:
            for q in sorgular:
                for r in ara.text(q, region="tr-tr", max_results=en_fazla):
                    url = r.get("href") or r.get("url")
                    if not url or url in gorulen:
                        continue
                    gorulen.add(url)
                    tur, oncelik = kaynak_turu(url)
                    bulunan.append({"url": url, "baslik": r.get("title", ""), "tur": tur, "oncelik": oncelik})
    except Exception as hata:
        print("Arama yapilamadi:", hata)
        return []
    bulunan.sort(key=lambda x: x["oncelik"])
    sonuc = []
    for b in bulunan[:en_fazla]:
        try:
            html = trafilatura.fetch_url(b["url"])
            metin = trafilatura.extract(html, include_comments=False, include_tables=False) if html else None
        except Exception:
            metin = None
        if metin and len(metin) > 300:
            b["metin"] = " ".join(metin.split())[:8000]
            sonuc.append(b)
        if len(sonuc) >= 3:
            break
    return sonuc


def anahtar_kareler(video_yolu, en_fazla=6):
    """ffmpeg ile videodaki sahne degisimlerinden anahtar kareler cikarir; yoksa esit aralikla alir."""
    klasor = tempfile.mkdtemp(prefix="izan_kare_")
    komut = ["ffmpeg", "-loglevel", "error", "-i", video_yolu, "-vf", "select='gt(scene,0.3)',scale=640:-1",
             "-vsync", "vfr", "-frames:v", str(en_fazla), f"{klasor}/kare_%02d.jpg"]
    subprocess.run(komut, check=False)
    kareler = sorted(glob.glob(f"{klasor}/kare_*.jpg"))
    if len(kareler) < 2:   # sahne degisimi az ise her 3 saniyede bir kare
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", video_yolu, "-vf", "fps=1/3,scale=640:-1",
                        "-frames:v", str(en_fazla), f"{klasor}/esit_%02d.jpg"], check=False)
        kareler = sorted(glob.glob(f"{klasor}/*.jpg"))
    return kareler


def tersine_arama_baglantilari(herkese_acik_url):
    """Gorselin herkese acik adresi verilirse tersine gorsel arama baglantilarini dondurur."""
    u = quote(herkese_acik_url, safe="")
    return {
        "Google Lens": f"https://lens.google.com/uploadbyurl?url={u}",
        "Yandex": f"https://yandex.com/images/search?rpt=imageview&url={u}",
        "Bing": f"https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:{u}",
        "TinEye": f"https://tineye.com/search?url={u}",
    }


def fotograf_bilgisi(yol):
    """EXIF icindeki cekim tarihi, cihaz ve konum bilgisinin olup olmadigini okur."""
    try:
        from PIL import Image
        ex = Image.open(yol).getexif()
        tarih = ex.get(36867) or ex.get(306)
        try:
            alt = ex.get_ifd(0x8769)
            tarih = alt.get(36867) or tarih
        except Exception:
            pass
        cihaz = " ".join(str(x) for x in [ex.get(271), ex.get(272)] if x)
        konum = bool(ex.get_ifd(0x8825)) if hasattr(ex, "get_ifd") else False
        if not (tarih or cihaz or konum):
            return "Fotoğrafın içinde çekim bilgisi yok (sosyal medya bu bilgiyi genellikle siler)."
        parcalar = []
        if tarih: parcalar.append(f"çekim tarihi: {tarih}")
        if cihaz: parcalar.append(f"cihaz: {cihaz}")
        parcalar.append("konum bilgisi: var" if konum else "konum bilgisi: yok")
        return "Fotoğraf bilgisi — " + ", ".join(parcalar)
    except Exception:
        return "Fotoğraf bilgisi okunamadı."
