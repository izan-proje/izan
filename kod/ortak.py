"""ortak.py - Butun dosyalarin kullandigi ortak yardimci fonksiyonlar.
Kaydedilen modeller bu fonksiyonlara ihtiyac duydugu icin tek bir yerde tutuyoruz."""
import re

def tr_kucuk(s):
    """Turkce kucuk harf: I->ı, İ->i. Python'un lower() fonksiyonu Turkcede hata yapar."""
    return str(s).replace("I", "ı").replace("İ", "i").lower()

def cumlelere_bol(metin, maks=40):
    """Metni cumlelere ayirir; veri setindeki bosluksuz birlesmis cumleleri de ayirir."""
    p = re.split(r'(?<=[.!?])\s*(?=[A-ZÇĞİÖŞÜ“"])', str(metin))
    return [x.strip() for x in p if len(x.strip()) > 20][:maks]

def kelimeler(s):
    return set(w for w in re.findall(r"\w+", tr_kucuk(s)) if len(w) > 2)

def f1(A, B):
    """Iki kelime kumesinin ortusme F1 skoru (0 = hic ortak kelime yok, 1 = ayni)."""
    if not A or not B:
        return 0.0
    k = len(A & B)
    return 0.0 if k == 0 else 2 * k / (len(A) + len(B))

def arama_metni(s):
    """
    Arsiv aramasi icin metni ayni bicime getirir. Arsivdeki iddialar "... iddiasi"
    diye biter, kullanicinin gonderisi ise "Hatay'da baraj patladi!" gibidir.
    Bu bicim farklari anlam benzerligini dusurur; bu yuzden iki tarafa da ayni
    islemi uygulariz: kesme isaretlerini birlestir, sondaki noktalama ve
    "iddiasi" kelimesini at, Turkce kucuk harfe cevir.
    """
    s = str(s).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').strip()
    s = re.sub(r"[\s.!?…:;,]+$", "", s)
    s = re.sub(r"\s*(iddiası|iddiaları|İddiası|İddiaları)$", "", s)
    s = re.sub(r'^["\s]+|["\s]+$', "", s)
    return tr_kucuk(s)
