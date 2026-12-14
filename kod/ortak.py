"""
ortak.py  —  ORTAK YARDIMCI FONKSİYONLAR
========================================

AMAÇ (bu dosya ne işe yarar?)
  Bütün dosyaların kullandığı küçük yardımcı fonksiyonları tek yerde toplar:
  Türkçe küçük harf, metni cümlelere bölme, kelime örtüşmesi (F1) ve arama
  için metni aynı biçime getirme.

BASİTÇE ANLATIRSAK
  Bir alet çantası gibi düşün: her dosya aynı tornavidayı kullansın diye
  aletleri tek çantada tutuyoruz. Böylece her yerde aynı şekilde çalışırlar.

NE GİRER? (girdi)
  - Diğer dosyaların verdiği metinler

NE ÇIKAR? (çıktı)
  - Hiçbir dosya üretmez; fonksiyonları diğer dosyalar çağırır

NASIL ÇALIŞTIRILIR?
  Tek başına çalıştırılmaz; diğer dosyalar içeri aktarır (import).

AYRINTILAR
  Kaydedilen modeller bu fonksiyonlara ihtiyac duydugu icin tek bir yerde tutuyoruz.
"""
import re

# Türkçede büyük I'nın küçüğü ı, büyük İ'nin küçüğü i'dir; Python bunu kendiliğinden bilmez.
def tr_kucuk(s):
    """Turkce kucuk harf: I->ı, İ->i. Python'un lower() fonksiyonu Turkcede hata yapar."""
    return str(s).replace("I", "ı").replace("İ", "i").lower()

# Kanıt metnini cümlelere ayırır; gerekçe her zaman bir cümle olarak seçilir.
def cumlelere_bol(metin, maks=40):
    """Metni cumlelere ayirir; veri setindeki bosluksuz birlesmis cumleleri de ayirir."""
    p = re.split(r'(?<=[.!?])\s*(?=[A-ZÇĞİÖŞÜ“"])', str(metin))
    return [x.strip() for x in p if len(x.strip()) > 20][:maks]

# Bir metnin kelime kümesi (3 harften kısa kelimeler sayılmaz).
def kelimeler(s):
    return set(w for w in re.findall(r"\w+", tr_kucuk(s)) if len(w) > 2)

# İki kelime kümesinin ne kadar örtüştüğünü 0 ile 1 arasında puanlar.
def f1(A, B):
    """Iki kelime kumesinin ortusme F1 skoru (0 = hic ortak kelime yok, 1 = ayni)."""
    if not A or not B:
        return 0.0
    k = len(A & B)
    return 0.0 if k == 0 else 2 * k / (len(A) + len(B))

# Arşiv aramasında iki tarafı aynı biçime getirir ki küçük yazım farkları eşleşmeyi bozmasın.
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
