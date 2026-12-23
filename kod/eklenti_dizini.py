"""
eklenti_dizini.py: Arşivi, eklentinin ve telefonun kullandığı tek dosyaya çevirir

Eklenti ve telefon sayfası hiçbir sunucuya bağlanmadan çalışır. Bunun için her doğrulanmış
iddianın kararı, gerekçesi ve kaynağı arsiv_dizin.json dosyasına yazılır.
"""
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from araclar import oku, model_ac, arama_metni, kucuk_harf, gerekce_bul, ANA

arsiv, secici = oku("arsiv.csv").fillna(""), model_ac("secici")

# ---------- 1) Harf parçalarının önemi: az görülen parça daha ayırt edicidir ----------
harf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2).fit(arsiv["claim"].map(arama_metni))
onem = {parca: round(float(harf.idf_[no]), 4) for parca, no in harf.vocabulary_.items()}

# ---------- 2) Dolandırıcılıkla ilgili iddialar ayrıca işaretlenir ----------
YAZIDA = re.compile(r"dolandırıc|oltalama|kimlik avı|phishing|kişisel bilgi", re.IGNORECASE)
IDDIADA = re.compile(r"bedava|ücretsiz|hediye|çekiliş|kampanya|destek|yardım|iade|başvur|hisse|kripto|sanal para|uygun fiyat|indirim|"
                     r"kazan|numara|sms|hesab|bilet|sattığı|satış|dağıt|vereceği|ödeme|\btl\b")

# ---------- 3) Her iddia için bir kayıt ----------
kayitlar = []
for _, r in arsiv.iterrows():
    _, _, gerekce = gerekce_bul(secici, r["claim"], r["evidence"])       # gösterilecek iki cümle
    karar = {"Yanlış": "yanlis", "Doğru": "dogru"}.get(r["etiket"], "karisik")
    dolandiricilik = karar != "dogru" and bool(YAZIDA.search(r["evidence"])) and bool(IDDIADA.search(kucuk_harf(r["claim"])))
    kayitlar.append([r["claim"], karar, gerekce, r["kaynak"], r["tarih"], r["url"], int(dolandiricilik)])

dizin = {"surum": "2026-12", "esik": 0.36, "ngram": [3, 5], "idf": onem,  # eşik: arama_ve_uyari.py'de seçildi
         "alanlar": ["iddia", "durum", "gerekce", "kaynak", "tarih", "adres", "dolandiricilik"], "kayit": kayitlar}
with open(ANA + "/eklenti/arsiv_dizin.json", "w", encoding="utf-8") as dosya:
    json.dump(dizin, dosya, ensure_ascii=False, separators=(",", ":"))   # boşluksuz yazınca dosya küçülür
print(len(kayitlar), "iddia eklenti/arsiv_dizin.json dosyasına yazıldı.")
