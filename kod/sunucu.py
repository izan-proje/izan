"""
sunucu.py: İsteğe bağlı İzan sunucusu (görseldeki yazı ve videodaki konuşma için)

Tarayıcı eklentisi sunucusuz da çalışır. Bu sunucuya bağlanırsa üç işi daha yapar:
metni anlamına göre arar, görseldeki yazıyı okur, videodaki konuşmayı yazıya çevirir.
"""
import base64
import io
import json
import re
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from sklearn.feature_extraction.text import TfidfVectorizer
from araclar import oku, model_ac, arama_metni, gonderi_temizle, gerekce_bul, dil_modeli_ac, anlam_vektorleri

ESIK, AGIRLIK = 0.77, 0.2                                                # etiket eşiği ve harf benzerliğinin payı (arama_ve_uyari.py)
arsiv, secici = oku("arsiv.csv").fillna(""), model_ac("secici")
E5 = dil_modeli_ac("intfloat/multilingual-e5-base")                      # anlam benzerliği modeli
arsiv_metin = arsiv["claim"].map(arama_metni)
arsiv_v = anlam_vektorleri(E5, "passage: " + arsiv_metin)                # arşivdeki her iddianın anlam sayıları
harf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
arsiv_h = harf.fit_transform(arsiv_metin)                                # arşivdeki her iddianın harf parçaları


def parcala(metin):
    """Uzun metni aranacak kısa parçalara böler: metnin başı, tek cümleler ve ardışık iki cümle."""
    metin = re.sub(r"\s+", " ", metin).strip()
    cumleler = [c for c in re.split(r"(?<=[.!?…])\s+", metin) if len(c) >= 15]
    ikililer = [a + " " + b for a, b in zip(cumleler, cumleler[1:])]
    return [p[:300] for p in [metin] + cumleler + ikililer if len(p) >= 20][:80]


def kontrol_et(metin):
    """Metni arşivde arar; yeterince benzeyen doğrulanmış iddia varsa kararını ve gerekçesini döndürür."""
    parcalar = parcala(gonderi_temizle(metin))
    if not parcalar:
        return {"durum": "yok", "okunan_yazi": metin[:400]}
    s = [arama_metni(p) for p in parcalar]
    puan = (1 - AGIRLIK) * (anlam_vektorleri(E5, ["query: " + x for x in s]) @ arsiv_v.T) + AGIRLIK * (harf.transform(s) @ arsiv_h.T).toarray()
    en_iyi = int(puan.max(axis=0).argmax())                              # bütün parçalar içinde en çok benzeyen iddia
    if puan[:, en_iyi].max() < ESIK:                                     # yeterince benzemiyorsa karar uydurma
        return {"durum": "yok", "okunan_yazi": metin[:400]}
    r = arsiv.iloc[en_iyi]
    durum = {"Yanlış": "yanlis", "Doğru": "dogru"}.get(r["etiket"], "karisik")
    return {"durum": durum, "karar": r["etiket"], "benzerlik": round(float(puan[:, en_iyi].max()), 2), "eslesen_iddia": r["claim"],
            "gerekce": gerekce_bul(secici, r["claim"], r["evidence"])[2], "kaynak": r["kaynak"], "tarih": r["tarih"], "adres": r["url"],
            "okunan_yazi": metin[:400]}


def gorseldeki_yazi(dosya):
    """Fotoğraftaki yazıyı okur (Tesseract)."""
    import pytesseract
    from PIL import Image
    gorsel = Image.open(io.BytesIO(dosya)).convert("L")                  # siyah beyaza çevir
    if gorsel.width < 900:                                               # küçük görseli büyüt, yazı daha iyi okunur
        gorsel = gorsel.resize((900, gorsel.height * 900 // gorsel.width))
    return " ".join(pytesseract.image_to_string(gorsel, lang="tur").split())


def videodaki_konusma(adres):
    """Videonun sesini indirir (yt-dlp) ve konuşmayı yazıya çevirir (Whisper)."""
    import whisper
    import yt_dlp
    with tempfile.TemporaryDirectory() as klasor:                        # iş bitince ses dosyası silinir
        with yt_dlp.YoutubeDL({"format": "bestaudio/best", "outtmpl": klasor + "/ses.%(ext)s", "quiet": True}) as indirici:
            ses = indirici.prepare_filename(indirici.extract_info(adres))
        return whisper.load_model("small").transcribe(ses, language="tr")["text"]


class Sunucu(BaseHTTPRequestHandler):
    """Eklentiden gelen istekleri karşılar."""

    def cevapla(self, veri):
        govde = json.dumps(veri, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")             # eklentinin sunucuya bağlanmasına izin ver
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(govde)

    def do_OPTIONS(self):                                                # tarayıcının ön sorusu: bağlanabilir miyim?
        self.cevapla({})

    def do_GET(self):                                                    # eklenti sunucunun açık olup olmadığına bakar
        self.cevapla({"izan": "hazir", "arsiv": len(arsiv)})

    def do_POST(self):
        istek = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            if self.path == "/etiketle":                                 # sayfadaki gönderiler
                self.cevapla({"sonuclar": [{**kontrol_et(m), "metin": m} for m in istek["metinler"][:200]]})
            elif self.path == "/gorsel":                                 # gönderideki fotoğraf
                self.cevapla({"sonuc": kontrol_et(gorseldeki_yazi(base64.b64decode(istek["gorsel"])))})
            elif self.path == "/video":                                  # video bağlantısı
                self.cevapla({"sonuc": kontrol_et(videodaki_konusma(istek["adres"]))})
        except Exception as hata:                                        # okunamayan görsel ya da gizli video
            self.cevapla({"sonuc": {"durum": "yok", "mesaj": str(hata)}, "sonuclar": []})


if __name__ == "__main__":
    print("İzan sunucusu hazır: http://127.0.0.1:8765")
    ThreadingHTTPServer(("127.0.0.1", 8765), Sunucu).serve_forever()     # yalnızca bu bilgisayardan bağlanılır
