"""
izan_uygulama.py  —  İZAN WEB UYGULAMASI
========================================

AMAÇ (bu dosya ne işe yarar?)
  İzan'ı tarayıcıda açılan bir uygulama olarak başlatır: iddia, haber metni,
  fotoğraf ve video kabul eder; fotoğraftaki yazıyı ve videodaki konuşmayı
  okur; sonucu gerekçesiyle gösterir. "Önce ben karar vereyim" modunda İzan
  kararını saklar, yalnızca kanıtı gösterir; kullanıcı kendi kararını verdikten
  sonra İzan'ın kararını açar (öğrenme modu, Deney 4'teki D grubu).

BASİTÇE ANLATIRSAK
  İzan'ın vitrini. Kullanıcının gördüğü ekran burası; arka plandaki bütün
  işi izan_cekirdek.py yapar.

NE GİRER? (girdi)
  - Kullanıcının girdileri (metin, fotoğraf, video)
  - veri/ altındaki arşiv ve cikti/modeller/ altındaki modeller

NE ÇIKAR? (çıktı)
  - Paylaşılabilir bir web adresi (...gradio.live)

NASIL ÇALIŞTIRILIR?
  python kod/izan_uygulama.py   (Colab defterinin son hücresi)

AYRINTILAR
  Colab'da calistirinca paylasilabilir bir web adresi verir.
  Girdi turleri:
    - Metin: iddiayi yazin ya da gonderiyi yapistirin (Izan cumle cumle arar)
    - Fotograf: gorseldeki yazi Turkce metin tanima (OCR) ile okunur; ayrica
      fotograf bilgisi (EXIF) ve tersine gorsel arama baglantilari gosterilir
    - Video/ses: konusma Whisper ile yaziya dokulur; videodan anahtar kareler
      cikarilir ve her kare icin tersine gorsel arama baglantilari verilir
    - "Internette ara" secenegi (deneysel): arsivde yoksa internette kanit arar
  Izan, gorselin ya da videonun KENDISININ sahte/eski/yapay zeka uretimi olup
  olmadigina karar vermez; kullaniciyi bunu kontrol edebilecegi araclara goturur.
"""
import os, sys, html
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gradio as gr
from izan_cekirdek import Izan, IzanGorsel, html_olustur, gorsel_html, kanit_html, karsilastirma_html
from izan_web import anahtar_kareler, tersine_arama_baglantilari, fotograf_bilgisi

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- 1) İzan'ı ve görsel kontrolü bir kez yükle ----------------
izan = Izan()
izan_gorsel = IzanGorsel()   # görsel arşiv Colab'da gorsel.py ile oluşturulur
_whisper = None

# ---------------- 2) Fotoğraf ve videodan metin çıkaran yardımcılar ----------------
def gorselden_yazi(yol):
    import pytesseract
    from PIL import Image
    return " ".join(pytesseract.image_to_string(Image.open(yol), lang="tur").split())

def videodan_yazi(yol):
    global _whisper
    import whisper
    if _whisper is None:
        _whisper = whisper.load_model("small")   # GPU varsa otomatik kullanir
    return _whisper.transcribe(yol, language="tr")["text"].strip()

def herkese_acik_adres(yol, istek):
    """Colab'daki paylasim adresi uzerinden dosyanin herkese acik adresi (tersine arama icin gerekli)."""
    if istek is None:
        return None
    host = istek.headers.get("host", "")
    if "gradio.live" not in host:
        return None
    return f"https://{host}/gradio_api/file={yol}"

def baglanti_html(yollar, istek):
    satirlar = []
    for i, y in enumerate(yollar, 1):
        url = herkese_acik_adres(y, istek)
        if url:
            b = tersine_arama_baglantilari(url)
            satirlar.append(f"<li>Görsel {i}: " + " · ".join(f"<a href='{html.escape(v)}' target='_blank'>{k}</a>" for k, v in b.items()) + "</li>")
    if not satirlar:
        return ("<p style='font-size:13px;color:#555'>Tersine görsel arama: görseli/kareyi indirip "
                "<a href='https://lens.google.com' target='_blank'>Google Lens</a>, "
                "<a href='https://yandex.com/images' target='_blank'>Yandex Görsel</a> ya da "
                "<a href='https://tineye.com' target='_blank'>TinEye</a> sayfasına sürükleyin. "
                "Görüntünün ilk ne zaman ve nerede yayımlandığına bakın.</p>")
    return ("<p style='font-size:13px;color:#555'><b>Tersine görsel arama</b> — görüntü daha önce başka bir olay için "
            "yayımlanmış mı? Tıklayın ve ilk yayım tarihine bakın:</p><ul style='font-size:13px'>" + "".join(satirlar) + "</ul>")

# ---------------- 3) Kullanıcı "Kontrol et"e basınca çalışan ana fonksiyon ----------------
def calistir(iddia, haber_metni, gorsel, video, web, once_sen=False, istek: gr.Request = None):
    notlar, kareler, gorsel_bilgi = [], [], ""
    iddia = (iddia or "").strip()
    if gorsel:
        notlar.append(fotograf_bilgisi(gorsel))
        gorsel_bilgi = baglanti_html([gorsel], istek)
        if not iddia:
            okunan = gorselden_yazi(gorsel)
            if len(okunan) < 15:
                return ("<p>Görselde okunabilir bir yazı bulunamadı. Bu görselle birlikte ne iddia ediliyor? "
                        "Gönderideki açıklamayı <b>İddia</b> kutusuna yazın.</p>" + gorsel_bilgi), "\n".join(notlar), [], None, gr.update(visible=False)
            iddia = okunan; notlar.append(f"Görselden okunan yazı: “{okunan[:300]}”")
    if video:
        kareler = anahtar_kareler(video)
        gorsel_bilgi += baglanti_html(kareler, istek)
        if not iddia:
            iddia = videodan_yazi(video); notlar.append(f"Videodaki konuşmanın yazıya dökümü: “{iddia[:300]}”")
    if not iddia:
        return "<p>Lütfen bir iddia yazın ya da fotoğraf/video yükleyin.</p>", "", [], None, gr.update(visible=False)
    sonuc = izan.kontrol_et(iddia, haber_metni, web=web)
    gorsel_sonuc = ""
    if gorsel:
        gorsel_sonuc += gorsel_html(izan_gorsel.kontrol(gorsel, iddia), "Bu görsel")
    for n, k in enumerate(kareler, 1):
        gorsel_sonuc += gorsel_html(izan_gorsel.kontrol(k, iddia), f"Videonun {n}. karesi")
    if once_sen and sonuc.get("karar") is not None:
        # Öğrenme modu: karar gizli; kullanıcı önce kendi kararını verir
        sonuc["_ek"] = gorsel_sonuc + gorsel_bilgi
        return kanit_html(sonuc), "\n".join(notlar), kareler, sonuc, gr.update(visible=True)
    return gorsel_sonuc + html_olustur(sonuc) + gorsel_bilgi, "\n".join(notlar), kareler, None, gr.update(visible=False)


def karari_ac(tahmin, sonuc):
    """Öğrenme modunda kullanıcı kararını verince İzan'ın kararını ve geri bildirimi gösterir."""
    if not sonuc:
        return gr.update(), gr.update(visible=False)
    if not tahmin:
        return kanit_html(sonuc) + "<p style='font-family:sans-serif;color:#791F1F'>Önce kendi kararınızı seçin.</p>", gr.update(visible=True)
    return karsilastirma_html(tahmin, sonuc) + sonuc.get("_ek", "") + html_olustur(sonuc), gr.update(visible=False)

# ---------------- 4) Ekran tasarımı (kutular, düğmeler, örnekler) ----------------
with gr.Blocks(title="İzan") as uygulama:
    gr.Markdown("## İzan — gerekçesini gösteren yanlış bilgi kontrolü\n"
                "İzan önce daha önce doğrulanmış iddialardan oluşan arşivinde arar. "
                "Kararı körü körüne kabul etmeyin: sarı ile işaretlenen gerekçeyi ve kaynağı okuyun.")
    with gr.Row():
        with gr.Column():
            iddia = gr.Textbox(label="İddia", placeholder="Hatay'da baraj patladı", lines=2)
            metin = gr.Textbox(label="Haber metni (isteğe bağlı)", lines=4,
                               placeholder="İddiayla ilgili bulduğunuz bir haberi buraya yapıştırırsanız İzan onu kanıt olarak okur.")
            gorsel = gr.Image(label="Fotoğraf / ekran görüntüsü (isteğe bağlı)", type="filepath")
            video = gr.File(label="Video ya da ses (isteğe bağlı)", file_types=["video", "audio"], type="filepath")
            web = gr.Checkbox(label="Arşivde yoksa internette ara (deneysel, internet gerekir)", value=False)
            once_sen = gr.Checkbox(label="Önce ben karar vereyim (öğrenme modu: İzan önce yalnızca kanıtı gösterir)", value=False)
            dugme = gr.Button("Kontrol et", variant="primary")
        with gr.Column():
            cikti = gr.HTML()
            with gr.Group(visible=False) as tahmin_kutusu:
                tahmin = gr.Radio(["Doğru", "Yanlış", "Emin değilim"], label="Kanıtı okudunuz. Sizce bu iddia:")
                ac = gr.Button("İzan'ın kararını göster")
            durum = gr.State(None)
            okunan = gr.Textbox(label="Görsel/videodan okunan bilgiler", interactive=False, lines=3)
            galeri = gr.Gallery(label="Videodan çıkarılan anahtar kareler", columns=3, height="auto")
    dugme.click(calistir, [iddia, metin, gorsel, video, web, once_sen], [cikti, okunan, galeri, durum, tahmin_kutusu])
    ac.click(karari_ac, [tahmin, durum], [cikti, tahmin_kutusu])

# ---------------- 5) Uygulamayı başlat ve paylaşılabilir adres al ----------------
if __name__ == "__main__":
    import tempfile
    # Colab'da paylasilabilir adres icin share=True; kendi bilgisayarinizda IZAN_PAYLAS=0 yapabilirsiniz
    uygulama.launch(share=os.environ.get("IZAN_PAYLAS", "1") == "1", server_port=int(os.environ.get("IZAN_PORT", "7860")),
                    allowed_paths=[tempfile.gettempdir()])
