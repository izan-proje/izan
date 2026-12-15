"""
urun.py — İZAN UYGULAMASININ TESTİ VE ŞEMALAR
=============================================

AMAÇ
  İzan'ın arşiv aramasını, kullanıcının iddiayı farklı kelimelerle yazdığı
  durumda sınar: doğru iddiayı bulabiliyor mu, iddia arşivde yokken yanlış
  bir iddiayla eşleştiriyor mu, bir kontrol kaç saniye sürüyor? Ayrıca
  rapordaki iki şemayı (araştırma akışı ve İzan'ın çalışma akışı) çizer.

BASİTÇE ANLATIRSAK
  Kütüphaneciye kitabın adını değil, konusunu anlatıp doğru kitabı bulup
  bulamadığına bakıyoruz.

NASIL SINANIR?
  Sorgu olarak doğrulayıcı özetinin ilk cümlesi kullanılır (iddiadan farklı
  kelimelerle yazılmış). Sorguların yarısı modeller.py'de arama ayarlarını
  seçmek için kullanıldı; burada YALNIZCA diğer yarısı (sınav yarısı) ölçülür.

NE GİRER?
  veri/fctr_temiz.csv, veri/arsiv.csv, veri/arsiv_vektorleri.npy, cikti/modeller/ayarlar.json

NE ÇIKAR?
  cikti/sonuclar/urun.json
  Şekiller: urun_arsiv_arama, sema_arastirma_akisi, sema_izan

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py urun
"""
import time
import numpy as np
from matplotlib.patches import FancyBboxPatch
from ortak import (VERI, VURGU, GRI, KOYU, YAZI, oku, ayarlar, arsiv_sorgulari, arama_puanlari, arama_olc, json_yaz,
                   sekil_hazirla, sekil_kaydet, virgul)

fctr, arsiv = oku("fctr"), oku("arsiv"); V = np.load(f"{VERI}/arsiv_vektorleri.npy"); A = ayarlar()
sor, hed = arsiv_sorgulari(fctr)
B_anlam, B_kar = arama_puanlari(sor, arsiv["claim"], V)
kopya = (V[hed] @ V.T) >= 0.85
sinav = ~(np.random.default_rng(0).random(len(hed)) < 0.5)            # modeller.py'deki ayar yarısının tersi
w, t = A["arama_agirlik"], A["arama_esigi"]; B_karma = (1 - w) * B_anlam + w * B_kar
sonuc = {"sorgu_sayisi": int(len(hed)), "sinav_n": int(sinav.sum()), "agirlik": w, "esik": t, "sinav": {}}
for ad, B in [("anlam", B_anlam), ("karakter", B_kar), ("karma", B_karma)]:
    sonuc["sinav"][ad] = {k: round(100 * v, 1) for k, v in arama_olc(B, kopya, sinav, t if ad == "karma" else None).items()}
sonuc["sinav"]["anlam_esik_0_70"] = {k: round(100 * v, 1) for k, v in arama_olc(B_anlam, kopya, sinav, 0.70).items()}
esikler = np.round(np.arange(0.20, 0.96, 0.025), 3)
sonuc["karma_esik_egrisi"] = [{"esik": float(e), **{k: round(100 * v, 1) for k, v in arama_olc(B_karma, kopya, sinav, e).items() if k.endswith("kabul")}} for e in esikler]

from izan_cekirdek import Izan
iz = Izan(); bas = time.time()
for s in sor[:50]: iz.kontrol_et(s)
sonuc["ortalama_sure_sn"] = round((time.time() - bas) / 50, 3)
print(sonuc["sinav"], "| süre:", sonuc["ortalama_sure_sn"], "sn")
json_yaz("urun", sonuc)

# ---------------- Şekiller ----------------
plt = sekil_hazirla()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
ad_tr = {"anlam": "Anlam\naraması", "karakter": "Karakter\naraması", "karma": "Karma arama\n(İzan)"}
b = axes[0].bar(list(ad_tr.values()), [sonuc["sinav"][k]["ilk1"] for k in ad_tr], color=[GRI, GRI, VURGU], width=0.55)
for r in b: axes[0].text(r.get_x() + r.get_width() / 2, r.get_height(), f"%{r.get_height():.1f}".replace(".", ","), ha="center", va="bottom", fontsize=9)
axes[0].set_ylabel("Doğru iddia ilk sırada (%)"); axes[0].set_ylim(0, 100); axes[0].set_title("Farklı kelimelerle yazılmış sorguda doğru iddiayı bulma", fontsize=10)
x = [e["esik"] for e in sonuc["karma_esik_egrisi"]]
axes[1].plot(x, [e["dogru_kabul"] for e in sonuc["karma_esik_egrisi"]], color=VURGU, lw=2, label="Doğru eşleşme (iddia arşivde varken)")
axes[1].plot(x, [e["yanlis_kabul"] for e in sonuc["karma_esik_egrisi"]], color=GRI, lw=2, label="Yanlış eşleşme (iddia arşivde yokken)")
axes[1].axvline(t, color="#333333", lw=1, ls="--"); axes[1].text(t + 0.01, 62, f"seçilen eşik: {t:.2f}".replace(".", ","), fontsize=8.5)
axes[1].set_xlabel("Karma benzerlik eşiği"); axes[1].set_ylabel("Sorgu oranı (%)"); axes[1].set_ylim(0, 100)
axes[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.0)); axes[1].set_title("Eşik seçimi: yanlış eşleşmeyi sınırlamak", fontsize=10)
for a in axes: a.yaxis.grid(True, color="#eeeeee"); a.set_axisbelow(True)
axes[1].xaxis.set_major_formatter(virgul("{:.1f}"))
sekil_kaydet(fig, "urun_arsiv_arama")

def kutu(ax, x, y, w, h, metin, renk, yazi="white", boyut=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=renk, ec="none"))
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", color=yazi, fontsize=boyut, linespacing=1.35)
def ok(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.3, shrinkA=2, shrinkB=2))
ACIK = "#cfd8e3"

fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")
kutu(ax, 0.1, 2.9, 2.2, 1.2, "FCTR veri seti\n3238 doğrulanmış iddia\n(3 doğrulama kuruluşu)", ACIK, YAZI)
kutu(ax, 0.1, 0.9, 2.2, 1.2, "Resmî dezenformasyon\nbültenleri\n(dış test + arşiv)", ACIK, YAZI)
deneyler = [("Deney 1 — Kısayol\nKara kutu kopya\nçekiyor mu?", 3.55), ("Deney 2 — Gerekçe\nUzmanla örtüşüyor mu?", 2.55),
            ("Deney 3 — Karar\nGenelleme, yanlış alarm,\nuyarı", 1.55), ("Deney 4 — İnsan\nMedya okuryazarlığını\ngüçlendiriyor mu?", 0.55)]
for metin, y in deneyler:
    kutu(ax, 3.2, y, 2.6, 0.85, metin, VURGU, boyut=8.8); ok(ax, 2.3, 3.5 if y > 2 else 1.5, 3.2, y + 0.42); ok(ax, 5.8, y + 0.42, 6.7, 2.35)
kutu(ax, 6.7, 1.75, 1.6, 1.2, "Sağlamlık\nkontrolleri\n(5 bölme, sızıntı,\nablasyon)", ACIK, YAZI, 8.8)
kutu(ax, 8.6, 1.75, 1.3, 1.2, "Ürün\nİZAN", KOYU, boyut=11); ok(ax, 8.3, 2.35, 8.6, 2.35)
ax.set_title("Araştırma tasarımı: dört deney, bir ürün", fontsize=12)
sekil_kaydet(fig, "sema_arastirma_akisi")

fig, ax = plt.subplots(figsize=(10, 5.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
for y, m in [(3.9, "Metin\n(iddia)"), (2.75, "Fotoğraf\n→ Türkçe OCR"), (1.6, "Video / ses\n→ Whisper")]:
    kutu(ax, 0.1, y, 1.8, 0.9, m, ACIK, YAZI); ok(ax, 1.9, y + 0.45, 2.4, 3.2)
kutu(ax, 2.4, 2.75, 1.7, 0.9, "İddia metni", GRI); ok(ax, 4.1, 3.2, 4.6, 3.2)
kutu(ax, 4.6, 2.75, 1.9, 0.9, "Anlam + karakter\nbenzerliği", VURGU)
kutu(ax, 4.6, 4.05, 1.9, 0.9, f"Arşiv\n{len(arsiv)} doğrulanmış iddia", ACIK, YAZI, 8.8); ok(ax, 5.55, 4.05, 5.55, 3.65)
kutu(ax, 7.0, 3.9, 2.9, 1.1, "Eşleşme var:\ndoğrulayıcıların kararı\n+ \"Aynı iddia mı?\" onayı", VURGU, boyut=8.8)
kutu(ax, 7.0, 1.5, 2.9, 1.1, "Eşleşme yok:\nkullanıcının haber metni\n→ İzan karar modeli + uyarı", GRI, boyut=8.8)
ok(ax, 6.5, 3.35, 7.0, 4.3); ok(ax, 6.5, 3.0, 7.0, 2.2)
kutu(ax, 4.0, 0.2, 5.9, 1.0, "Gerekçe seçici kanıttaki gerekçe cümlesini SARI ile işaretler\nÖğrenme modunda önce kullanıcı karar verir", KOYU, boyut=8.8)
ok(ax, 9.6, 3.9, 9.6, 1.2); ok(ax, 8.45, 1.5, 8.45, 1.2)
ax.set_title("İzan nasıl çalışır?", fontsize=12)
sekil_kaydet(fig, "sema_izan")
