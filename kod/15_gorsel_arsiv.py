"""
15_gorsel_arsiv.py  —  GÖRSEL PARMAK İZİ ARŞİVİ (DENEY 5 VE 6)
==============================================================

AMAÇ (bu dosya ne işe yarar?)
  Doğrulama yazılarındaki görsellerin parmak izlerini çıkarır (görsellerin
  kendisi saklanmaz). Bozulmuş görselleri doğru iddiayla eşleştirebiliyor mu
  (Deney 5) ve görsel iddiayla uyuşuyor mu (Deney 6), ölçer.

BASİTÇE ANLATIRSAK
  Bir fotoğraf sıkıştırılsa, kırpılsa, üzerine yazı yazılsa bile onu
  tanıyabilir miyiz? Parmak izi gibi: kişinin elleri kirli olsa da izi
  tanınır.

NE GİRER? (girdi)
  - veri/fctr.csv
  - İnternet: doğrulama yazılarındaki görseller

NE ÇIKAR? (çıktı)
  - cikti/gorsel_arsiv.csv
  - cikti/gorsel_vektorleri.npy
  - cikti/deney5_gorsel_sonuc.json
  - cikti/sekiller/ek_gorsel_*.png

NASIL ÇALIŞTIRILIR?
  python kod/15_gorsel_arsiv.py   (internet gerekir; Colab defteri, adım 11)

AYRINTILAR
  FIKIR: Yanlis bilgi yayan gorsellerin onemli bir kismi YENI degildir; eski bir
  goruntu "bugun cekildi" diye yeniden paylasilir. Dogrulayicilar bu gorselleri
  daha once incelemis ve curutmustur. Izan bu curutulmus gorsellerin "parmak
  izlerini" saklarsa, yeni yuklenen bir gorselin daha once curutulup
  curutulmedigini OTOMATIK olarak bulabilir.

  ADIMLAR:
   1) ARSIVI KURMAK: FCTR'deki her dogrulama makalesinin sayfasina gidilir
      (sitenin robot kurallarina uyularak, istekler arasinda bekleyerek).
      Makaledeki gorseller indirilir; kucuk simgeler/logolar elenir.
   2) PARMAK IZI: Her gorselden iki parmak izi cikarilir:
        - Algisal ozet (pHash): gorselin kaba yapisini 64 bitlik bir sayiya
          cevirir; sikistirma ve boyut degisimine dayaniklidir.
        - CLIP vektoru: yapay zeka modelinin gorselin "anlamini" 512 sayiyla
          ozetlemesi; kirpma ve yazi eklemeye daha dayaniklidir.
      Gorsellerin KENDISI saklanmaz (telif); yalnizca parmak izleri ve hangi
      iddiaya ait olduklari saklanir.
   3) DENEY 5 - SAGLAMLIK: Sosyal medyada gorseller kirpilir, sikistirilir,
      uzerine yazi eklenir, ekran goruntusu alinir. Arsivdeki gorsellere bu
      bozulmalar bilgisayarla uygulanir ve Izan'in bozulmus gorseli dogru
      iddiayla eslestirip eslestiremedigi olculur. Esik degeri gorsellerin
      yarisinda secilir, sonuc diger yarida raporlanir.
      "Arsivde yok" durumu icin: gorselin kendi iddiasi arsivden cikarilmis gibi
      en iyi baska eslesmeye bakilir; esigi gecerse YANLIS ESLESMEDIR.

  KULLANIM:
    python kod/15_gorsel_arsiv.py                 # Colab: internetten indir + deney
    python kod/15_gorsel_arsiv.py --sinir 200     # once 200 makaleyle hizli deneme
    python kod/15_gorsel_arsiv.py --yerel KLASOR   # internetsiz test (klasordeki gorsellerle)
"""
import sys, os, re, io, json, time, argparse, random, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
import imagehash

ap = argparse.ArgumentParser()
ap.add_argument("--sinir", type=int, default=None, help="En fazla kac makale taransin")
ap.add_argument("--yerel", type=str, default=None, help="Internetsiz test: bu klasordeki gorselleri arsiv say")
ap.add_argument("--bekleme", type=float, default=1.0, help="Istekler arasi bekleme (saniye)")
arg = ap.parse_args()
C = f"{KOK}/cikti"; os.makedirs(C, exist_ok=True)
GECICI = tempfile.mkdtemp(prefix="izan_gorsel_")
random.seed(42); np.random.seed(42)
AJAN = "IzanEgitimProjesi/1.0 (lise arastirma projesi; egitim amacli)"

# ------------------------------------------------------------------
# 1) Gorselleri topla
# ------------------------------------------------------------------
kayitlar = []   # (gorsel_yolu, iddia_no, iddia, etiket, makale_url, gorsel_url)
f = pd.read_csv(f"{KOK}/veri/fctr.csv", sep="\t")
harita = {"yanlış": "Yanlış", "çoğunlukla yanlış": "Yanlış", "doğru": "Doğru", "çoğunlukla doğru": "Doğru"}
f["etiket"] = f["label"].map(harita).fillna("Belirsiz/Karışık")

def uygun_gorsel(im):
    w, h = im.size
    return w >= 200 and h >= 150 and 0.25 <= w / h <= 4      # simge, logo ve serit reklamlari ele

if arg.yerel:
    dosyalar = sorted(os.path.join(arg.yerel, d) for d in os.listdir(arg.yerel) if d.lower().endswith((".png", ".jpg", ".jpeg")))
    for i, yol in enumerate(dosyalar):
        r = f.iloc[i % len(f)]
        kayitlar.append((yol, i, r["claim"], r["etiket"], f"yerel://{os.path.basename(yol)}", yol))
else:
    import requests
    from urllib.parse import urljoin, urlparse
    from urllib import robotparser
    from bs4 import BeautifulSoup
    robotlar = {}
    def izin_var(url):
        alan = urlparse(url).scheme + "://" + urlparse(url).netloc
        if alan not in robotlar:
            rp = robotparser.RobotFileParser(); rp.set_url(alan + "/robots.txt")
            try: rp.read()
            except Exception: rp = None
            robotlar[alan] = rp
        rp = robotlar[alan]
        return True if rp is None else rp.can_fetch(AJAN, url)
    oturum = requests.Session(); oturum.headers["User-Agent"] = AJAN
    satirlar = f if arg.sinir is None else f.head(arg.sinir)
    for no, r in satirlar.iterrows():
        url = str(r["url"])
        if not url.startswith("http") or not izin_var(url):
            continue
        try:
            sayfa = oturum.get(url, timeout=15); time.sleep(arg.bekleme)
            if sayfa.status_code != 200: continue
            soup = BeautifulSoup(sayfa.text, "html.parser")
            adaylar = [m.get("content") for m in soup.find_all("meta", property="og:image") if m.get("content")]
            govde = soup.find("article") or soup.find("main") or soup
            adaylar += [img.get("src") or img.get("data-src") for img in govde.find_all("img")]
            adaylar = [urljoin(url, a) for a in adaylar if a and not a.startswith("data:")]
            alinan = 0
            for g_url in list(dict.fromkeys(adaylar))[:8]:
                if alinan >= 4 or not izin_var(g_url): continue
                try:
                    yanit = oturum.get(g_url, timeout=15); time.sleep(arg.bekleme / 2)
                    im = Image.open(io.BytesIO(yanit.content)).convert("RGB")
                except Exception:
                    continue
                if not uygun_gorsel(im): continue
                yol = f"{GECICI}/g_{no}_{alinan}.jpg"; im.save(yol, quality=95)
                kayitlar.append((yol, int(no), r["claim"], r["etiket"], url, g_url)); alinan += 1
        except Exception as hata:
            print("Atlandi:", url, "-", type(hata).__name__)
        if no % 100 == 0:
            print(f"  {no} makale tarandi, {len(kayitlar)} gorsel toplandi")
print(f"Toplanan gorsel: {len(kayitlar)}")
if len(kayitlar) < 10:
    sys.exit("Yeterli gorsel toplanamadi (internet baglantisini kontrol edin).")

# Ayni gorsel birden fazla makalede kullanilmis olabilir: pHash ile neredeyse ayni olanlari tek iddiada topla
from sentence_transformers import SentenceTransformer
clip = SentenceTransformer("sentence-transformers/clip-ViT-B-32")
def parmak_izi(imgler):
    v = clip.encode(imgler, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    h = [imagehash.phash(im) for im in imgler]
    return v, h

imgler = [Image.open(k[0]).convert("RGB") for k in kayitlar]
V, H = parmak_izi(imgler)
H_bit = np.array([h.hash.flatten() for h in H])
iddia_no = np.array([k[1] for k in kayitlar])

# ------------------------------------------------------------------
# 2) Arsivi kaydet (gorseller degil, parmak izleri)
# ------------------------------------------------------------------
pd.DataFrame([{"gorsel_no": i, "iddia_no": k[1], "iddia": k[2], "etiket": k[3], "makale_url": k[4], "gorsel_url": k[5], "phash": str(H[i])}
              for i, k in enumerate(kayitlar)]).to_csv(f"{C}/gorsel_arsiv.csv", index=False)
np.save(f"{C}/gorsel_vektorleri.npy", V.astype(np.float32))

# ------------------------------------------------------------------
# 3) DENEY 5: bozulmalara karsi saglamlik
# ------------------------------------------------------------------
try:
    YAZI_TIPI = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
except Exception:
    YAZI_TIPI = ImageFont.load_default()
def sikistir(im, q=30):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
def kirp(im, oran=0.75):
    w, h = im.size; dw, dh = int(w * (1 - oran) / 2), int(h * (1 - oran) / 2); return im.crop((dw, dh, w - dw, h - dh))
def yazi_ekle(im):
    im = im.copy(); d = ImageDraw.Draw(im); w, h = im.size
    d.rectangle([0, int(h * 0.82), w, h], fill=(200, 30, 30)); d.text((10, int(h * 0.84)), "SON DAKİKA! PAYLAŞIN", font=YAZI_TIPI, fill="white")
    return im
def ekran_goruntusu(im):
    im = ImageOps.expand(im.resize((int(im.width * 0.8), int(im.height * 0.8))), border=(30, 90, 30, 140), fill=(250, 250, 250))
    d = ImageDraw.Draw(im); d.text((40, 30), "kullanici_adi · 2 sa", font=YAZI_TIPI, fill=(60, 60, 60)); return im
BOZULMALAR = {
    "Sıkıştırma (JPEG kalite 30)": sikistir,
    "Küçültme (%50)": lambda im: im.resize((max(1, im.width // 2), max(1, im.height // 2))),
    "Kırpma (ortadaki %75)": kirp,
    "Üzerine yazı şeridi": yazi_ekle,
    "Ayna görüntüsü": ImageOps.mirror,
    "Ekran görüntüsü çerçevesi": ekran_goruntusu,
    "Hepsi birden (kırp + yazı + sıkıştır)": lambda im: sikistir(yazi_ekle(kirp(im)), 40),
}
# Ayni iddia ya da neredeyse ayni gorsel (pHash farki <= 6) dogru eslesme sayilir
ayni = (iddia_no[:, None] == iddia_no[None, :]) | ((H_bit[:, None, :] != H_bit[None, :, :]).sum(-1) <= 6)
orneklem = np.random.permutation(len(kayitlar))[:min(1500, len(kayitlar))]
ayar = np.zeros(len(kayitlar), bool); ayar[orneklem[: len(orneklem) // 2]] = True
sonuc = {"gorsel_sayisi": len(kayitlar), "iddia_sayisi": int(len(set(iddia_no))), "orneklem": int(len(orneklem)), "bozulmalar": {}}

def degerlendir(Q, Hq, idx):
    Bc = Q @ V.T                                                       # CLIP benzerligi
    Bh = 1 - (Hq[:, None, :] != H_bit[None, :, :]).sum(-1) / 64.0      # pHash benzerligi (1 = ayni)
    k = ayni[idx]
    out = {}
    for ad, B in [("clip", Bc), ("phash", Bh)]:
        en = B.argmax(1); dogru = k[np.arange(len(idx)), en]
        B2 = B.copy(); B2[k] = -1
        out[ad] = (dogru, B.max(1), B2.max(1))
    return out

tum = {}
for ad, fonk in BOZULMALAR.items():
    bozuk = [fonk(imgler[i]) for i in orneklem]
    Q, Hq = parmak_izi(bozuk)
    Hq = np.array([h.hash.flatten() for h in Hq])
    tum[ad] = degerlendir(Q, Hq, orneklem)
# CLIP esigini AYAR yarisinda sec: yanlis eslesme <= %5 kosuluyla dogru kabulu en buyuk yapan esik
maske_ayar = ayar[orneklem]
esikler = np.round(np.arange(0.70, 0.99, 0.01), 2); en_iyi = None
for t in esikler:
    dk = np.mean([np.mean(d["clip"][0][maske_ayar] & (d["clip"][1][maske_ayar] >= t)) for d in tum.values()])
    yk = np.mean([np.mean(d["clip"][2][maske_ayar] >= t) for d in tum.values()])
    if yk <= 0.05 and (en_iyi is None or dk > en_iyi[1]): en_iyi = (float(t), dk)
esik = en_iyi[0] if en_iyi else 0.9
sonuc["secilen_clip_esigi"] = esik
s_m = ~maske_ayar
for ad, d in tum.items():
    sonuc["bozulmalar"][ad] = {
        "clip_ilk1": round(100 * float(np.mean(d["clip"][0][s_m])), 1),
        "phash_ilk1": round(100 * float(np.mean(d["phash"][0][s_m])), 1),
        "clip_esikte_dogru_kabul": round(100 * float(np.mean(d["clip"][0][s_m] & (d["clip"][1][s_m] >= esik))), 1),
        "clip_esikte_yanlis_kabul": round(100 * float(np.mean(d["clip"][2][s_m] >= esik)), 1),
    }
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
json.dump(sonuc, open(f"{C}/deney5_gorsel_sonuc.json", "w"), ensure_ascii=False, indent=2)

# Sekil
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
adlar = list(sonuc["bozulmalar"]); y = np.arange(len(adlar))
fig, ax = plt.subplots(figsize=(8, 0.5 * len(adlar) + 1.6))
c1 = ax.barh(y - 0.2, [sonuc["bozulmalar"][a]["clip_ilk1"] for a in adlar], 0.38, color="#257de0", label="CLIP parmak izi (İzan)")
c2 = ax.barh(y + 0.2, [sonuc["bozulmalar"][a]["phash_ilk1"] for a in adlar], 0.38, color="#80868b", label="Algısal özet (pHash)")
for r in list(c1) + list(c2):
    ax.text(r.get_width() + 1, r.get_y() + r.get_height() / 2, f"%{r.get_width():.1f}".replace(".", ","), va="center", fontsize=8)
ax.set_yticks(y, adlar); ax.invert_yaxis(); ax.set_xlim(0, 110); ax.set_xlabel("Bozulmuş görselin doğru iddiayla eşleştiği durum (%)")
ax.legend(frameon=False, loc="lower right", fontsize=8.5); ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title(f"Deney 5: sosyal medyada bozulmuş görselleri tanıma (n = {int(s_m.sum())} görsel)", loc="left", fontsize=10.5)
os.makedirs(f"{C}/sekiller", exist_ok=True)
fig.tight_layout(); fig.savefig(f"{C}/sekiller/ek_gorsel_saglamlik.png", dpi=300, facecolor="white")
print("Kaydedildi: gorsel_arsiv.csv, gorsel_vektorleri.npy, deney5_gorsel_sonuc.json, ek_gorsel_saglamlik.png")

# ------------------------------------------------------------------
# 4) DENEY 6: GORSEL - IDDIA UYUMU (hic gorulmemis gorseller icin)
# ------------------------------------------------------------------
# Yeni gorsellerde en sik hile: baska bir olayin goruntusunu yanlis bir iddiayla
# paylasmak. Cok dilli CLIP metin modeli Turkce iddiayi, gorselle AYNI anlam
# uzayina yerlestirir. Gorsel kendi iddiasiyla mi, baska bir iddiayla mi
# eslestirilmis? Model bunu ayirt edebiliyor mu?
#   KOLAY sinav: baska iddia rastgele secilir.
#   ZOR sinav: baska iddia, konusu en cok benzeyen iddiadir (ör. baska bir deprem iddiasi).
# Esik AYAR yarisinda secilir, sonuc SINAV yarisinda raporlanir.
# Not: Bazi makale gorselleri iddia metnini iceren ekran goruntuleridir; CLIP yaziyi
# kismen "okuyabildigi" icin bu durum sonucu bir miktar kolaylastirabilir.
from sklearn.metrics import roc_auc_score
from ortak import arama_metni
metin_clip = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1")
iddialar = sorted(set(iddia_no)); iddia_metni = {k[1]: k[2] for k in kayitlar}
T = metin_clip.encode([arama_metni(iddia_metni[i]) for i in iddialar], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
t_index = {i: j for j, i in enumerate(iddialar)}
TT = T @ T.T
d6 = {}
for ad in ["kolay_rastgele", "zor_benzer_konu"]:
    kendi, baska = [], []
    for g in orneklem:
        j = t_index[iddia_no[g]]
        if ad == "kolay_rastgele":
            o = random.choice([x for x in range(len(iddialar)) if x != j])
        else:
            sira = np.argsort(-TT[j]); o = next(x for x in sira if x != j)
        kendi.append(float(V[g] @ T[j])); baska.append(float(V[g] @ T[o]))
    kendi, baska = np.array(kendi), np.array(baska)
    m_a, m_s = maske_ayar, ~maske_ayar
    adaylar_t = np.unique(np.r_[kendi[m_a], baska[m_a]])
    dengeli = [((kendi[m_a] >= t).mean() + (baska[m_a] < t).mean()) / 2 for t in adaylar_t]
    t_en = float(adaylar_t[int(np.argmax(dengeli))])
    y = np.r_[np.ones(m_s.sum()), np.zeros(m_s.sum())]; skor = np.r_[kendi[m_s], baska[m_s]]
    d6[ad] = {"auc": round(float(roc_auc_score(y, skor)), 3), "esik": round(t_en, 4),
              "uyumlu_dogru_taninma": round(100 * float((kendi[m_s] >= t_en).mean()), 1),
              "uyumsuz_yakalanma": round(100 * float((baska[m_s] < t_en).mean()), 1),
              "kendi_ort": round(float(kendi[m_s].mean()), 3), "baska_ort": round(float(baska[m_s].mean()), 3)}
sonuc["deney6_uyum"] = d6
print("DENEY 6:", json.dumps(d6, ensure_ascii=False))
json.dump(sonuc, open(f"{C}/deney5_gorsel_sonuc.json", "w"), ensure_ascii=False, indent=2)
fig, ax = plt.subplots(figsize=(6.4, 3.3)); x = np.arange(2)
b1 = ax.bar(x - 0.18, [d6[k]["uyumlu_dogru_taninma"] for k in d6], 0.36, color="#257de0", label="Doğru eşleştirme uyumlu bulundu")
b2 = ax.bar(x + 0.18, [d6[k]["uyumsuz_yakalanma"] for k in d6], 0.36, color="#80868b", label="Yanlış eşleştirme yakalandı")
for r in list(b1) + list(b2):
    ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"%{r.get_height():.1f}".replace(".", ","), ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x, [f"Kolay: rastgele iddia\n(AUC {d6['kolay_rastgele']['auc']:.3f})".replace(".", ","), f"Zor: benzer konulu iddia\n(AUC {d6['zor_benzer_konu']['auc']:.3f})".replace(".", ",")])
ax.set_ylim(0, 105); ax.set_ylabel("Oran (%)"); ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title("Deney 6: görsel iddiayla uyuşuyor mu?", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(f"{C}/sekiller/ek_gorsel_uyum.png", dpi=300, facecolor="white")
print("Kaydedildi: ek_gorsel_uyum.png")
