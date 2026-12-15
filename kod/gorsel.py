"""
gorsel.py — DENEY 5 VE 6: GÖRSELLER (GPU önerilir; ilk çalıştırmada internet gerekir)
====================================================================================

AMAÇ
  Deney 5: Doğrulayıcıların çürüttüğü görseller sosyal medyada sıkıştırılmış,
  kırpılmış, üzerine yazı yazılmış hâlde yeniden dolaşır. İzan bu bozulmuş
  görselleri doğru doğrulama yazısıyla eşleştirebiliyor mu?
  Deney 6: Görsel, yanında yazan iddiayla uyuşuyor mu? (başka olaya ait
  görselleri yakalamak için)

BASİTÇE ANLATIRSAK
  Bir fotoğrafın "parmak izini" çıkarıyoruz. Fotoğraf kırpılsa, üzerine
  yazı yazılsa da parmak izi büyük ölçüde aynı kalır; böylece daha önce
  çürütülmüş bir görseli tanıyabiliriz.

İNDİRME BİR KEZ YAPILIR
  İlk çalıştırmada doğrulama yazılarındaki görseller sitelerin robot
  kurallarına uyularak yavaşça indirilir (1–2 saat). Yarıda kesilirse
  kaldığı yerden devam eder. Parmak izleri çıkarıldıktan sonra görsellerin
  kendisi silinir; yalnızca parmak izleri veri/gorsel/ klasöründe kalır.
  Sonraki çalıştırmalar internete hiç çıkmaz ve birkaç saniye sürer.

NE GİRER?
  veri/fctr_temiz.csv (doğrulama yazılarının adresleri)

NE ÇIKAR?
  veri/gorsel/ (parmak izleri), cikti/sonuclar/gorsel.json
  Şekiller: gorsel_bozulma, gorsel_uyum

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py gorsel
  Kısa deneme: python kod/gorsel.py --sinir 200
"""
import os, io, sys, time, random, argparse, shutil
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ortak import VERI, TOHUM, hf_model, VURGU, GRI, oku, arama_metni, json_yaz, sekil_hazirla, sekil_kaydet

ap = argparse.ArgumentParser()
ap.add_argument("--sinir", type=int, default=None, help="En fazla kaç yazı taransın (deneme için)")
ap.add_argument("--bekleme", type=float, default=1.0, help="İstekler arası bekleme (saniye)")
ap.add_argument("--resimleri_tut", action="store_true", help="Parmak izinden sonra görselleri silme")
arg = ap.parse_args()
random.seed(TOHUM); np.random.seed(TOHUM)
G = f"{VERI}/gorsel"; RESIM = f"{G}/resimler"; os.makedirs(RESIM, exist_ok=True)
AJAN = "IzanEgitimProjesi/1.0 (lise arastirma projesi; egitim amacli)"
fctr = oku("fctr")
BOZULMALAR = ["Sıkıştırma (JPEG kalite 30)", "Küçültme (%50)", "Kırpma (ortadaki %75)", "Üzerine yazı şeridi",
              "Ayna görüntüsü", "Ekran görüntüsü çerçevesi", "Hepsi birden (kırp + yazı + sıkıştır)"]

# ---------------- 1) Görselleri bir kez indir (kaldığı yerden devam eder) ----------------
if not os.path.exists(f"{G}/parmak_izleri.npz"):
    import requests
    from urllib.parse import urljoin, urlparse
    from urllib import robotparser
    from bs4 import BeautifulSoup
    kayit_yolu = f"{G}/indirilenler.csv"
    kayit = pd.read_csv(kayit_yolu).to_dict("records") if os.path.exists(kayit_yolu) else []
    taranan = {k["iddia_no"] for k in kayit} | (set(pd.read_csv(f"{G}/taranan.csv")["no"]) if os.path.exists(f"{G}/taranan.csv") else set())
    robotlar = {}
    def izin_var(url):
        alan = urlparse(url).scheme + "://" + urlparse(url).netloc
        if alan not in robotlar:
            rp = robotparser.RobotFileParser(); rp.set_url(alan + "/robots.txt")
            try: rp.read()
            except Exception: rp = None
            robotlar[alan] = rp
        return True if robotlar[alan] is None else robotlar[alan].can_fetch(AJAN, url)
    oturum = requests.Session(); oturum.headers["User-Agent"] = AJAN
    satir = fctr if arg.sinir is None else fctr.head(arg.sinir)
    for no, r in satir.iterrows():
        if no in taranan: continue
        url = str(r["url"])
        if url.startswith("http") and izin_var(url):
            try:
                sayfa = oturum.get(url, timeout=15); time.sleep(arg.bekleme)
                if sayfa.status_code == 200:
                    soup = BeautifulSoup(sayfa.text, "html.parser"); govde = soup.find("article") or soup.find("main") or soup
                    adaylar = [m.get("content") for m in soup.find_all("meta", property="og:image") if m.get("content")]
                    adaylar += [img.get("src") or img.get("data-src") for img in govde.find_all("img")]
                    alinan = 0
                    for g_url in list(dict.fromkeys(urljoin(url, a) for a in adaylar if a and not a.startswith("data:")))[:8]:
                        if alinan >= 4 or not izin_var(g_url): continue
                        try:
                            im = Image.open(io.BytesIO(oturum.get(g_url, timeout=15).content)).convert("RGB"); time.sleep(arg.bekleme / 2)
                        except Exception:
                            continue
                        w, h = im.size
                        if w < 200 or h < 150 or not 0.25 <= w / h <= 4: continue      # simge, logo, şerit reklamı ele
                        im.thumbnail((640, 640)); yol = f"{RESIM}/g_{no}_{alinan}.jpg"; im.save(yol, quality=90)
                        kayit.append({"dosya": os.path.basename(yol), "iddia_no": int(no), "iddia": r["claim"], "etiket": r["kategori"],
                                      "makale_url": url, "gorsel_url": g_url}); alinan += 1
            except Exception as hata:
                print("Atlandı:", url, "-", type(hata).__name__)
        taranan.add(no)
        if no % 50 == 0:                                       # ara kayıt: kesilirse buradan devam eder
            pd.DataFrame(kayit).to_csv(kayit_yolu, index=False); pd.DataFrame({"no": sorted(taranan)}).to_csv(f"{G}/taranan.csv", index=False)
            print(f"  {no} yazı tarandı, {len(kayit)} görsel")
    pd.DataFrame(kayit).to_csv(kayit_yolu, index=False); pd.DataFrame({"no": sorted(taranan)}).to_csv(f"{G}/taranan.csv", index=False)
    if len(kayit) < 10:
        sys.exit("Yeterli görsel toplanamadı (internet bağlantısını kontrol edin).")

    # ---------------- 2) Parmak izleri: özgün görseller ve bozulmuş kopyaları ----------------

    import imagehash
    clip = hf_model("sentence-transformers/clip-ViT-B-32")
    try: YT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except Exception: YT = ImageFont.load_default()
    def sikistir(im, q=30):
        b = io.BytesIO(); im.save(b, "JPEG", quality=q); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    def kirp(im, oran=0.75):
        w, h = im.size; dw, dh = int(w * (1 - oran) / 2), int(h * (1 - oran) / 2); return im.crop((dw, dh, w - dw, h - dh))
    def yazi_ekle(im):
        im = im.copy(); d = ImageDraw.Draw(im); w, h = im.size
        d.rectangle([0, int(h * 0.82), w, h], fill=(200, 30, 30)); d.text((10, int(h * 0.84)), "SON DAKİKA! PAYLAŞIN", font=YT, fill="white"); return im
    def ekran(im):
        im = ImageOps.expand(im.resize((int(im.width * 0.8), int(im.height * 0.8))), border=(30, 90, 30, 140), fill=(250, 250, 250))
        ImageDraw.Draw(im).text((40, 30), "kullanici_adi · 2 sa", font=YT, fill=(60, 60, 60)); return im
    fonk = [sikistir, lambda im: im.resize((max(1, im.width // 2), max(1, im.height // 2))), kirp, yazi_ekle, ImageOps.mirror, ekran,
            lambda im: sikistir(yazi_ekle(kirp(im)), 40)]
    def iz(imgler):
        return clip.encode(imgler, batch_size=32, normalize_embeddings=True, show_progress_bar=False), np.array([imagehash.phash(i).hash.flatten() for i in imgler])
    kayit = pd.DataFrame(kayit); imgler = [Image.open(f"{RESIM}/{d}").convert("RGB") for d in kayit["dosya"]]
    V, H = iz(imgler)
    orneklem = np.random.permutation(len(kayit))[:min(1500, len(kayit))]
    bozuk = {}
    for i, f in enumerate(fonk):
        Q, Hq = iz([f(imgler[j]) for j in orneklem]); bozuk[f"V{i}"], bozuk[f"H{i}"] = Q, Hq
    kayit["phash_bit"] = [int("".join(map(str, h.astype(int))), 2) for h in H]
    kayit.drop(columns=["dosya"]).to_csv(f"{G}/gorsel_arsiv.csv", index=False)
    np.save(f"{G}/gorsel_vektorleri.npy", V.astype(np.float32))
    np.savez_compressed(f"{G}/parmak_izleri.npz", H=H, orneklem=orneklem, **bozuk)
    if not arg.resimleri_tut:
        shutil.rmtree(RESIM)                                   # görsellerin kendisi saklanmaz

# ---------------- 3) Deney 5: bozulmuş görseli doğru iddiayla eşleştirme ----------------
arsiv = pd.read_csv(f"{G}/gorsel_arsiv.csv"); V = np.load(f"{G}/gorsel_vektorleri.npy"); P = np.load(f"{G}/parmak_izleri.npz")
H, orneklem = P["H"], P["orneklem"]; iddia_no = arsiv["iddia_no"].values
ayni = (iddia_no[:, None] == iddia_no[None, :]) | ((H[:, None, :] != H[None, :, :]).sum(-1) <= 6)   # aynı iddia ya da neredeyse aynı görsel
ayar = np.zeros(len(orneklem), bool); ayar[: len(orneklem) // 2] = True                            # eşik bu yarıda seçilir
def eslesme(Q, Hq):
    k = ayni[orneklem]; out = {}
    for ad, B in [("clip", Q @ V.T), ("phash", 1 - (Hq[:, None, :] != H[None, :, :]).sum(-1) / 64.0)]:
        en = B.argmax(1); B2 = B.copy(); B2[k] = -1
        out[ad] = (k[np.arange(len(orneklem)), en], B.max(1), B2.max(1))
    return out
tum = {ad: eslesme(P[f"V{i}"], P[f"H{i}"]) for i, ad in enumerate(BOZULMALAR)}
en_iyi = None
for t in np.round(np.arange(0.70, 0.99, 0.01), 2):
    dk = np.mean([np.mean(d["clip"][0][ayar] & (d["clip"][1][ayar] >= t)) for d in tum.values()])
    yk = np.mean([np.mean(d["clip"][2][ayar] >= t) for d in tum.values()])
    if yk <= 0.05 and (en_iyi is None or dk > en_iyi[1]): en_iyi = (float(t), dk)
esik = en_iyi[0] if en_iyi else 0.9; s_m = ~ayar
sonuc = {"gorsel_sayisi": int(len(arsiv)), "iddia_sayisi": int(arsiv["iddia_no"].nunique()), "orneklem": int(len(orneklem)),
         "sinav_n": int(s_m.sum()), "secilen_clip_esigi": esik,
         "bozulmalar": {ad: {"clip_ilk1": round(100 * float(np.mean(d["clip"][0][s_m])), 1), "phash_ilk1": round(100 * float(np.mean(d["phash"][0][s_m])), 1),
                             "clip_esikte_dogru_kabul": round(100 * float(np.mean(d["clip"][0][s_m] & (d["clip"][1][s_m] >= esik))), 1),
                             "clip_esikte_yanlis_kabul": round(100 * float(np.mean(d["clip"][2][s_m] >= esik)), 1)} for ad, d in tum.items()}}

# ---------------- 4) Deney 6: görsel iddiayla uyuşuyor mu? ----------------

from sklearn.metrics import roc_auc_score
metin_clip = hf_model("sentence-transformers/clip-ViT-B-32-multilingual-v1")
iddialar = sorted(set(iddia_no)); metni = dict(zip(arsiv["iddia_no"], arsiv["iddia"])); t_index = {i: j for j, i in enumerate(iddialar)}
T = metin_clip.encode([arama_metni(metni[i]) for i in iddialar], batch_size=64, normalize_embeddings=True, show_progress_bar=False); TT = T @ T.T
sonuc["uyum"] = {}
for ad in ["kolay_rastgele", "zor_benzer_konu"]:
    kendi, baska = [], []
    for g in orneklem:
        j = t_index[iddia_no[g]]
        o = random.choice([x for x in range(len(iddialar)) if x != j]) if ad == "kolay_rastgele" else next(x for x in np.argsort(-TT[j]) if x != j)
        kendi.append(float(V[g] @ T[j])); baska.append(float(V[g] @ T[o]))
    kendi, baska = np.array(kendi), np.array(baska)
    aday = np.unique(np.r_[kendi[ayar], baska[ayar]])
    t_en = float(aday[int(np.argmax([((kendi[ayar] >= t).mean() + (baska[ayar] < t).mean()) / 2 for t in aday]))])
    sonuc["uyum"][ad] = {"auc": round(float(roc_auc_score(np.r_[np.ones(s_m.sum()), np.zeros(s_m.sum())], np.r_[kendi[s_m], baska[s_m]])), 3),
                         "esik": round(t_en, 4), "uyumlu_dogru_taninma": round(100 * float((kendi[s_m] >= t_en).mean()), 1),
                         "uyumsuz_yakalanma": round(100 * float((baska[s_m] < t_en).mean()), 1)}
json_yaz("gorsel", sonuc)

# ---------------- 5) Şekiller ----------------
plt = sekil_hazirla(); adlar = list(sonuc["bozulmalar"]); y = np.arange(len(adlar))
fig, ax = plt.subplots(figsize=(8, 0.5 * len(adlar) + 1.6))
c1 = ax.barh(y - 0.2, [sonuc["bozulmalar"][a]["clip_ilk1"] for a in adlar], 0.38, color=VURGU, label="CLIP parmak izi (İzan)")
c2 = ax.barh(y + 0.2, [sonuc["bozulmalar"][a]["phash_ilk1"] for a in adlar], 0.38, color=GRI, label="Algısal özet (pHash)")
for r in list(c1) + list(c2): ax.text(r.get_width() + 1, r.get_y() + r.get_height() / 2, f"%{r.get_width():.1f}".replace(".", ","), va="center", fontsize=8)
ax.set_yticks(y, adlar); ax.invert_yaxis(); ax.set_xlim(0, 110); ax.set_xlabel("Bozulmuş görselin doğru iddiayla eşleştiği durum (%)")
ax.legend(frameon=False, loc="lower right", fontsize=8.5); ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title(f"Deney 5: bozulmuş görselleri tanıma (n = {sonuc['sinav_n']} görsel)")
sekil_kaydet(fig, "gorsel_bozulma")
d6 = sonuc["uyum"]; fig, ax = plt.subplots(figsize=(6.4, 3.3)); x = np.arange(2)
b1 = ax.bar(x - 0.18, [d6[k]["uyumlu_dogru_taninma"] for k in d6], 0.36, color=VURGU, label="Doğru eşleştirme uyumlu bulundu")
b2 = ax.bar(x + 0.18, [d6[k]["uyumsuz_yakalanma"] for k in d6], 0.36, color=GRI, label="Yanlış eşleştirme yakalandı")
for r in list(b1) + list(b2): ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"%{r.get_height():.1f}".replace(".", ","), ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x, [f"Kolay: rastgele iddia\n(AUC {d6['kolay_rastgele']['auc']:.3f})".replace(".", ","), f"Zor: benzer konulu iddia\n(AUC {d6['zor_benzer_konu']['auc']:.3f})".replace(".", ",")])
ax.set_ylim(0, 105); ax.set_ylabel("Oran (%)"); ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title("Deney 6: görsel iddiayla uyuşuyor mu?")
sekil_kaydet(fig, "gorsel_uyum")
