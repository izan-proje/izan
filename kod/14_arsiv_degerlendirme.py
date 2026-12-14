"""
14_arsiv_degerlendirme.py  —  ARŞİV ARAMASI NE KADAR DOĞRU?
===========================================================

AMAÇ (bu dosya ne işe yarar?)
  Arşiv aramasını, doğrulayıcı özetinden alınan farklı kelimelerle yazılmış
  sorgularla sınar. Ayarları sorguların bir yarısında seçer, sonucu diğer
  yarısında raporlar.

BASİTÇE ANLATIRSAK
  Kullanıcı bir iddiayı arşivdeki gibi kelimesi kelimesine yazmaz. Aynı
  olayı başka sözcüklerle sorup İzan'ın doğru kaydı bulup bulamadığını
  ölçüyoruz. Ayarı yaptığımız sorularla sınav sorularını ayırıyoruz ki
  kendimizi kandırmayalım.

NE GİRER? (girdi)
  - cikti/arsiv.csv
  - cikti/arsiv_vektorleri.npy
  - veri/fctr.csv

NE ÇIKAR? (çıktı)
  - cikti/arsiv_degerlendirme.json
  - cikti/sekiller/ek_arsiv_arama.png

NASIL ÇALIŞTIRILIR?
  python kod/14_arsiv_degerlendirme.py   (Colab defteri, adım 8)

AYRINTILAR
  Kullanici iddiayi hicbir zaman arsivdeki kelimelerle yazmaz. Gercekci bir
  sinav icin SORGU olarak her iddianin uzman ozetindeki ilk cumleyi kullaniriz:
  ayni olayi farkli kelimelerle anlatir. Iddiayi aynen tekrar eden ozet
  cumleleri cikarilir (cok kolay olurdu).

  UC ARAMA YONTEMI karsilastirilir:
    - Anlam aramasi: cok dilli dil modelinin anlam vektorleri (kosinus)
    - Karakter aramasi: 3-5 harflik parcalar (Turkcenin ekleri icin uygun; "Hatay'da"
      ile "Hatay'daki" ortak parcalar tasir). Ozel isimleri yakalamada guclu.
    - Karma arama: ikisinin agirlikli toplami. AGIRLIK ve ESIK, sorgularin rastgele
      yarisinda (ayar kumesi) secilir; sonuclar DIGER YARIDA (sinav kumesi) raporlanir.
      Boylece "kendi sinav sorulariyla calisan" bir yanilgiya dusmeyiz.
  Arsivde ayni iddianin kopyalari olabilir (farkli kuruluslar ayni iddiayi dogrulamis).
  Anlamca neredeyse ayni olan (kosinus >= 0,85) kopyayi bulmak DOGRU sayilir.
  Iddia arsivde yokken ne olur? Hedef iddia ve kopyalari arsivden cikarilmis gibi
  en iyi kalan eslesmeye bakilir: esigi gecerse bu bir YANLIS ESLESMEDIR.
"""
import sys, os, re, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as mtick
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from ortak import arama_metni, kelimeler, f1

C = f"{KOK}/cikti"

# ---------------- 1) Arşivi yükle ve sorguları hazırla ----------------
# Sorgu: doğrulayıcı özetinin ilk cümlesi (aynı olayı farklı kelimelerle anlatır).
arsiv = pd.read_csv(f"{C}/arsiv.csv"); V = np.load(f"{C}/arsiv_vektorleri.npy")
f = pd.read_csv(f"{KOK}/veri/fctr.csv", sep="\t")
sor, hed = [], []
for i, r in f.iterrows():
    ilk = re.split(r"(?<=[.!?])\s*(?=[A-ZÇĞİÖŞÜ“\"])", str(r["summary"]))[0].strip()
    if len(ilk) < 25 or f1(kelimeler(ilk), kelimeler(r["claim"])) > 0.8: continue
    sor.append(ilk); hed.append(i)                 # FCTR arsivin ilk 3238 satiri, ayni sirada
hed = np.array(hed)

# ---------------- 2) Benzerlikleri hesapla: anlam araması ve harf dizisi (karakter) araması ----------------
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
B_anlam = model.encode([arama_metni(s) for s in sor], batch_size=64, normalize_embeddings=True, show_progress_bar=False) @ V.T
kv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
A = kv.fit_transform(arsiv["claim"].map(arama_metni))
B_kar = (kv.transform([arama_metni(s) for s in sor]) @ A.T).toarray()
kopya = (V[hed] @ V.T) >= 0.85                     # hedef ve kopyalari

# Sorguları ikiye böl: AYAR yarısında ayar seçilir, SINAV yarısında sonuç raporlanır.
ayar = np.random.default_rng(0).random(len(hed)) < 0.5; sinav = ~ayar

# Doğru iddia ilk sırada mı, ilk beşte mi; iddia arşivde yokken yanlış eşleşme oluyor mu?
def olc(B, maske, esik=None):
    Bm, km = B[maske], kopya[maske]
    en = Bm.argmax(1); dogru = km[np.arange(len(en)), en]
    sira = (Bm > np.where(km, Bm, -1).max(1, keepdims=True)).sum(1)
    B2 = Bm.copy(); B2[km] = -1; baska = B2.max(1); skor = Bm.max(1)
    s = {"ilk1": float(dogru.mean()), "ilk5": float((sira < 5).mean())}
    if esik is not None:
        s["dogru_kabul"] = float(np.mean(dogru & (skor >= esik))); s["yanlis_kabul"] = float(np.mean(baska >= esik))
    return s

# 1) Agirligi ayar kumesinde sec
agirliklar = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ayar_sonuc = {w: olc((1 - w) * B_anlam + w * B_kar, ayar)["ilk1"] for w in agirliklar}
w_en = max(ayar_sonuc, key=ayar_sonuc.get)
B_karma = (1 - w_en) * B_anlam + w_en * B_kar
# 2) Esigi ayar kumesinde sec: dogru kabul - yanlis kabul farkini en buyuk yapan esik,
#    ama yanlis kabul en fazla %10 olsun (kullaniciyi yanlis yonlendirmemek oncelikli)
esikler = np.round(np.arange(0.20, 0.96, 0.025), 3)
uygun = [(t, olc(B_karma, ayar, t)) for t in esikler]
uygun = [(t, s) for t, s in uygun if s["yanlis_kabul"] <= 0.10]
t_en = max(uygun, key=lambda x: x[1]["dogru_kabul"] - x[1]["yanlis_kabul"])[0]

# ---------------- 3) Sonuçları SINAV yarısında ölç ----------------
sonuc = {"sorgu_sayisi": int(len(hed)), "sinav_n": int(sinav.sum()), "secilen_agirlik": float(w_en), "secilen_esik": float(t_en),
         "ayar_kumesi_agirlik_taramasi": {str(k): round(100 * v, 1) for k, v in ayar_sonuc.items()}, "sinav": {}}
for ad, B in [("anlam", B_anlam), ("karakter", B_kar), ("karma", B_karma)]:
    s = olc(B, sinav, t_en if ad == "karma" else None)
    sonuc["sinav"][ad] = {k: round(100 * v, 1) for k, v in s.items()}
s70 = olc(B_anlam, sinav, 0.70)
sonuc["sinav"]["anlam_esik_0_70"] = {k: round(100 * v, 1) for k, v in s70.items()}
print(json.dumps(sonuc, ensure_ascii=False, indent=1))

# Esik egrisi (sinav kumesi, karma arama)
egri = [(t, olc(B_karma, sinav, t)) for t in esikler]
sonuc["karma_esik_egrisi"] = [{"esik": float(t), "dogru_kabul": round(100 * s["dogru_kabul"], 1), "yanlis_kabul": round(100 * s["yanlis_kabul"], 1)} for t, s in egri]

# Hiz olcumu (tam Izan kontrolu: arama + gerekce secimi)
from izan_cekirdek import Izan
iz = Izan(C); bas = time.time()
for s in sor[:50]: iz.kontrol_et(s)
sonuc["ortalama_sure_sn"] = round((time.time() - bas) / 50, 3)
print("Ortalama kontrol suresi (CPU):", sonuc["ortalama_sure_sn"], "sn")
json.dump(sonuc, open(f"{C}/arsiv_degerlendirme.json", "w"), ensure_ascii=False, indent=2)

# ---------------- 4) Şekil 13 ----------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
ad_tr = {"anlam": "Anlam\naraması", "karakter": "Karakter\naraması", "karma": "Karma arama\n(İzan)"}
b = axes[0].bar(list(ad_tr.values()), [sonuc["sinav"][k]["ilk1"] for k in ad_tr], color=["#80868b", "#80868b", "#257de0"], width=0.55)
for r in b: axes[0].text(r.get_x() + r.get_width() / 2, r.get_height(), f"%{r.get_height():.1f}".replace(".", ","), ha="center", va="bottom", fontsize=9)
axes[0].set_ylabel("Doğru iddia ilk sırada (%)"); axes[0].set_ylim(0, 100); axes[0].set_title("Farklı kelimelerle yazılmış sorguda doğru iddiayı bulma", loc="left", fontsize=10)
x = [e["esik"] for e in sonuc["karma_esik_egrisi"]]
axes[1].plot(x, [e["dogru_kabul"] for e in sonuc["karma_esik_egrisi"]], color="#257de0", lw=2, label="Doğru eşleşme (iddia arşivde varken)")
axes[1].plot(x, [e["yanlis_kabul"] for e in sonuc["karma_esik_egrisi"]], color="#80868b", lw=2, label="Yanlış eşleşme (iddia arşivde yokken)")
axes[1].axvline(t_en, color="#333333", lw=1, ls="--"); axes[1].text(t_en + 0.01, 92, f"seçilen eşik: {t_en:.3f}".replace(".", ","), fontsize=8.5)
axes[1].set_xlabel("Karma benzerlik eşiği"); axes[1].set_ylabel("Sorgu oranı (%)"); axes[1].set_ylim(0, 100)
axes[1].legend(frameon=False, fontsize=8, loc="upper right"); axes[1].set_title("Eşik seçimi: yanlış eşleşmeyi sınırlamak", loc="left", fontsize=10)
for a in axes: a.yaxis.grid(True, color="#eeeeee"); a.set_axisbelow(True)
axes[1].xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
fig.tight_layout(); fig.savefig(f"{C}/sekiller/ek_arsiv_arama.png", dpi=300, facecolor="white")
