"""
08_arsiv_olustur.py  —  İZAN'IN ARŞİVİNİ OLUŞTUR
================================================

AMAÇ (bu dosya ne işe yarar?)
  FCTR'deki 3238 iddia ile resmî bültenlerden ayıklanan 1124 iddiayı
  birleştirip 4362 iddialık arşivi kurar ve her iddianın anlam vektörünü
  hesaplar.

BASİTÇE ANLATIRSAK
  Kütüphane kataloğu gibi: daha önce doğrulanmış iddiaları bir rafa dizip
  her birine "anlam etiketi" yapıştırıyoruz ki yeni gelen iddiaya en çok
  benzeyenini hızla bulabilelim.

NE GİRER? (girdi)
  - veri/fctr.csv
  - İnternet: resmî bültenler (Hugging Face)

NE ÇIKAR? (çıktı)
  - cikti/arsiv.csv
  - cikti/arsiv_vektorleri.npy

NASIL ÇALIŞTIRILIR?
  python kod/08_arsiv_olustur.py   (Colab defteri, adım 8)

AYRINTILAR
  Izan internette dolasmaz; elindeki ARSIVDE arar. Arsiv iki kaynaktan olusur:
    1) FCTR: 3 dogrulama kurulusunun 2016-2023 arasi dogruladigi 3238 iddia
    2) Resmi dezenformasyon bultenleri: daha guncel, hepsi "yanlis" olarak
       dogrulanmis iddialar (cok bozuk/birlesmis kayitlar disarida birakilir)

  ANLAM TABANLI ARAMA: "Hatay'da baraj patladi" ile "Hatay'daki barajin
  coktugu iddiasi" ayni seyi anlatir ama kelimeleri farklidir. Bu yuzden
  her iddiayi cok dilli bir dil modeliyle 384 sayilik bir "anlam vektorune"
  ceviriyoruz. Anlamca yakin cumlelerin vektorleri de birbirine yakin olur.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # proje ana klasoru (kod/ klasorunun bir ustu)

# ---------------- 1) FCTR iddialarını arşive hazırla ----------------
f = pd.read_csv(f"{KOK}/veri/fctr.csv", sep="\t")
harita = {"yanlış": "Yanlış", "çoğunlukla yanlış": "Yanlış", "doğru": "Doğru", "çoğunlukla doğru": "Doğru"}
f = pd.DataFrame({"claim": f["claim"], "evidence": f["evidence"].astype(str), "etiket": f["label"].map(harita).fillna("Belirsiz/Karışık"),
                  "tarih": f["date"], "kaynak": "FCTR"})

# ---------------- 2) Resmî bültenleri indir ve iddia başlıklarını ayıkla ----------------
p = hf_hub_download("iletisim/dezenformasyon-bultenleri", "data/train-00000-of-00001.parquet", repo_type="dataset")
d = pd.read_parquet(p)
temizle = lambda s: " ".join(str(s).replace("˿", " ").split())
# PDF'ten cikarma sirasinda iddia alani onceki kaydin kuyruguyla birlesmis.
# Asil iddia basligi “...” Iddiasi kalibinin icinde duruyor; onu ayikliyoruz.
BASLIK = re.compile(r'[“”"]([^“”"]{10,200})[“”"]\s*(?:İddias|iddias)')
satirlar = []
for _, r in d.iterrows():
    metin = temizle(r["claim"])
    basliklar = list(BASLIK.finditer(metin))
    buyuk = [b for b in basliklar if "İddias" in b.group(0)]   # baslik bicimindeki ("... İddiası") eslesmeler
    if not basliklar or len(buyuk) > 4:          # baslik yok ya da icindekiler sayfasi gibi uzun liste
        continue
    son = buyuk[-1] if buyuk else basliklar[-1]
    kanit = metin[son.start():] + " " + temizle(r["fact_check"])
    kanit = re.sub(r"\s*\d{1,4}\s?—\s*", " ", kanit)   # PDF sayfa numaralarini ("32— 113—") temizle
    satirlar.append({"claim": son.group(1).strip() + " iddiası", "evidence": kanit,
                     "etiket": "Yanlış", "kaynak": "Resmi bülten",
                     # Not: veri setindeki date_published alani bultenin degil veri setinin hazirlanma
                     # tarihidir; bu yuzden tarih yerine bulten numarasini gosteriyoruz.
                     "tarih": f"Bülten {r['bulletin_number']}"})
d = pd.DataFrame(satirlar).drop_duplicates(subset="claim")
d = d[d["evidence"].str.len() > 80]

# ---------------- 3) İki kaynağı birleştir, anlam vektörlerini hesapla ve kaydet ----------------
arsiv = pd.concat([f, d], ignore_index=True)
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
from ortak import arama_metni
vektorler = model.encode(arsiv["claim"].map(arama_metni).tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
os.makedirs(f"{KOK}/cikti", exist_ok=True)
arsiv.to_csv(f"{KOK}/cikti/arsiv.csv", index=False)
np.save(f"{KOK}/cikti/arsiv_vektorleri.npy", vektorler.astype(np.float32))
print("Arsiv:", arsiv["kaynak"].value_counts().to_dict(), "| vektor boyutu:", vektorler.shape)
