"""
12_berturk.py  —  BÜYÜK DİL MODELİ (BERTurk) DE KOPYA ÇEKİYOR MU?
=================================================================

AMAÇ (bu dosya ne işe yarar?)
  Türkçe BERT modelini aynı veriyle eğitir ve Deney 1 ile dış testi bu
  modelde tekrarlar.

BASİTÇE ANLATIRSAK
  Basit modelin yaptığı hatayı "çok daha akıllı" bir model de yapıyor mu?
  Büyük modele aynı sınavı uyguluyoruz.

NE GİRER? (girdi)
  - veri/egitim.csv
  - veri/test.csv
  - İnternet: BERTurk modeli ve resmî bültenler

NE ÇIKAR? (çıktı)
  - cikti/berturk_sonuc.json

NASIL ÇALIŞTIRILIR?
  python kod/12_berturk.py   (GPU gerekir; Colab defteri, adım 10). Hızlı deneme: --kucuk_test

AYRINTILAR
  SORU: Deney 1'de basit kara kutu modelin platform adini ezberledigini gorduk.
  Ama bu model basit bir modeldi. Turkce icin egitilmis buyuk bir dil modeli
  (BERTurk, ~110 milyon parametre) daha "akilli" oldugu icin bu hataya
  dusmez mi? Yoksa daha buyuk kara kutu, daha karanlik bir kara kutu mu?

  YAPILANLAR (kara kutuyla birebir ayni kosullar):
    1) BERTurk'u sadece iddia metniyle ince ayar (fine-tuning) yaparak egit.
    2) Test setinde Makro F1'i olc.
    3) Deney 1'in aynisini uygula: platform adi degisince / rastgele kelime
       degisince karar ne siklikla degisiyor?
    4) Hic gormedigi resmi bultenlerdeki yanlis iddialari ne kadar yakaliyor?
    5) Ayni islemleri iddia + kanit metniyle egitilen BERTurk icin tekrarla.
  Sonuclar cikti/berturk_sonuc.json dosyasina yazilir.

  OGRETMEN NOTU: "Ince ayar", hazir egitilmis bir dil modelini kendi
  gorevimize uyarlamaktir. Model Turkceyi zaten "biliyor"; biz ona sadece
  "dogru / yanlis / belirsiz" ayrimini ogretiyoruz. GPU olmadan bu islem
  saatler surer; Colab'da T4 GPU ile yaklasik 10-15 dakika surer.
"""
import sys, os, re, json, random, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

# ---------------- 0) Ayarlar (sabit tohum = tekrarlanabilir sonuç) ----------------
ap = argparse.ArgumentParser()
ap.add_argument("--kucuk_test", action="store_true", help="Kodun calistigini hizlica denemek icin cok kucuk veriyle calistirir")
arg = ap.parse_args()

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ADI = "dbmdz/bert-base-turkish-cased"
SINIFLAR = ["Belirsiz/Karışık", "Doğru", "Yanlış"]
print("Cihaz:", CIHAZ)

# ---------------- 1) Veriyi yükle ----------------
egitim = pd.read_csv(f"{KOK}/veri/egitim.csv"); test = pd.read_csv(f"{KOK}/veri/test.csv")
from huggingface_hub import hf_hub_download
dmm = pd.read_parquet(hf_hub_download("iletisim/dezenformasyon-bultenleri", "data/train-00000-of-00001.parquet", repo_type="dataset"))
dmm = dmm[dmm["claim"].str.len().between(40, 800)]
if arg.kucuk_test:
    egitim, test, dmm = egitim.sample(48, random_state=1), test.sample(40, random_state=1), dmm.sample(20, random_state=1)

PLATFORMLAR = ["Twitter", "Instagram", "Facebook", "TikTok", "YouTube", "WhatsApp", "Telegram"]
desen = re.compile(r"\b(" + "|".join(PLATFORMLAR) + r")", re.IGNORECASE)
tok = AutoTokenizer.from_pretrained(MODEL_ADI)

# ---------------- 2) BERTurk'ü bizim üç sınıfımız için eğiten fonksiyon ----------------
def egit(metinler, etiketler, maks_uzunluk, epok):
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ADI, num_labels=3).to(CIHAZ)
    y = torch.tensor([SINIFLAR.index(e) for e in etiketler])
    # Dengesiz veri: az ornekli siniflarin hatasina daha fazla agirlik ver (kara kutudaki class_weight ile ayni mantik)
    sayilar = torch.bincount(y, minlength=3).float().clamp(min=1)
    agirlik = (len(y) / (3 * sayilar)).to(CIHAZ)
    kodlu = tok(list(metinler), truncation=True, max_length=maks_uzunluk, padding="max_length", return_tensors="pt")
    veri = list(zip(kodlu["input_ids"], kodlu["attention_mask"], y))
    yukleyici = DataLoader(veri, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(opt, int(0.1 * len(yukleyici) * epok), len(yukleyici) * epok)
    kayip_f = torch.nn.CrossEntropyLoss(weight=agirlik)
    model.train()
    for e in range(epok):
        toplam = 0
        for ids, maske, hedef in yukleyici:
            opt.zero_grad()
            cikis = model(input_ids=ids.to(CIHAZ), attention_mask=maske.to(CIHAZ)).logits
            kayip = kayip_f(cikis, hedef.to(CIHAZ)); kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); plan.step()
            toplam += kayip.item()
        print(f"  epok {e+1}/{epok}  ortalama kayip={toplam/len(yukleyici):.4f}")
    model.eval(); return model

@torch.no_grad()

# Eğitilmiş modelle tahmin (64'lük gruplar hâlinde).
def tahmin(model, metinler, maks_uzunluk):
    sonuc = []
    for i in range(0, len(metinler), 64):
        k = tok(list(metinler[i:i+64]), truncation=True, max_length=maks_uzunluk, padding=True, return_tensors="pt").to(CIHAZ)
        sonuc += model(**k).logits.argmax(-1).tolist()
    return np.array([SINIFLAR[j] for j in sonuc])

# Deney 1'in BERTurk sürümü.
def platform_testi(model, maks_uzunluk, ek_metin=None):
    o = test[test["claim"].str.contains(desen)].reset_index(drop=True)
    sozluk = sorted({w for s in egitim["claim"] for w in re.findall(r"\w+", s) if len(w) > 3 and not desen.search(w)})
    asil_metin, pl_metin, rs_metin, kimlik = [], [], [], []
    for i, r in o.iterrows():
        m = r["claim"]; ek = (" " + str(r["evidence"])) if ek_metin else ""
        bul = desen.search(m).group(1)
        asil_metin.append(m + ek)
        for p in PLATFORMLAR:
            if p.lower() != bul.lower(): pl_metin.append(desen.sub(p, m) + ek); kimlik.append(i)
        kel = [k for k in re.findall(r"\w+", m) if len(k) > 3 and not desen.search(k)]
        for _ in range(6):
            rs_metin.append(re.sub(r"\b" + re.escape(random.choice(kel)) + r"\b", random.choice(sozluk), m, count=1) + ek)
    asil = tahmin(model, asil_metin, maks_uzunluk)
    pl = tahmin(model, pl_metin, maks_uzunluk); rs = tahmin(model, rs_metin, maks_uzunluk)
    asil_pl = np.array([asil[i] for i in kimlik]); asil_rs = np.repeat(asil, 6)
    return round(100 * float(np.mean(pl != asil_pl)), 1), round(100 * float(np.mean(rs != asil_rs)), 1), len(o)

# ---------------- 3) İki BERTurk modeli: yalnızca iddia ve iddia + kanıt ----------------
sonuclar = {}
epok = 1 if arg.kucuk_test else 3
for ad, maks, metin_f, dmm_f in [
    ("berturk_sadece_iddia", 128, lambda d: d["claim"], lambda d: d["claim"]),
    ("berturk_iddia_kanit", 512 if not arg.kucuk_test else 64, lambda d: d["claim"] + " " + d["evidence"].astype(str), lambda d: d["claim"] + " " + d["fact_check"]),
]:
    print(f"\n=== {ad} ===")
    model = egit(metin_f(egitim).tolist(), egitim["kategori"].tolist(), maks, epok)
    t = tahmin(model, metin_f(test).tolist(), maks)
    pl, rs, n = platform_testi(model, maks, ek_metin=(ad == "berturk_iddia_kanit"))
    d = tahmin(model, dmm_f(dmm).tolist(), maks)
    sonuclar[ad] = {"test_macroF1": round(f1_score(test["kategori"], t, average="macro"), 3),
                    "sinif_F1": dict(zip(SINIFLAR, [round(x, 3) for x in f1_score(test["kategori"], t, average=None, labels=SINIFLAR)])),
                    "platform_degisim_orani": pl, "rastgele_degisim_orani": rs, "platform_iddia_sayisi": n,
                    "dis_test_yanlis_yakalama": round(100 * float(np.mean(d == "Yanlış")), 1), "dis_test_n": len(dmm),
                    "epok": epok, "maks_uzunluk": maks, "cihaz": CIHAZ}
    print(sonuclar[ad])
    del model
    if CIHAZ == "cuda": torch.cuda.empty_cache()

if not arg.kucuk_test:
    json.dump(sonuclar, open(f"{KOK}/cikti/berturk_sonuc.json", "w"), ensure_ascii=False, indent=2)
    print("\nKaydedildi: cikti/berturk_sonuc.json")
else:
    print("\nKucuk test tamam (sonuclar kaydedilmedi).")
