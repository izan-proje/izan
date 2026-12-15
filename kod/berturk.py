"""
berturk.py — BÜYÜK DİL MODELİ DE KOPYA ÇEKİYOR MU? (GPU gerekir, ~15 dakika)
==========================================================================

AMAÇ
  Türkçe BERT modelini (BERTurk) aynı eğitim verisiyle eğitir ve Deney 1'in
  kısayol testini ve Deney 3'ün dış testini bu modelde tekrarlar. Böylece
  bulgunun yalnızca basit modele özgü olmadığı sınanır.

BASİTÇE ANLATIRSAK
  Kopya çekme sorunu yalnızca "küçük öğrenci"de mi var, yoksa çok daha
  büyük ve güçlü bir modelde de mi? Aynı sınavı ona da yapıyoruz.

NE GİRER?
  veri/egitim.csv, veri/test.csv, veri/bulten_test.csv
  BERTurk modeli (dbmdz/bert-base-turkish-cased; ilk çalıştırmada Drive'daki önbelleğe iner)

NE ÇIKAR?
  cikti/sonuclar/berturk.json, cikti/sekiller/berturk_kisayol.png

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py berturk
  Hızlı deneme (çok küçük veri, sonuç kaydetmez): python kod/berturk.py --kucuk_test
"""
import sys, random, argparse
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from ortak import (SINIFLAR, PLATFORM_DESEN, TOHUM, VURGU, GRI, oku, olc, iddia_kanit, platform_testi, json_yaz, json_oku,
                   sekil_hazirla, sekil_kaydet, cubuk_yazisi)
import re

ap = argparse.ArgumentParser(); ap.add_argument("--kucuk_test", action="store_true"); arg = ap.parse_args()
random.seed(TOHUM); np.random.seed(TOHUM); torch.manual_seed(TOHUM)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"; MODEL_ADI = "dbmdz/bert-base-turkish-cased"
egitim, test, bulten = oku("egitim"), oku("test"), oku("bulten")
if arg.kucuk_test:
    egitim, test, bulten = egitim.sample(48, random_state=1), test.sample(40, random_state=1), bulten.sample(20, random_state=1)
tok = AutoTokenizer.from_pretrained(MODEL_ADI)
print("Cihaz:", CIHAZ)

def egit(metinler, etiketler, maks, epok):
    """Sınıf ağırlıklı kayıpla ince ayar (veri %86 'Yanlış' olduğu için)."""
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ADI, num_labels=3).to(CIHAZ)
    y = torch.tensor([SINIFLAR.index(e) for e in etiketler])
    agirlik = (len(y) / (3 * torch.bincount(y, minlength=3).float().clamp(min=1))).to(CIHAZ)
    k = tok(list(metinler), truncation=True, max_length=maks, padding="max_length", return_tensors="pt")
    yuk = DataLoader(list(zip(k["input_ids"], k["attention_mask"], y)), batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(TOHUM))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(opt, int(0.1 * len(yuk) * epok), len(yuk) * epok)
    kayip_f = torch.nn.CrossEntropyLoss(weight=agirlik); model.train()
    for e in range(epok):
        toplam = 0
        for ids, maske, hedef in yuk:
            opt.zero_grad(); kayip = kayip_f(model(input_ids=ids.to(CIHAZ), attention_mask=maske.to(CIHAZ)).logits, hedef.to(CIHAZ))
            kayip.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); plan.step(); toplam += kayip.item()
        print(f"  epok {e + 1}/{epok}  ortalama kayıp={toplam / len(yuk):.4f}")
    model.eval(); return model

@torch.no_grad()
def tahmin_et(model, metinler, maks):
    out = []
    for i in range(0, len(metinler), 64):
        k = tok(list(metinler[i:i + 64]), truncation=True, max_length=maks, padding=True, return_tensors="pt").to(CIHAZ)
        out += model(**k).logits.argmax(-1).tolist()
    return np.array([SINIFLAR[j] for j in out])

o = test[test["claim"].str.contains(PLATFORM_DESEN)].reset_index(drop=True)
sozluk = sorted({w for s in egitim["claim"] for w in re.findall(r"\w+", s) if len(w) > 3 and not PLATFORM_DESEN.search(w)})
sonuc, epok = {}, (1 if arg.kucuk_test else 3)
for ad, maks, metin in [("yalnizca_iddia", 128, lambda d: d["claim"]), ("iddia_kanit", 64 if arg.kucuk_test else 512, iddia_kanit)]:
    print(f"\n=== BERTurk: {ad} ===")
    model = egit(metin(egitim).tolist(), egitim["kategori"].tolist(), maks, epok)
    random.seed(TOHUM)
    pl, rs = platform_testi(lambda xs: tahmin_et(model, xs, maks), o["claim"].tolist(), sozluk,
                            ekler=o["evidence"].astype(str).tolist() if ad == "iddia_kanit" else None)
    sonuc[ad] = {**olc(test["kategori"], tahmin_et(model, metin(test).tolist(), maks)),
                 "platform_degisim": round(100 * pl.mean(), 1), "rastgele_degisim": round(100 * rs.mean(), 1), "platform_iddia_n": int(len(o)),
                 "bulten_yakalama": round(100 * float(np.mean(tahmin_et(model, metin(bulten).tolist(), maks) == "Yanlış")), 1),
                 "epok": epok, "maks_uzunluk": maks, "cihaz": CIHAZ}
    print(sonuc[ad]); del model
    if CIHAZ == "cuda": torch.cuda.empty_cache()
if arg.kucuk_test:
    sys.exit("Küçük test tamam (sonuç kaydedilmedi).")
json_yaz("berturk", sonuc)

plt = sekil_hazirla(); d1 = json_oku("deney1")["kara_kutu"]
adlar = ["Kara kutu\n(TF-IDF, yalnızca iddia)", "BERTurk\n(yalnızca iddia)", "BERTurk\n(iddia + kanıt)"]
pl = [d1["platform_degisim"], sonuc["yalnizca_iddia"]["platform_degisim"], sonuc["iddia_kanit"]["platform_degisim"]]
rs = [d1["rastgele_degisim"], sonuc["yalnizca_iddia"]["rastgele_degisim"], sonuc["iddia_kanit"]["rastgele_degisim"]]
fig, ax = plt.subplots(figsize=(7, 3.5)); x = np.arange(3)
b1 = ax.bar(x - 0.18, pl, 0.36, color=VURGU, label="Platform adı değişince"); b2 = ax.bar(x + 0.18, rs, 0.36, color=GRI, label="Rastgele kelime değişince")
cubuk_yazisi(ax, b1, "%{:.1f}"); cubuk_yazisi(ax, b2, "%{:.1f}")
ax.set_xticks(x, adlar, fontsize=8.5); ax.set_ylabel("Kararın değiştiği deneme (%)"); ax.legend(frameon=False, fontsize=8.5)
ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True); ax.set_title("Büyük dil modeli de kopya çekiyor mu?")
sekil_kaydet(fig, "berturk_kisayol")
