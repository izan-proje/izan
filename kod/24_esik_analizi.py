"""
24_esik_analizi.py  —  YANLIŞ ALARMI AZALTAN KARAR EŞİĞİ
========================================================

AMAÇ (bu dosya ne işe yarar?)
  Modelin "yanlış" demesi için gereken en düşük güveni (eşiği) yalnızca
  eğitim verisinde 5 katlı çapraz doğrulamayla seçer; sonra test ve
  bültenlerde bir kez ölçer.

BASİTÇE ANLATIRSAK
  Hakem, emin olmadan kırmızı kart göstermemeli. Modele "Yanlış demeden önce
  yeterince emin ol" diyoruz. Ne kadar emin olması gerektiğini sınav
  sorularına bakmadan, yalnızca alıştırma sorularıyla belirliyoruz.

NE GİRER? (girdi)
  - veri/egitim.csv
  - veri/test.csv
  - cikti/karar_modeli.joblib
  - İnternet: resmî bültenler

NE ÇIKAR? (çıktı)
  - cikti/esik_analizi.json
  - cikti/sekiller/ek_esik.png

NASIL ÇALIŞTIRILIR?
  python kod/24_esik_analizi.py   (Colab defteri, adım 9b)

AYRINTILAR
  Sorun: Izan karar modeli dogru iddialarin cogunu da "Yanlis" diye isaretliyor
  (yanlis alarm). Nedeni: verinin %86'si "Yanlis"; model "Yanlis" demeye egilimli.

  Fikir: Model her iddia icin uc sinifin olasiligini verir. Normalde en yuksek
  olasilikli sinif secilir. Biz "Yanlis" demek icin daha yuksek bir guven
  isteyebiliriz:  P(Yanlis) >= esik  ise "Yanlis", degilse diger iki siniftan
  olasiligi yuksek olan secilir. Esik buyudukce yanlis alarm azalir ama bazi
  yanlis iddialar da kacirilir. Bu bir DENGE (trade-off) sorusudur.

  Hile yapmamak icin esik TEST verisine bakilarak SECILMEZ: egitim verisinde
  5 katli capraz dogrulama ile "kati disi" olasiliklar hesaplanir, esik orada
  secilir, sonra test verisinde ve hic gorulmemis bultenlerde BIR KEZ olculur.
  Iki esik raporlanir:
    - Makro F1'i en yuksek yapan esik
    - Yanlis alarmi en fazla %30 tutup yanlis yakalamayi en yuksek yapan esik
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

C = f"{KOK}/cikti"

# ---------------- 0) Veri ve İzan karar modeli ----------------
egitim = pd.read_csv(f"{KOK}/veri/egitim.csv"); test = pd.read_csv(f"{KOK}/veri/test.csv")
km = joblib.load(f"{C}/karar_modeli.joblib")
metin = lambda d: d["claim"] + " " + d["evidence"].astype(str)
siniflar = list(km["model"].classes_); iY = siniflar.index("Yanlış")

# Eşikli karar: "Yanlış" olasılığı eşiği geçmezse diğer iki sınıftan biri seçilir.
def karar(P, esik):
    """P(Yanlis) >= esik ise Yanlis; degilse diger iki siniftan olasiligi yuksek olan"""
    diger = P.copy(); diger[:, iY] = -1
    return np.where(P[:, iY] >= esik, "Yanlış", np.array(siniflar)[diger.argmax(1)])

# Başarı (Makro F1), yanlış iddiaları yakalama ve yanlış alarm oranı.
def olc(y, t):
    y = np.asarray(y); dogru = y == "Doğru"; yanlis = y == "Yanlış"
    return {"macroF1": round(float(f1_score(y, t, average="macro")), 3),
            "yanlis_yakalama": round(100 * float(np.mean(t[yanlis] == "Yanlış")), 1),
            "yanlis_alarm_dogru_iddialarda": round(100 * float(np.mean(t[dogru] == "Yanlış")), 1)}

# 1) Egitimde kati disi olasiliklar (esik secimi icin)
oof = np.zeros((len(egitim), len(siniflar)))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(egitim, egitim["kategori"]):
    v = clone(km["vek"]); m = clone(km["model"])
    m.fit(v.fit_transform(metin(egitim.iloc[tr])), egitim["kategori"].iloc[tr])
    p = m.predict_proba(v.transform(metin(egitim.iloc[va])))
    oof[va] = p[:, [list(m.classes_).index(s) for s in siniflar]]
esikler = np.round(np.arange(0.30, 0.96, 0.01), 2)
ayar = [{"esik": float(e), **olc(egitim["kategori"], karar(oof, e))} for e in esikler]
e_f1 = max(ayar, key=lambda r: r["macroF1"])["esik"]
uygun = [r for r in ayar if r["yanlis_alarm_dogru_iddialarda"] <= 30]
e_alarm = max(uygun, key=lambda r: r["yanlis_yakalama"])["esik"] if uygun else None
print("Secilen esikler (egitimde):", e_f1, e_alarm)

# 2) Test ve bultenlerde bir kez olcum
Pt = km["model"].predict_proba(km["vek"].transform(metin(test)))
from huggingface_hub import hf_hub_download
dmm = pd.read_parquet(hf_hub_download("iletisim/dezenformasyon-bultenleri", "data/train-00000-of-00001.parquet", repo_type="dataset"))
dmm = dmm[dmm["claim"].str.len().between(40, 800)].copy()
Pb = km["model"].predict_proba(km["vek"].transform(dmm["claim"] + " " + dmm["fact_check"]))
def tam(esik):
    t = karar(Pt, esik)
    return {**olc(test["kategori"], t), "bulten_yanlis_yakalama": round(100 * float(np.mean(karar(Pb, esik) == "Yanlış")), 1)}
sonuc = {"standart_karar_argmax": {**olc(test["kategori"], np.array(siniflar)[Pt.argmax(1)]),
                                   "bulten_yanlis_yakalama": round(100 * float(np.mean(np.array(siniflar)[Pb.argmax(1)] == "Yanlış")), 1)},
         "esik_makroF1": {"esik": e_f1, **tam(e_f1)},
         "esik_alarm_en_fazla_30": ({"esik": e_alarm, **tam(e_alarm)} if e_alarm else None),
         "egrisi_test": [{"esik": float(e), **tam(e)} for e in esikler[::5]],
         "bulten_n": int(len(dmm)), "test_dogru_n": int((test["kategori"] == "Doğru").sum())}
print(json.dumps({k: v for k, v in sonuc.items() if k != "egrisi_test"}, ensure_ascii=False, indent=1))
json.dump(sonuc, open(f"{C}/esik_analizi.json", "w"), ensure_ascii=False, indent=2)

# 3) Sekil: denge egrisi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as tk
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
E = [tam(e) for e in esikler]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.plot(esikler, [r["yanlis_yakalama"] for r in E], color="#257de0", lw=2, label="FCTR testinde yanlış iddiaları yakalama")
ax.plot(esikler, [r["bulten_yanlis_yakalama"] for r in E], color="#257de0", lw=2, ls="--", label="Hiç görülmemiş bültenlerde yakalama")
ax.plot(esikler, [r["yanlis_alarm_dogru_iddialarda"] for r in E], color="#f47230", lw=2, label="Yanlış alarm (doğru iddialara \"yanlış\" deme)")
for e, ad in [(e_f1, "Makro F1'e göre\nseçilen eşik"), (e_alarm, "Alarm ≤ %30\nkoşuluyla seçilen eşik")]:
    if e: ax.axvline(e, color="#80868b", lw=1, ls=":"); ax.text(e + 0.005, 4, ad, fontsize=8, color="#5f6368")
ax.set_xlabel("\"Yanlış\" demek için gereken en düşük olasılık (eşik)"); ax.set_ylabel("Oran (%)"); ax.set_ylim(0, 102)
ax.xaxis.set_major_formatter(tk.FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))
ax.legend(fontsize=8, loc="lower left", frameon=False); ax.set_title("Eşik seçimi: yakalama ve yanlış alarm dengesi", fontsize=11)
plt.tight_layout(); plt.savefig(f"{C}/sekiller/ek_esik.png", dpi=300); print("sekil kaydedildi")
