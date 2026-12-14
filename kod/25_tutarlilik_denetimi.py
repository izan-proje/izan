"""
25_tutarlilik_denetimi.py  -  KARAR-GEREKCE TUTARLILIK DENETIMI
================================================================
Yeni fikir: Izan iki ayri yoldan karar verir.
  (1) Tam karar modeli: iddia + kanit metninin TAMAMI
  (2) Gerekce modeli:   iddia + YALNIZCA Izan'in sectigi gerekce cumlesi (17. dosya)
Iki yol ayni karari veriyorsa karar gerekceyle TUTARLIDIR. Farkli karar
veriyorsa Izan kullaniciya "Bu kararin gosterdigim gerekceyle desteklendiginden
emin degilim, kaynagi kendiniz okuyun" uyarisi gosterir.

Sorular:
  S1) Uyari verilen kayitlarda karar gercekten daha mi sik yanlis? (uyari anlamli mi?)
  S2) Uyari verilmeyen kayitlarda yanlis alarm ve basari nasil?
  S3) Birisi ya da bir hata Izan'in etiketini TERS cevirirse (anketteki gibi),
      gerekce modeli bu celiskiyi ne siklikla yakalar?
Esik: tam model icin 24. dosyada secilen esik (yanlis alarm <= %30) kullanilir.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
from sklearn.metrics import f1_score
from izan_cekirdek import Izan

C = f"{KOK}/cikti"; iz = Izan(C)
test = pd.read_csv(f"{KOK}/veri/test.csv")
km = joblib.load(f"{C}/karar_modeli.joblib"); gm = joblib.load(f"{C}/gerekceli_karar_modeli.joblib")
esik = json.load(open(f"{C}/esik_analizi.json"))["esik_alarm_en_fazla_30"]["esik"]
S = list(km["model"].classes_); iY = S.index("Yanlış")
def karar(P):
    d = P.copy(); d[:, iY] = -1
    return np.where(P[:, iY] >= esik, "Yanlış", np.array(S)[d.argmax(1)])
tam = karar(km["model"].predict_proba(km["vek"].transform(test["claim"] + " " + test["evidence"].astype(str))))
gerekceli_metin = []
for _, r in test.iterrows():
    cs, g = iz.gerekce_sec(r["claim"], r["evidence"]); gerekceli_metin.append(r["claim"] + " " + (cs[g] if g is not None else ""))
Pg = gm["model"].predict_proba(gm["vek"].transform(gerekceli_metin)); Sg = list(gm["model"].classes_)
ger = np.array(Sg)[Pg.argmax(1)]
y = test["kategori"].values
tutarli = tam == ger
def ozet(maske):
    yy, tt = y[maske], tam[maske]; dogru = yy == "Doğru"
    return {"n": int(maske.sum()), "karar_dogruluk_%": round(100 * float(np.mean(tt == yy)), 1),
            "yanlis_alarm_%": (round(100 * float(np.mean(tt[dogru] == "Yanlış")), 1) if dogru.any() else None), "dogru_iddia_n": int(dogru.sum())}
sonuc = {"esik": esik, "tutarli_oran_%": round(100 * float(tutarli.mean()), 1),
         "S1_S2": {"tum": ozet(np.ones(len(y), bool)), "tutarli_uyarisiz": ozet(tutarli), "tutarsiz_uyarili": ozet(~tutarli)},
         "uyarili_kayitlarda_hata_kati": None}
h_t = 1 - np.mean(tam[tutarli] == y[tutarli]); h_u = 1 - np.mean(tam[~tutarli] == y[~tutarli])
sonuc["uyarili_kayitlarda_hata_kati"] = round(float(h_u / h_t), 2)
# S3: etiket ters cevrildiginde (Yanlis <-> Dogru) gerekce modeli celiskiyi yakalar mi?
ters = {"Yanlış": "Doğru", "Doğru": "Yanlış"}
maske = np.isin(tam, ["Yanlış", "Doğru"])
cevrik = np.array([ters[t] for t in tam[maske]])
sonuc["S3_ters_etiket_yakalama_%"] = round(100 * float(np.mean(cevrik != ger[maske])), 1)
sonuc["S3_n"] = int(maske.sum())
# Anketteki uc manipule madde icin gercek ornek
M = json.load(open(f"{C}/anket_maddeleri.json")); a = pd.read_csv(f"{C}/arsiv.csv")
ornek = []
for m in M:
    if not m["manipule"]: continue
    r = a[a["claim"] == m["iddia"]].iloc[0]; cs, g = iz.gerekce_sec(r["claim"], r["evidence"])
    p = gm["model"].predict(gm["vek"].transform([r["claim"] + " " + cs[g]]))[0]
    ornek.append({"no": m["no"], "gosterilen": m["izan_gosterilen_etiket"], "gerekce_modelinin_karari": p, "celiski_yakalandi": p != m["izan_gosterilen_etiket"]})
sonuc["anket_manipule_maddeler"] = ornek
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
json.dump(sonuc, open(f"{C}/tutarlilik_denetimi.json", "w"), ensure_ascii=False, indent=2)
