"""
25_tutarlilik_denetimi.py  —  İZAN NE ZAMAN UYARMALI? GÜVEN PUANI VE KARAR–GEREKÇE TUTARLILIĞI
==============================================================================

AMAÇ (bu dosya ne işe yarar?)
  İzan'ın kararını, yalnızca gerekçe cümlesine bakan ikinci modelin
  kararıyla karşılaştırır. İkisi farklıysa kullanıcı uyarılır. Uyarı verilen
  kararların gerçekten daha sık yanlış olup olmadığını ölçer.

BASİTÇE ANLATIRSAK
  Bir öğrenci "cevap A" deyip gerekçesinde B'yi anlatıyorsa, öğretmen hemen
  "burada bir tutarsızlık var" der. İzan da kendi cevabını kendi
  gerekçesiyle kontrol eder; uyuşmazsa "bana körü körüne güvenme" der.

NE GİRER? (girdi)
  - veri/test.csv
  - cikti/karar_modeli.joblib
  - cikti/gerekceli_karar_modeli.joblib
  - cikti/esik_analizi.json
  - cikti/anket_maddeleri.json
  - cikti/arsiv.csv

NE ÇIKAR? (çıktı)
  - cikti/tutarlilik_denetimi.json

NASIL ÇALIŞTIRILIR?
  python kod/25_tutarlilik_denetimi.py   (Colab defteri, adım 9b)

AYRINTILAR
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

# ---------------- 1) Modelleri ve eşiği yükle ----------------
C = f"{KOK}/cikti"; iz = Izan(C)
test = pd.read_csv(f"{KOK}/veri/test.csv")
km = joblib.load(f"{C}/karar_modeli.joblib"); gm = joblib.load(f"{C}/gerekceli_karar_modeli.joblib")
esik = json.load(open(f"{C}/esik_analizi.json"))["esik_alarm_en_fazla_30"]["esik"]
S = list(km["model"].classes_); iY = S.index("Yanlış")
def karar(P):
    d = P.copy(); d[:, iY] = -1
    return np.where(P[:, iY] >= esik, "Yanlış", np.array(S)[d.argmax(1)])

# ---------------- 2) İki karar: tam kanıtı okuyan model ve yalnızca gerekçe cümlesine bakan model ----------------
tam = karar(km["model"].predict_proba(km["vek"].transform(test["claim"] + " " + test["evidence"].astype(str))))
gerekceli_metin = []
for _, r in test.iterrows():
    cs, g = iz.gerekce_sec(r["claim"], r["evidence"]); gerekceli_metin.append(r["claim"] + " " + (cs[g] if g is not None else ""))
Pg = gm["model"].predict_proba(gm["vek"].transform(gerekceli_metin)); Sg = list(gm["model"].classes_)
ger = np.array(Sg)[Pg.argmax(1)]

# ---------------- 3) Kararlar uyuşuyor mu? Uyuşan ve uyuşmayan kayıtlarda doğruluk ----------------
y = test["kategori"].values
tutarli = tam == ger
def ozet(maske):
    yy, tt = y[maske], tam[maske]; dogru = yy == "Doğru"
    return {"n": int(maske.sum()), "karar_dogruluk_%": round(100 * float(np.mean(tt == yy)), 1),
            "yanlis_alarm_%": (round(100 * float(np.mean(tt[dogru] == "Yanlış")), 1) if dogru.any() else None), "dogru_iddia_n": int(dogru.sum())}
sonuc = {"esik": esik, "tutarli_oran_%": round(100 * float(tutarli.mean()), 1),
         "S1_S2": {"tum": ozet(np.ones(len(y), bool)), "tutarli_uyarisiz": ozet(tutarli), "tutarsiz_uyarili": ozet(~tutarli)},
         "uyarili_kayitlarda_hata_kati": None}

# Uyarı verilen kayıtlarda hata, uyarı verilmeyenlere göre kaç kat sık?
h_t = 1 - np.mean(tam[tutarli] == y[tutarli]); h_u = 1 - np.mean(tam[~tutarli] == y[~tutarli])
sonuc["uyarili_kayitlarda_hata_kati"] = round(float(h_u / h_t), 2)

# ---------------- Dürüst karşılaştırma: basit güven puanı aynı işi görüyor mu? ----------------
# Güven eşiği YALNIZCA eğitim verisinde (5 katlı, katlar dışı tahmin) seçilir: eğitimde kararların %20'si uyarı alır.
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
egitim = pd.read_csv(f"{KOK}/veri/egitim.csv"); metin = lambda d: d["claim"] + " " + d["evidence"].astype(str)
ye = egitim["kategori"].values; oof = np.zeros((len(egitim), len(S)))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(egitim, ye):
    v = clone(km["vek"]); m = clone(km["model"]).fit(v.fit_transform(metin(egitim).iloc[tr]), ye[tr])
    oof[va] = m.predict_proba(v.transform(metin(egitim).iloc[va]))[:, [list(m.classes_).index(s) for s in S]]
guven_f = lambda P, k: P[np.arange(len(P)), [S.index(x) for x in k]]
guven_esigi = float(np.quantile(guven_f(oof, karar(oof)), 0.20))
P_test = km["model"].predict_proba(km["vek"].transform(metin(test)))
guven = guven_f(P_test, tam); hata = tam != y
def uyari_olc(u):
    return {"uyari_orani_%": round(100 * float(u.mean()), 1), "uyarili_hata_%": round(100 * float(hata[u].mean()), 1),
            "uyarisiz_hata_%": round(100 * float(hata[~u].mean()), 1), "hata_kati": round(float(hata[u].mean() / hata[~u].mean()), 2),
            "yakalanan_hata_%": round(100 * float(hata[u].sum() / hata.sum()), 1),
            "uyarisiz_kayitlarda_hep_yanlis_deme_dogrulugu_%": round(100 * float(np.mean(y[~u] == "Yanlış")), 1)}
dusuk = guven < guven_esigi
birlesik = dusuk | ~tutarli
ayni_oran = np.isin(np.arange(len(y)), np.argsort(guven)[:int(birlesik.sum())])
sonuc["guven_esigi"] = round(guven_esigi, 3)
sonuc["uyari_karsilastirma"] = {"yalnizca_tutarlilik": uyari_olc(~tutarli), "yalnizca_dusuk_guven": uyari_olc(dusuk),
                                "birlesik_izan": uyari_olc(birlesik), "ayni_oranda_dusuk_guven": uyari_olc(ayni_oran)}
sonuc["taban_hep_yanlis_dogruluk_%"] = round(100 * float(np.mean(y == "Yanlış")), 1)
# S3: etiket ters cevrildiginde (Yanlis <-> Dogru) gerekce modeli celiskiyi yakalar mi?
ters = {"Yanlış": "Doğru", "Doğru": "Yanlış"}
maske = np.isin(tam, ["Yanlış", "Doğru"])
cevrik = np.array([ters[t] for t in tam[maske]])
sonuc["S3_ters_etiket_yakalama_%"] = round(100 * float(np.mean(cevrik != ger[maske])), 1)
sonuc["S3_n"] = int(maske.sum())
# Anketteki uc manipule madde icin gercek ornek

# ---------------- 4) Anketteki bilerek ters gösterilen 3 madde denetimde yakalanıyor mu? ----------------
M = json.load(open(f"{C}/anket_maddeleri.json")) if os.path.exists(f"{C}/anket_maddeleri.json") else []   # anket dosyası yoksa bu adım atlanır
a = pd.read_csv(f"{C}/arsiv.csv")
ornek = []
for m in M:
    if not m["manipule"]: continue
    r = a[a["claim"] == m["iddia"]].iloc[0]; cs, g = iz.gerekce_sec(r["claim"], r["evidence"])
    p = gm["model"].predict(gm["vek"].transform([r["claim"] + " " + cs[g]]))[0]
    ornek.append({"no": m["no"], "gosterilen": m["izan_gosterilen_etiket"], "gerekce_modelinin_karari": p, "celiski_yakalandi": p != m["izan_gosterilen_etiket"]})
sonuc["anket_manipule_maddeler"] = ornek
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
json.dump(sonuc, open(f"{C}/tutarlilik_denetimi.json", "w"), ensure_ascii=False, indent=2)
