"""
deney4_anket.py: Deney 4, gerekçe insanlara yardım ediyor mu?

Dört grup aynı 12 iddiayı değerlendirir. A: yalnızca karar, B: karar + yaygın yöntemin
gerekçesi, C: karar + İzan'ın gerekçesi, D: yalnızca İzan'ın gerekçesi. A, B ve C'de üç
iddianın kararı bilerek ters gösterilir. İkinci bölümde uzman puanları karşılaştırılır.

Katılımcılara yanıtlarının yalnızca toplu kullanılacağı söylendiği için tek tek yanıtlar
bu depoda paylaşılmaz; kod, yanıt tablosu ekipte bulunan bilgisayarda çalışır.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal, wilcoxon
from araclar import ANA, TOHUM, sonuc_kaydet, cubuk_grafik

YANIT = ANA + "/anket/yanitlar"
maddeler = pd.read_csv(ANA + "/anket/anket_maddeleri.csv")               # 12 iddia ve gerçek cevapları
yanit = pd.read_csv(YANIT + "/anket_verisi_birlesik.csv")                # her satır bir katılımcı

# ---------- 1) Her katılımcı için dört ölçü ----------
gercek = dict(zip(maddeler["no"], maddeler["gercek_etiket"]))            # iddianın gerçek kararı
gosterilen = dict(zip(maddeler["no"], maddeler["izan_gosterilen_etiket"]))   # ankette gösterilen karar
ters = maddeler[maddeler["manipule"]]["no"].tolist()                     # kararı ters gösterilen üç iddia
dogrular = [n for n in gercek if n not in ters and gercek[n] == "Doğru"]
yanlislar = [n for n in gercek if n not in ters and gercek[n] == "Yanlış"]

def karar(kisi, no):
    """Dört seçenekli cevabı "Doğru" ya da "Yanlış" kararına çevirir."""
    return "Doğru" if "doğru" in str(kisi[f"m{no}_karar"]).lower() else "Yanlış"

def olculer(kisi):
    dogru_deme = lambda liste: np.mean([karar(kisi, n) == "Doğru" for n in liste])           # "doğru" deme oranı
    paylasma = lambda liste: np.mean([kisi[f"m{n}_paylas"] == "Evet" for n in liste])        # paylaşma oranı
    return pd.Series({
        "ayirt_etme": dogru_deme(dogrular) - dogru_deme(yanlislar),      # 0: ayırt edemiyor, 1: kusursuz
        "yanlis_karara_uyma": np.nan if kisi["form"] == "D" else np.mean([karar(kisi, n) == gosterilen[n] for n in ters]),
        "paylasma_ayirt_etmesi": paylasma(dogrular) - paylasma(yanlislar),
        "ters_iddiada_dogru_karar": np.mean([karar(kisi, n) == gercek[n] for n in ters])})

yanit = pd.concat([yanit, yanit.apply(olculer, axis=1)], axis=1)
ORTAK = ["ayirt_etme", "yanlis_karara_uyma", "paylasma_ayirt_etmesi", "ters_iddiada_dogru_karar"]
sonuc = {"kisi_sayisi": yanit["form"].value_counts().sort_index().to_dict(),
         "grup_ortalamalari": yanit.groupby("form")[ORTAK].mean().round(3).to_dict()}

# ---------- 2) Gruplar arasındaki fark şans eseri mi? ----------
HIPOTEZ = [("ayirt_etme", "C", "A"), ("ayirt_etme", "C", "B"), ("yanlis_karara_uyma", "C", "A"), ("yanlis_karara_uyma", "C", "B"),
           ("paylasma_ayirt_etmesi", "C", "A"), ("paylasma_ayirt_etmesi", "C", "B"),
           ("ters_iddiada_dogru_karar", "D", "A"), ("ters_iddiada_dogru_karar", "D", "B"), ("ters_iddiada_dogru_karar", "D", "C")]
grup = lambda ad, olcu: yanit[yanit["form"] == ad][olcu].dropna()        # bir grubun ölçüleri
sonuc["dort_grup_p"] = {o: round(kruskal(*[grup(g, o) for g in "ABCD" if len(grup(g, o))]).pvalue, 3) for o in ORTAK}
p = [mannwhitneyu(grup(x, o), grup(y, o)).pvalue for o, x, y in HIPOTEZ]
onceki, duzeltilmis = 0, {}
for sira, i in enumerate(np.argsort(p)):                                 # Holm düzeltmesi: çok test yapılınca p değeri büyütülür
    onceki = max(onceki, min(1, p[i] * (len(p) - sira)))
    duzeltilmis[" ".join(HIPOTEZ[i])] = round(onceki, 3)
sonuc["ikili_karsilastirma_p"] = duzeltilmis

# ---------- 3) Uzman değerlendirmesi ----------
if os.path.exists(YANIT + "/uzman_birlesik.csv"):
    uzman = pd.read_csv(YANIT + "/uzman_birlesik.csv")                   # her satır bir uzman
    anahtar = pd.read_csv(ANA + "/anket/gizli/uzman_anahtar_GIZLI.csv")  # hangi cümle İzan'ındı? (uzmanlar bilmiyordu)
    izan = np.array([[u[f"m{n}_g{h}"] for n, h in zip(anahtar["no"], anahtar["izan_hangisi"])] for _, u in uzman.iterrows()], float)
    yaygin = np.array([[u[f"m{n}_g{3 - h}"] for n, h in zip(anahtar["no"], anahtar["izan_hangisi"])] for _, u in uzman.iterrows()], float)
    fark, uretec, ornek = izan - yaygin, np.random.default_rng(TOHUM), []
    for _ in range(10000):                                               # uzmanları ve iddiaları yeniden örnekle
        ornek.append(fark[np.ix_(uretec.integers(0, len(fark), len(fark)), uretec.integers(0, 10, 10))].mean())
    sonuc["uzman"] = {"uzman_sayisi": len(uzman), "izan_puani": round(izan.mean(), 2), "yaygin_yontem_puani": round(yaygin.mean(), 2),
                      "fark": round(fark.mean(), 2), "guven_araligi": np.percentile(ornek, [2.5, 97.5]).round(2).tolist()}

sonuc_kaydet("deney4", sonuc)
cubuk_grafik("deney4_ayirt_etme", "Doğruyu yanlıştan ayırt etme", sonuc["grup_ortalamalari"]["ayirt_etme"], "0-1")
