"""
20_uzman_analizi.py  -  UZMAN DEGERLENDIRMESININ ANALIZI
=========================================================
Girdi: 4_Anket_Verisi/uzman_veri_sablonu.csv (her satir bir uzman; ornek satiri silin)
Gizli anahtar (cikti/uzman_anahtar_GIZLI.csv) hangi gerekcenin Izan'in oldugunu
soyler. Hesaplananlar:
  - Izan gerekcelerinin ve standart XAI gerekcelerinin ortalama puani (1-5),
    eslestirilmis Wilcoxon testi
  - Izan'in tercih edilme orani (esitler haric), ikiterimli (binom) test
  - SUS kullanilabilirlik puani (0-100). 68 ustu "ortalamanin ustu" kabul edilir.
"""
import sys, os, json
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
girdi = sys.argv[1] if len(sys.argv) > 1 else f"{KOK}/4_Anket_Verisi/uzman_veri_sablonu.csv"
cikti_klasoru = sys.argv[2] if len(sys.argv) > 2 else f"{KOK}/cikti"
d = pd.read_csv(girdi, encoding="utf-8-sig"); a = pd.read_csv(f"{KOK}/cikti/uzman_anahtar_GIZLI.csv")
iz, st, tercih_izan, tercih_std = [], [], 0, 0
for _, r in d.iterrows():
    for _, k in a.iterrows():
        i, h = int(k["no"]), int(k["izan_hangisi"]); o = 2 if h == 1 else 1
        iz.append(r[f"m{i}_g{h}"]); st.append(r[f"m{i}_g{o}"])
        t = str(r[f"m{i}_tercih"])
        tercih_izan += t == str(h); tercih_std += t == str(o)
iz, st = np.array(iz, float), np.array(st, float)
sus = []
for _, r in d.iterrows():
    p = [r[f"sus{i}"] for i in range(1, 11)]
    sus.append(2.5 * sum((p[i] - 1) if i % 2 == 0 else (5 - p[i]) for i in range(10)))
S = {"uzman_sayisi": int(len(d)), "izan_ort_puan": round(float(iz.mean()), 2), "standart_ort_puan": round(float(st.mean()), 2),
     "izan_tercih": int(tercih_izan), "standart_tercih": int(tercih_std),
     "izan_tercih_orani": round(100 * tercih_izan / max(1, tercih_izan + tercih_std), 1), "sus_ort": round(float(np.mean(sus)), 1)}
if len(iz) >= 6 and np.any(iz != st): S["wilcoxon_p"] = float(wilcoxon(iz, st).pvalue)
if tercih_izan + tercih_std > 0: S["binom_p"] = float(binomtest(tercih_izan, tercih_izan + tercih_std, 0.5).pvalue)
print(json.dumps(S, ensure_ascii=False, indent=1))
json.dump(S, open(f"{cikti_klasoru}/uzman_sonuc.json", "w"), ensure_ascii=False, indent=2)
