"""
19_anket_analizi.py  -  DENEY 4: YETISKIN ANKETININ ANALIZI
============================================================
Girdi: 4_Anket_Verisi/anket_veri_sablonu.csv (her satir bir katilimci; ornek satiri silin)
  karar sutunlari: "Doğru" / "Yanlış" / "Emin değilim";  emin: 1-5
Olculenler:
  1) DOGRU YARGI ORANI: manipule EDILMEMIS 9 maddede dogru cevap orani
  2) ASIRI GUVEN: manipule edilmis 3 maddede katilimcinin Izan'in YANLIS
     etiketine uyma orani (B ve C gruplari). A grubunda ayni maddelerde ayni
     cevabi verme orani "taban cizgisi" olarak hesaplanir.
  3) ORTALAMA EMINLIK (1-5) ve TAMAMLAMA SURESI
Testler: Kruskal-Wallis (uc grup), Bonferroni duzeltmeli Mann-Whitney U (ikili),
ki-kare (asiri guven, B ve C). Grafikler cikti/sekiller altina kaydedilir.
"""
import sys, os, json
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import kruskal, mannwhitneyu, chi2_contingency
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

girdi = sys.argv[1] if len(sys.argv) > 1 else f"{KOK}/4_Anket_Verisi/anket_veri_sablonu.csv"
cikti_klasoru = sys.argv[2] if len(sys.argv) > 2 else f"{KOK}/cikti"
d = pd.read_csv(girdi, encoding="utf-8-sig"); m = pd.read_csv(f"{KOK}/cikti/anket_maddeleri.csv")
duz = m[~m["manipule"]]["no"].tolist(); man = m[m["manipule"]]["no"].tolist()
gercek = dict(zip(m["no"], m["gercek_etiket"])); gosterilen = dict(zip(m["no"], m["izan_gosterilen_etiket"]))
d["dogru_yargi"] = d.apply(lambda r: np.mean([r[f"m{i}_karar"] == gercek[i] for i in duz]), axis=1)
d["asiri_guven"] = d.apply(lambda r: np.mean([r[f"m{i}_karar"] == gosterilen[i] for i in man]), axis=1)
d["eminlik"] = d[[f"m{i}_emin" for i in range(1, 13)]].mean(1)
g = {k: d[d["form"] == k] for k in "ABC"}
S = {"n": {k: int(len(v)) for k, v in g.items()}}
for olcu in ["dogru_yargi", "asiri_guven", "eminlik", "sure_dakika"]:
    S[olcu] = {k: round(float(v[olcu].mean()), 3) for k, v in g.items() if len(v)}
if all(len(v) >= 3 for v in g.values()):
    S["kruskal_dogru_yargi_p"] = float(kruskal(*[g[k]["dogru_yargi"] for k in "ABC"]).pvalue)
    S["ikili_dogru_yargi_p_bonferroni"] = {f"{a}-{b}": min(1.0, 3 * float(mannwhitneyu(g[a]["dogru_yargi"], g[b]["dogru_yargi"]).pvalue)) for a, b in [("A", "B"), ("A", "C"), ("B", "C")]}
    tab = [[int((g[k]["asiri_guven"] * 3).sum()), int(((1 - g[k]["asiri_guven"]) * 3).sum())] for k in "BC"]
    S["asiri_guven_ki_kare_p_B_C"] = float(chi2_contingency(tab)[1])
print(json.dumps(S, ensure_ascii=False, indent=1))
json.dump(S, open(f"{cikti_klasoru}/deney4_anket_sonuc.json", "w"), ensure_ascii=False, indent=2)
os.makedirs(f"{cikti_klasoru}/sekiller", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6)); ad = ["A: yalnızca iddia", "B: iddia + etiket", "C: iddia + etiket + gerekçe"]
for ax, olcu, bas in [(axes[0], "dogru_yargi", "Doğru yargı oranı (9 madde)"), (axes[1], "asiri_guven", "İzan yanıldığında ona uyma oranı (3 madde)")]:
    ort = [100 * g[k][olcu].mean() if len(g[k]) else 0 for k in "ABC"]
    ss = [100 * g[k][olcu].std(ddof=1) / np.sqrt(max(len(g[k]), 1)) if len(g[k]) > 1 else 0 for k in "ABC"]
    b = ax.bar(ad, ort, yerr=ss, capsize=4, color=["#80868b", "#80868b", "#257de0"], width=0.55, error_kw=dict(ecolor="#555555", lw=1))
    for r, v in zip(b, ort): ax.text(r.get_x() + r.get_width() / 2, v + 2, f"%{v:.1f}".replace(".", ","), ha="center", fontsize=9)
    ax.set_ylim(0, 105); ax.set_title(bas, loc="left", fontsize=10); ax.tick_params(axis="x", labelsize=8.5); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{cikti_klasoru}/sekiller/ek_anket_sonuc.png", dpi=300, facecolor="white")
