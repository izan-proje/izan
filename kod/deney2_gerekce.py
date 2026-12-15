"""
deney2_gerekce.py — DENEY 2: GÖSTERİLEN GEREKÇE UZMANIN GEREKÇESİNE BENZİYOR MU? (AS2)
===================================================================================

AMAÇ
  İzan'ın gerekçe seçicisinin seçtiği cümleyi; yaygın açıklama yönteminin
  (kelime ağırlıkları), basit yöntemlerin ve rastgele bir cümlenin seçtiği
  cümleyle karşılaştırır. Ölçüt, doğrulayıcının yazdığı özettir.

BASİTÇE ANLATIRSAK
  Doğrulayıcı bir iddiayı çürütürken özetinde bir cümleyle "asıl nedeni"
  yazar. Biz de soruyoruz: model kanıt metninden hangi cümleyi gösteriyor,
  ve o cümle doğrulayıcının yazdığına ne kadar benziyor?

ÜÇ ÖLÇÜT
  1) Düzeltici bilgi: cümlenin, özette olup iddiada olmayan kelimelerle örtüşmesi (F1)
  2) Özetin tamamı: cümlenin özetin bütün kelimeleriyle örtüşmesi (F1)
  3) Anlam: cümle ile özet arasındaki anlam benzerliği (kosinüs; kelimeler farklı olsa da)
  Ayrıca kapsayıcılık: gerekçe cümlesi metinden çıkarılınca modelin güveni ne kadar düşüyor?

NE GİRER?
  veri/test.csv, cikti/modeller/karar.joblib, cikti/modeller/gerekce_secici.joblib

NE ÇIKAR?
  cikti/sonuclar/deney2.json
  Şekiller: deney2_gerekce, deney2_gerekce_dagilim, deney2_yontemler

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py deney2
"""
import random
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from ortak import (TOHUM, VURGU, GRI, oku, model_yukle, iddia_kanit, tahmin, cumle_tablosu, secici_puan, cumlelere_bol,
                   gerekce_sec, standart_xai_cumlesi, anlam_vektoru, guven_araligi, eslestirilmis, json_yaz,
                   sekil_hazirla, sekil_kaydet, virgul, cubuk_yazisi)

test = oku("test").reset_index(drop=True)
karar, secici = model_yukle("karar"), model_yukle("gerekce_secici")
siniflar = list(karar["model"].classes_)
T = cumle_tablosu(test)
T["izan"] = secici_puan(secici, T)
kararlar = tahmin(karar, iddia_kanit(test))
katki = karar["vek"].transform(T["cumle"]) @ karar["model"].coef_.T               # her cümlenin her sınıfa katkısı
T["standart_xai"] = katki[np.arange(len(T)), [siniflar.index(kararlar[b]) for b in T["belge"]]]
CV = anlam_vektoru(T["cumle"])                                                     # her cümlenin anlam vektörü (bir kez)
iddia_v = dict(zip(range(len(test)), anlam_vektoru(test["claim"])))
T["iddia_anlam"] = np.sum(CV * np.vstack([iddia_v[b] for b in T["belge"]]), axis=1)
T["uzunluk"] = T["cumle"].str.len()
belgeler = T["belge"].unique()
sonuc = {"n_belge": int(len(belgeler))}

def secilen(skor, olcut):
    """Her belgede 'skor'u en yüksek cümlenin 'olcut' puanı (belge sırasıyla)."""
    return T.loc[T.groupby("belge")[skor].idxmax()].set_index("belge")[olcut].reindex(belgeler).values

def yontemler(olcut):
    g = T.groupby("belge")[olcut]
    return {"izan": secilen("izan", olcut), "standart_xai": secilen("standart_xai", olcut),
            "ilk": T[T["sira"] == 0].set_index("belge")[olcut].reindex(belgeler).values,
            "son": T.loc[T.groupby("belge")["sira"].idxmax()].set_index("belge")[olcut].reindex(belgeler).values,
            "rastgele": g.mean().reindex(belgeler).values,           # rastgele bir cümlenin beklenen puanı
            "ust_sinir": g.max().reindex(belgeler).values}

# ---------------- 1) Kelime ölçütleri: düzeltici bilgi ve özetin tamamı ----------------
for olcut in ["skor_duzeltici", "skor_ozet"]:
    s = yontemler(olcut)
    sonuc[olcut] = {"ortalama": {k: round(float(v.mean()), 3) for k, v in s.items()},
                    "p_izan_vs_rastgele": float(wilcoxon(s["izan"], s["rastgele"]).pvalue),
                    "p_izan_vs_standart": float(wilcoxon(s["izan"], s["standart_xai"]).pvalue),
                    "p_izan_vs_ilk": float(wilcoxon(s["izan"], s["ilk"]).pvalue),
                    "izan_standarttan_iyi_%": round(100 * float(np.mean(s["izan"] > s["standart_xai"])), 1)}
    print(olcut, sonuc[olcut]["ortalama"])
d = yontemler("skor_duzeltici")
rng = np.random.default_rng(TOHUM)
sonuc["guven_araliklari"] = {"izan_ga95": guven_araligi(d["izan"], rng=rng), "standart_ga95": guven_araligi(d["standart_xai"], rng=rng),
                             "fark_ga95": guven_araligi(d["izan"] - d["standart_xai"], rng=rng)}

# ---------------- 2) Anlam ölçütü: cümle ile özet arasındaki kosinüs benzerliği ----------------
ozet_v = dict(zip(range(len(test)), anlam_vektoru(test["summary"].astype(str))))
T["skor_anlam"] = np.sum(CV * np.vstack([ozet_v[b] for b in T["belge"]]), axis=1)
a = yontemler("skor_anlam")
sonuc["skor_anlam"] = {"ortalama": {k: round(float(v.mean()), 3) for k, v in a.items()},
                       "izan_eksi_standart": round(float((a["izan"] - a["standart_xai"]).mean()), 3),
                       "izan_eksi_standart_ga95": guven_araligi(a["izan"] - a["standart_xai"], rng=rng),
                       "p_izan_vs_standart": float(wilcoxon(a["izan"], a["standart_xai"]).pvalue),
                       "p_izan_vs_rastgele": float(wilcoxon(a["izan"], a["rastgele"]).pvalue),
                       "p_izan_vs_ilk": float(wilcoxon(a["izan"], a["ilk"]).pvalue)}

# ---------------- 3) Basit yöntemlerle karşılaştırma ve etki büyüklükleri ----------------
basit = {"İddiaya anlamca en benzeyen cümle": secilen("iddia_anlam", "skor_duzeltici"),
         "İddiaya kelimece en benzeyen cümle": secilen("iddia_benzerlik", "skor_duzeltici"),
         "En uzun cümle": secilen("uzunluk", "skor_duzeltici"), "Standart XAI": d["standart_xai"],
         "İlk cümle": d["ilk"], "Rastgele cümle": d["rastgele"]}
rng2 = np.random.default_rng(TOHUM)
sonuc["yontemler"] = {"İzan gerekçe seçicisi": round(float(d["izan"].mean()), 3), **{k: round(float(v.mean()), 3) for k, v in basit.items()}}
sonuc["izan_vs_yontemler"] = {k: eslestirilmis(d["izan"], v, rng=rng2) for k, v in basit.items()}

# ---------------- 4) Kapsayıcılık: gerekçe cümlesi çıkarılınca modelin güveni ne kadar düşüyor? ----------------
random.seed(TOHUM); dus = {"izan": [], "standart_xai": [], "rastgele": []}
for _, r in test.iterrows():
    cs = cumlelere_bol(r["evidence"])
    if len(cs) < 3: continue
    p_tam = karar["model"].predict_proba(karar["vek"].transform([r["claim"] + " " + " ".join(cs)]))[0]; c = int(np.argmax(p_tam))
    std = standart_xai_cumlesi(karar, cs, karar["model"].classes_[c]); _, izn = gerekce_sec(secici, r["claim"], r["evidence"])
    for ad, j in [("izan", izn), ("standart_xai", std), ("rastgele", random.randrange(len(cs)))]:
        eksik = r["claim"] + " " + " ".join(x for t, x in enumerate(cs) if t != j)
        dus[ad].append(p_tam[c] - karar["model"].predict_proba(karar["vek"].transform([eksik]))[0][c])
dus = {k: np.array(v) for k, v in dus.items()}
sonuc["kapsayicilik"] = {**{f"{k}_olasilik_dususu": round(float(v.mean()), 4) for k, v in dus.items()},
                         "p_izan_vs_rastgele": float(wilcoxon(dus["izan"], dus["rastgele"]).pvalue),
                         "p_standart_vs_izan": float(wilcoxon(dus["standart_xai"], dus["izan"]).pvalue)}

# ---------------- 5) Örnekler: aynı iddiada İzan ve standart XAI'nin gerekçesi ----------------
ornek = []
for b in belgeler[:60]:
    r = test.loc[b]; g = T[T["belge"] == b]
    if r["kategori"] == "Yanlış":
        ornek.append({"iddia": r["claim"], "standart_xai_gerekcesi": g.loc[g["standart_xai"].idxmax(), "cumle"],
                      "izan_gerekcesi": g.loc[g["izan"].idxmax(), "cumle"], "uzman_ozeti": str(r["summary"])[:250]})
sonuc["ornekler"] = ornek[:10]
json_yaz("deney2", sonuc)

# ---------------- 6) Şekiller ----------------
plt = sekil_hazirla(); o = sonuc["skor_duzeltici"]["ortalama"]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
b = ax.bar(["İlk\ncümle", "Son\ncümle", "Standart\nXAI", "Rastgele\ncümle", "İzan"], [o["ilk"], o["son"], o["standart_xai"], o["rastgele"], o["izan"]],
           color=[GRI] * 4 + [VURGU], width=0.55)
cubuk_yazisi(ax, b, "{:.3f}"); ax.set_ylabel("Düzeltici bilgiyle örtüşme (F1)"); ax.yaxis.set_major_formatter(virgul())
ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True); ax.set_title("Seçilen gerekçe uzmanın gerekçesine ne kadar benziyor?")
sekil_kaydet(fig, "deney2_gerekce")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); adlar = ["İzan", "Standart XAI", "İlk cümle", "Rastgele (ort.)"]
for ax, s, bas in [(axes[0], d, "Kelime ölçütü: düzeltici bilgiyle örtüşme (F1)"), (axes[1], a, "Anlam ölçütü: özetle kosinüs benzerliği")]:
    veri = [s["izan"], s["standart_xai"], s["ilk"], s["rastgele"]]
    bx = ax.boxplot(veri, patch_artist=True, widths=0.55, showfliers=False, medianprops=dict(color="white", lw=1.5))
    for p, renk in zip(bx["boxes"], [VURGU, GRI, GRI, GRI]): p.set_facecolor(renk); p.set_edgecolor(renk)
    for i, v in enumerate(veri, 1):
        ax.text(i, bx["caps"][2 * (i - 1) + 1].get_ydata()[0], f"ort. {np.mean(v):.3f}".replace(".", ","), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(1, 5), adlar, fontsize=8.5); ax.set_title(bas, fontsize=9.5); ax.yaxis.set_major_formatter(virgul())
    ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
sekil_kaydet(fig, "deney2_gerekce_dagilim")

v = sonuc["yontemler"]; ad = list(v)[::-1]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.barh([k.replace("benzeyen cümle", "benzeyen\ncümle") for k in ad], [v[k] for k in ad], color=[VURGU if k.startswith("İzan") else GRI for k in ad], height=0.62)
for i, k in enumerate(ad): ax.text(v[k] + 0.003, i, f"{v[k]:.3f}".replace(".", ","), va="center", fontsize=9)
ax.xaxis.set_major_formatter(virgul("{:.2f}")); ax.set_xlim(0, max(v.values()) * 1.2)
ax.set_title("Gerekçe seçimi: İzan ve basit yöntemler (test seti)"); ax.set_xlabel("Düzeltici bilgiyle örtüşme (F1)")
sekil_kaydet(fig, "deney2_yontemler")
