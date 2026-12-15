"""
deney1_kisayol.py — DENEY 1: KARA KUTU MODEL DOĞRU NEDENE Mİ BAKIYOR? (AS1)
=========================================================================

AMAÇ
  Yalnızca iddia metnini okuyan modelin (kara kutu) kararının, iddiadaki
  sosyal medya platformunun adı değiştirildiğinde ne sıklıkla değiştiğini
  ölçer. Karşılaştırma için rastgele bir kelime de değiştirilir. Ardından bu
  kısayolu kapatmanın iki yolunu dener.

BASİTÇE ANLATIRSAK
  "Twitter'da paylaşıldı" yerine "Instagram'da paylaşıldı" yazınca iddia
  doğruysa doğru, yanlışsa yanlış kalmalıdır. Model kararını değiştiriyorsa
  içeriğe değil, platform adına bakıyordur: kopya çekiyordur.

NE GİRER?
  veri/test.csv, veri/egitim.csv, veri/bulten_test.csv, cikti/modeller/kara_kutu.joblib

NE ÇIKAR?
  cikti/sonuclar/deney1.json
  Şekiller: deney1_kisayol, deney1_kelimeler, deney1_platform_matrisi, deney1_kisayol_kapatma

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py deney1
"""
import random
import numpy as np, pandas as pd
from ortak import (PLATFORMLAR, PLATFORM_DESEN, SINIFLAR, SINIF_RENK, VURGU, GRI, YAZI, TOHUM, oku, model_yukle,
                   kara_kutu, tahmin, olc, iddia_kanit, sozluk_vek, platform_testi, guven_araligi, cohen_h, json_yaz,
                   sekil_hazirla, sekil_kaydet, virgul, cubuk_yazisi)

egitim, test, bulten = oku("egitim"), oku("test"), oku("bulten")
kk = model_yukle("kara_kutu")
o = test[test["claim"].str.contains(PLATFORM_DESEN)].reset_index(drop=True)
sonuc = {"platform_gecen_iddia_sayisi": int(len(o)), "test": olc(test["kategori"], tahmin(kk, test["claim"]))}
rng = np.random.default_rng(TOHUM)

# ---------------- 1) Kısayol testi ve kısayolu kapatma denemeleri ----------------
# Kapatma 1 (maskeleme): eğitimde ve kullanımda platform adları "PLATFORM" kelimesiyle değiştirilir.
# Kapatma 2 (karşı-olgusal veri çoğaltma): platform geçen her eğitim iddiası 7 platformla çoğaltılır.
maske = lambda s: PLATFORM_DESEN.sub("PLATFORM", str(s))
cog = [egitim]
for p in PLATFORMLAR:
    k = egitim[egitim["claim"].str.contains(PLATFORM_DESEN)].copy(); k["claim"] = k["claim"].map(lambda s: PLATFORM_DESEN.sub(p, s)); cog.append(k)
cog = pd.concat(cog).drop_duplicates(subset=["claim"])
modeller = {"kara_kutu": (kk, lambda s: s),
            "maskeleme": (kara_kutu(egitim["claim"].map(maske), egitim["kategori"]), maske),
            "veri_cogaltma": (kara_kutu(cog["claim"], cog["kategori"]), lambda s: s)}
random.seed(TOHUM)
for ad, (m, on) in modeller.items():
    pl, rs = platform_testi(lambda xs: tahmin(m, [on(x) for x in xs]), o["claim"], sozluk_vek(m["vek"]))
    sonuc[ad] = {"test_macroF1": olc(test["kategori"], tahmin(m, test["claim"].map(on)))["macroF1"],
                 "platform_degisim": round(100 * pl.mean(), 1), "platform_ga95": [round(100 * x, 1) for x in guven_araligi(pl, rng=rng)],
                 "rastgele_degisim": round(100 * rs.mean(), 1), "rastgele_ga95": [round(100 * x, 1) for x in guven_araligi(rs, rng=rng)],
                 "platform_en_az_bir_kez_degisen_%": round(100 * float(np.mean(pl > 0)), 1),
                 "bulten_yakalama": round(100 * float(np.mean(tahmin(m, bulten["claim"].map(on)) == "Yanlış")), 1)}
    print(ad, {k: (round(float(v), 1) if isinstance(v, np.floating) else v) for k, v in sonuc[ad].items()})
sonuc["cohen_h_platform_rastgele"] = cohen_h(sonuc["kara_kutu"]["platform_degisim"] / 100, sonuc["kara_kutu"]["rastgele_degisim"] / 100)

# ---------------- 2) Hangi platform hangi platformla değişince karar değişiyor? ----------------
mat = np.full((len(PLATFORMLAR), len(PLATFORMLAR)), np.nan); say = {}
for kaynak in PLATFORMLAR:
    alt = o[o["claim"].str.contains(rf"\b{kaynak}", case=False)]
    if len(alt) == 0: continue
    say[kaynak] = len(alt); asil = tahmin(kk, alt["claim"])
    for j, hedef in enumerate(PLATFORMLAR):
        if hedef != kaynak:
            mat[PLATFORMLAR.index(kaynak), j] = 100 * np.mean(tahmin(kk, alt["claim"].map(lambda s: PLATFORM_DESEN.sub(hedef, s))) != asil)
ad = np.array(kk["vek"].get_feature_names_out())
sonuc["platform_kelime_agirliklari"] = {p: {s: round(float(kk["model"].coef_[list(kk["model"].classes_).index(s)][list(ad).index(p.lower())]), 2)
                                            for s in SINIFLAR} for p in PLATFORMLAR if p.lower() in ad}
json_yaz("deney1", sonuc)

# ---------------- 3) Şekiller ----------------
plt = sekil_hazirla(); k0 = sonuc["kara_kutu"]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
b = ax.bar(["Rastgele bir kelime\ndeğiştirildiğinde", "Yalnızca platform adı\ndeğiştirildiğinde"], [k0["rastgele_degisim"], k0["platform_degisim"]],
           color=[GRI, VURGU], width=0.55, yerr=[[k0["rastgele_degisim"] - k0["rastgele_ga95"][0], k0["platform_degisim"] - k0["platform_ga95"][0]],
                                                   [k0["rastgele_ga95"][1] - k0["rastgele_degisim"], k0["platform_ga95"][1] - k0["platform_degisim"]]],
           capsize=4, error_kw={"elinewidth": 1, "ecolor": "#555"})
for r, v, ust in zip(b, [k0["rastgele_degisim"], k0["platform_degisim"]], [k0["rastgele_ga95"][1], k0["platform_ga95"][1]]):
    ax.text(r.get_x() + r.get_width() / 2, ust + 0.5, f"%{v:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Kararın değiştiği deneme (%)"); ax.set_ylim(0, max(30, k0["platform_ga95"][1] + 5)); ax.yaxis.set_major_formatter(virgul())
ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True); ax.set_title(f"Kara kutu modelin kararı ne sıklıkla değişiyor? (n = {len(o)} iddia; çizgi: %95 GA)")
sekil_kaydet(fig, "deney1_kisayol")

SIRA = ["Yanlış", "Belirsiz/Karışık", "Doğru"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
for ax, s in zip(axes, SIRA):
    j = list(kk["model"].classes_).index(s); idx = np.argsort(kk["model"].coef_[j])[-8:]
    ax.barh(ad[idx], kk["model"].coef_[j][idx], color=SINIF_RENK[s], height=0.6)
    ax.set_title(f"{s.split('/')[0]} sınıfını destekleyen", fontsize=9.5); ax.xaxis.set_major_formatter(virgul()); ax.tick_params(axis="y", labelsize=8.5)
fig.suptitle("Kara kutu modelin en çok dayandığı kelimeler (katsayı)", x=0.01, ha="left", fontsize=11, color=YAZI)
sekil_kaydet(fig, "deney1_kelimeler")

satir = [p for p in PLATFORMLAR if say.get(p, 0) >= 5]         # 5'ten az iddiası olan platform yanıltıcı olur, gösterilmez
M = mat[[PLATFORMLAR.index(p) for p in satir]]
fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(satir) + 1.6))
ax.imshow(np.nan_to_num(M, nan=0), cmap="Blues", vmin=0, vmax=max(40, np.nanmax(M)), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, "—" if np.isnan(M[i, j]) else f"%{M[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                color="white" if (not np.isnan(M[i, j]) and M[i, j] > 30) else YAZI)
ax.set_xticks(range(len(PLATFORMLAR)), PLATFORMLAR, fontsize=8.5); ax.set_yticks(range(len(satir)), [f"{p} (n={say[p]})" for p in satir], fontsize=8.5)
ax.set_xlabel("Yerine konan platform"); ax.set_ylabel("İddiadaki platform")
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_title("Platform adı değişince kararı değişen iddia oranı (en az 5 iddiası olan platformlar)", fontsize=10)
sekil_kaydet(fig, "deney1_platform_matrisi")

adlar = ["Kara kutu", "Platform maskeleme", "Karşı-olgusal\nveri çoğaltma"]; kl = list(modeller)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5)); x = np.arange(3); w = 0.36
b1 = axes[0].bar(x - w / 2, [sonuc[k]["platform_degisim"] for k in kl], w, color=VURGU, label="Platform adı değişince")
b2 = axes[0].bar(x + w / 2, [sonuc[k]["rastgele_degisim"] for k in kl], w, color=GRI, label="Rastgele kelime değişince")
cubuk_yazisi(axes[0], b1, "%{:.1f}"); cubuk_yazisi(axes[0], b2, "%{:.1f}")
axes[0].set_xticks(x, adlar, fontsize=8.5); axes[0].set_ylabel("Kararın değiştiği deneme (%)"); axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("Kısayol kapandı mı?", fontsize=10); axes[0].set_ylim(0, 30)
# Karşılaştırma: kanıtı da okuyan İzan karar modeli (bütün FCTR ile eğitilmiş hâli, Deney 3'teki gibi)
izan_bulten = round(100 * float(np.mean(tahmin(model_yukle("karar_tum"), iddia_kanit(bulten)) == "Yanlış")), 1)
degerler = [sonuc[k]["bulten_yakalama"] for k in kl] + [izan_bulten]
b3 = axes[1].bar(range(4), degerler, 0.5, color=[GRI] * 3 + [VURGU]); cubuk_yazisi(axes[1], b3, "%{:.1f}")
axes[1].set_xticks(range(4), adlar + ["İzan\n(kanıtı okur)"], fontsize=8.5)
axes[1].set_ylabel("Yakalanan yanlış iddia (%)"); axes[1].set_title("Hiç görülmemiş bültenlerde başarı", fontsize=10); axes[1].set_ylim(0, 105)
for a in axes: a.yaxis.grid(True, color="#eeeeee"); a.set_axisbelow(True)
sekil_kaydet(fig, "deney1_kisayol_kapatma")
