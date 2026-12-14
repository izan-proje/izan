"""
26_ablasyon.py  —  ABLASYON: HANGİ PARÇA NE KADAR İŞE YARIYOR?  (ayrı defter: Izan_Ablasyon.ipynb)
==============================================================================

AMAÇ (bu dosya ne işe yarar?)
  Gerekçe seçicinin özelliklerini (kelimeler, konum, iddiaya benzerlik,
  uzunluk) ve karar modelinin girdisini (iddia, kanıt) tek tek çıkarıp
  başarıya katkılarını ölçer. TEST VERİSİNİ HİÇ KULLANMAZ; yalnızca eğitim
  verisinde 5 katlı çapraz doğrulama yapar.

BASİTÇE ANLATIRSAK
  Bir bisikletten parçaları tek tek söküp hangisi olmadan gidemediğini
  denemek gibi. Bunu sınav sorularıyla değil alıştırma sorularıyla
  yapıyoruz; yoksa model sınavı önceden görmüş olurdu.

NE GİRER? (girdi)
  - veri/egitim.csv (yalnızca eğitim verisi)

NE ÇIKAR? (çıktı)
  - cikti/ablasyon.json
  - cikti/sekiller/ek_ablasyon.png

NASIL ÇALIŞTIRILIR?
  python kod/26_ablasyon.py   (Izan_Ablasyon.ipynb defteri)

AYRINTILAR
  ONEMLI: Bu dosya TEST VERISINE HIC DOKUNMAZ. test.csv okunmaz.

  Neden?  Ablasyon, "hangi ozellik ne kadar ise yariyor?" sorusunu sorar ve tasarim
  kararlarini etkiler. Bu karar test verisine bakilarak verilirse model test setini
  dolayli olarak "gormus" olur (veri sizintisi). Bu yuzden butun ablasyonlar yalnizca
  EGITIM verisinde 5 katli capraz dogrulamayla (5-fold cross-validation) yapilir.
  Test seti (n = 648) yalnizca 02-25 numarali dosyalardaki SON degerlendirmede, bir kez
  kullanilir.

  A) Gerekce secicisi ozellik ablasyonu
     Ozellik gruplari: kelimeler (TF-IDF), konum, iddiaya benzerlik, cumle uzunlugu.
     Gruplar tek tek cikarilir / tek basina birakilir, secici her katta yeniden egitilir.
     Ayni belgenin cumleleri ayni katta tutulur (GroupKFold) -> belge sizintisi yok.

  B) Karar modeli girdi ablasyonu
     Yalnizca iddia / yalnizca kanit / iddia + kanit (Izan). 5 katli tabakali capraz dogrulama.

  Cikti: cikti/ablasyon.json, cikti/sekiller/ek_ablasyon.png
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1
import json, numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import f1_score, recall_score

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(42)
K = 5

egitim = pd.read_csv(f"{KOK}/veri/egitim.csv")           # YALNIZCA egitim verisi
print(f"Egitim kaydi: {len(egitim)}  (test.csv bu dosyada okunmaz)")

# ---------------------------------------------------------------- A) GEREKCE SECICISI

# Her kanıt metnini cümlelere ayırır ve her cümlenin uzman özetine benzerliğini hesaplar.
def belge_cumleleri(df):
    s = []
    for bi, r in df.reset_index(drop=True).iterrows():
        cs = cumlelere_bol(r["evidence"])
        if len(cs) < 3: continue
        ik = kelimeler(r["claim"]); duz = kelimeler(r["summary"]) - ik
        for j, c in enumerate(cs):
            ck = kelimeler(c)
            s.append({"belge": bi, "sira": j, "n": len(cs), "cumle": c,
                      "iddia_benzerlik": f1(ck, ik), "skor_duzeltici": f1(ck, duz)})
    return pd.DataFrame(s)

E = belge_cumleleri(egitim)
E["etiket"] = (E.groupby("belge")["skor_duzeltici"].transform("max") == E["skor_duzeltici"]).astype(int)
print(f"Egitim belgeleri: {E['belge'].nunique()}, cumleler: {len(E)}")

# İstenen özellik gruplarından (kelime, konum, iddia, uzunluk) girdi tablosu oluşturur.
def ozellikler(D, vek, gruplar, fit=False):
    parcalar = []
    if "kelime" in gruplar:
        parcalar.append(vek.fit_transform(D["cumle"]) if fit else vek.transform(D["cumle"]))
    ek = []
    if "konum" in gruplar: ek += [D["sira"] / D["n"], (D["sira"] == 0).astype(float)]
    if "iddia" in gruplar: ek += [D["iddia_benzerlik"]]
    if "uzunluk" in gruplar: ek += [np.log1p(D["cumle"].str.len())]
    if ek: parcalar.append(csr_matrix(np.c_[tuple(ek)].astype(float)))
    return hstack(parcalar).tocsr()

# Denenecek yapılandırmalar: her satırda bir özellik grubu çıkarılır ya da tek başına bırakılır.
TUM = ["kelime", "konum", "iddia", "uzunluk"]
tanim = {
    "Tum ozellikler (Izan)": TUM,
    "Kelimeler olmadan": ["konum", "iddia", "uzunluk"],
    "Konum olmadan": ["kelime", "iddia", "uzunluk"],
    "Iddiaya benzerlik olmadan": ["kelime", "konum", "uzunluk"],
    "Uzunluk olmadan": ["kelime", "konum", "iddia"],
    "Yalnizca kelimeler": ["kelime"],
    "Yalnizca konum": ["konum"],
}

# Eğitim verisini 5 parçaya böl; aynı belgenin cümleleri hep aynı parçada kalsın (sızıntı olmasın).
katlar = list(GroupKFold(n_splits=K).split(E, groups=E["belge"]))

# Her parçayı, onu hiç görmemiş bir seçiciyle puanla.
def oof_secim(gruplar):
    """Katlar disi (out-of-fold) secim: her belge, kendisini hic gormemis bir seciciyle puanlanir."""
    p = np.zeros(len(E)); kat_ort = []
    for tr, va in katlar:
        A, B = E.iloc[tr], E.iloc[va]
        vek = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, preprocessor=tr_kucuk)
        m = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5, random_state=42)
        m.fit(ozellikler(A, vek, gruplar, fit=True), A["etiket"])
        p[va] = m.predict_proba(ozellikler(B, vek, gruplar))[:, 1]
        Bp = B.assign(_p=p[va]); sec = Bp.loc[Bp.groupby("belge")["_p"].idxmax(), "skor_duzeltici"]
        kat_ort.append(float(sec.mean()))
    D = E.assign(_p=p)
    s = D.loc[D.groupby("belge")["_p"].idxmax(), ["belge", "skor_duzeltici"]].set_index("belge")["skor_duzeltici"]
    return s, kat_ort

# Bütün yapılandırmaları çalıştır.
secim, kat = {}, {}
for ad, g in tanim.items():
    secim[ad], kat[ad] = oof_secim(g)
    print(f"A) {ad:28s}: {secim[ad].mean():.3f}  (katlar: {', '.join(f'{x:.3f}' for x in kat[ad])})")
izan = secim["Tum ozellikler (Izan)"]

# İki yöntem arasındaki farkın büyüklüğü, güven aralığı ve anlamlılığı.
def eslestirilmis(a, b, n_boot=2000):
    d = np.asarray(a) - np.asarray(b)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return {"fark": round(float(d.mean()), 3),
            "fark_ga95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            "cohen_dz": round(float(d.mean() / d.std(ddof=1)), 2),
            "p_wilcoxon": float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0}

A_sonuc = {ad: {"ortalama_F1": round(float(s.mean()), 3),
                "kat_ortalamalari": [round(x, 3) for x in kat[ad]],
                "kat_sd": round(float(np.std(kat[ad], ddof=1)), 3),
                "izan_eksi_bu": None if ad == "Tum ozellikler (Izan)" else eslestirilmis(izan.values, s.reindex(izan.index).values)}
           for ad, s in secim.items()}
rastgele = float(E.groupby("belge")["skor_duzeltici"].mean().mean())

# ---------------------------------------------------------------- B) KARAR MODELI GIRDI ABLASYONU
girdiler = {"Yalnizca iddia": egitim["claim"].astype(str),
            "Yalnizca kanit": egitim["evidence"].astype(str),
            "Iddia + kanit (Izan)": egitim["claim"].astype(str) + " " + egitim["evidence"].astype(str)}
y = egitim["kategori"].values
skf = list(StratifiedKFold(n_splits=K, shuffle=True, random_state=42).split(egitim, y))
B_sonuc = {}
for ad, x in girdiler.items():
    mf, yy, dy = [], [], []
    for tr, va in skf:
        vek = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=tr_kucuk)
        m = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(vek.fit_transform(x.iloc[tr]), y[tr])
        p = m.predict(vek.transform(x.iloc[va]))
        mf.append(f1_score(y[va], p, average="macro"))
        yy.append(recall_score(y[va] == "Yanlış", p == "Yanlış"))
        dy.append(recall_score(y[va] == "Doğru", p == "Doğru"))
    B_sonuc[ad] = {"macroF1": round(float(np.mean(mf)), 3), "macroF1_sd": round(float(np.std(mf, ddof=1)), 3),
                   "yanlis_yakalama": round(float(np.mean(yy)), 3), "dogru_yakalama": round(float(np.mean(dy)), 3)}
    print(f"B) {ad:22s}: Makro F1 {B_sonuc[ad]['macroF1']:.3f} ± {B_sonuc[ad]['macroF1_sd']:.3f}")

sonuc = {"yontem": "Yalnizca egitim verisi (n = %d), %d katli capraz dogrulama; test verisi kullanilmadi" % (len(egitim), K),
         "A_gerekce_secici": {"n_belge": int(len(izan)), "rastgele_cumle_beklenen": round(rastgele, 3), "yapilandirmalar": A_sonuc},
         "B_karar_modeli_girdi": B_sonuc}
json.dump(sonuc, open(f"{KOK}/cikti/ablasyon.json", "w"), ensure_ascii=False, indent=2)
print("cikti/ablasyon.json yazildi")

# ---------------------------------------------------------------- SEKIL
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.25, 1]})
TR = {"Tum ozellikler (Izan)": "Tüm özellikler (İzan)", "Kelimeler olmadan": "Kelimeler olmadan", "Konum olmadan": "Konum olmadan",
      "Iddiaya benzerlik olmadan": "İddiaya benzerlik olmadan", "Uzunluk olmadan": "Uzunluk olmadan",
      "Yalnizca kelimeler": "Yalnızca kelimeler", "Yalnizca konum": "Yalnızca konum",
      "Yalnizca iddia": "Yalnızca iddia", "Yalnizca kanit": "Yalnızca kanıt", "Iddia + kanit (Izan)": "İddia + kanıt (İzan)"}
virgul = matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ","))
for a, veri, sd, baslik, xl in [
        (ax[0], {k: v["ortalama_F1"] for k, v in A_sonuc.items()}, {k: v["kat_sd"] for k, v in A_sonuc.items()},
         "A) Gerekçe seçicisi: özellik ablasyonu", "Düzeltici bilgiyle örtüşme (F1)"),
        (ax[1], {k: v["macroF1"] for k, v in B_sonuc.items()}, {k: v["macroF1_sd"] for k, v in B_sonuc.items()},
         "B) Karar modeli: girdi ablasyonu", "Makro F1")]:
    ad = list(veri)[::-1]; d = [veri[k] for k in ad]; e = [sd[k] for k in ad]
    renk = ["#257de0" if "Izan" in k else "#80868b" for k in ad]
    a.barh([TR[k] for k in ad], d, xerr=e, color=renk, height=0.6, error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#444"})
    for i, (val, er) in enumerate(zip(d, e)): a.text(val + er + 0.004, i, f"{val:.3f}".replace(".", ","), va="center", fontsize=9)
    a.xaxis.set_major_formatter(virgul); a.set_title(baslik, fontsize=11); a.set_xlabel(xl); a.set_xlim(0, max(d) * 1.25)
ax[0].axvline(rastgele, color="#c0392b", ls="--", lw=1); ax[0].text(rastgele + 0.002, len(A_sonuc) - 0.45, "rastgele cümle", color="#c0392b", fontsize=8, va="center")
ax[0].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.04)); ax[1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
fig.text(0.5, -0.02, "Yalnızca eğitim verisi, 5 katlı çapraz doğrulama (hata çubukları: katlar arası standart sapma). Test verisi kullanılmamıştır.", ha="center", fontsize=8.5, color="#444")
plt.tight_layout(); os.makedirs(f"{KOK}/cikti/sekiller", exist_ok=True)
plt.savefig(f"{KOK}/cikti/sekiller/ek_ablasyon.png", dpi=300, bbox_inches="tight"); print("sekil kaydedildi")
