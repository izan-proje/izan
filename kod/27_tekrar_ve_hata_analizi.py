"""
27_tekrar_ve_hata_analizi.py  —  SONUÇLAR FARKLI BÖLMELERDE DE TUTUYOR MU? HATA ANALİZİ
=====================================================================================

AMAÇ (bu dosya ne işe yarar?)
  (A) Projenin ana sonuçlarını, verinin 5 FARKLI rastgele eğitim/test
  bölmesinde baştan tekrarlar ve ortalama ± standart sapma olarak verir.
  (B) Asıl test setinde İzan'ın hatalarını sınıflandırır ve her hata türü için
  somut örnekler çıkarır.

BASİTÇE ANLATIRSAK
  Bir sınavda iyi not almak şans olabilir. Aynı öğrenciye beş farklı sınav
  kâğıdı verip hepsinde iyi olup olmadığına bakarsak sonuca daha çok güveniriz.
  Burada da veriyi beş farklı biçimde eğitim ve sınav olarak bölüp bütün
  deneyleri yeniden yapıyoruz. Sonra İzan'ın yanıldığı yerlere tek tek bakıp
  "neden yanıldı?" diye soruyoruz.

NE GİRER? (girdi)
  - veri/fctr.csv (bütün FCTR verisi; her bölmede yeniden eğitim/test ayrılır)
  - veri/test.csv, cikti/karar_modeli.joblib, cikti/gerekce_secici.joblib,
    cikti/gerekceli_karar_modeli.joblib, cikti/esik_analizi.json (B bölümü için)

NE ÇIKAR? (çıktı)
  - cikti/tekrar_ve_hata.json
  - cikti/sekiller/ek_tekrar.png

NASIL ÇALIŞTIRILIR?
  python kod/27_tekrar_ve_hata_analizi.py   (Colab defteri, adım 9b; ~5 dk, GPU gerekmez)

AYRINTILAR
  - Her bölmede her şey yeniden yapılır: kara kutu, İzan karar modeli,
    gerekçe seçici, karar eşiği (yalnızca o bölmenin eğitim verisinde 5 katlı
    çapraz doğrulamayla) ve tutarlılık denetimi. O bölmenin test verisi
    yalnızca en sonda bir kez kullanılır.
  - Bölme tohumları: 1, 2, 3, 4, 5 (asıl bölme 42 ile yapılmıştır).
"""
import sys, os, re, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1
import numpy as np, pandas as pd, joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = f"{KOK}/cikti"
TOHUMLAR = [1, 2, 3, 4, 5]

# ---------------- 0) Bütün veriyi oku ve üç sınıfa indir (01 ile aynı kurallar) ----------------
ham = pd.read_csv(f"{KOK}/veri/fctr.csv", sep="\t").dropna(subset=["claim", "label"]).copy()
ham["claim"] = ham["claim"].astype(str).str.strip(); ham = ham[ham["claim"].str.len() > 5].reset_index(drop=True)
harita = {"yanlış": "Yanlış", "çoğunlukla yanlış": "Yanlış", "doğru": "Doğru", "çoğunlukla doğru": "Doğru"}
ham["kategori"] = ham["label"].map(harita).fillna("Belirsiz/Karışık")
ham["girdi"] = ham["claim"] + " " + ham["evidence"].astype(str)
print("Kayıt sayısı:", len(ham))

# Her kanıt metnini bir kez cümlelerine ayır ve her cümleyi puanla (06 ile aynı)
cumle_satir = []
for bi, r in ham.iterrows():
    cs = cumlelere_bol(r["evidence"])
    if len(cs) < 3: continue
    ik = kelimeler(r["claim"]); duz = kelimeler(r["summary"]) - ik
    for j, c in enumerate(cs):
        cumle_satir.append({"belge": bi, "sira": j, "n": len(cs), "cumle": c,
                            "iddia_benzerlik": f1(kelimeler(c), ik), "skor_duzeltici": f1(kelimeler(c), duz)})
CUM = pd.DataFrame(cumle_satir)

PLATFORMLAR = ["Twitter", "Instagram", "Facebook", "TikTok", "YouTube", "WhatsApp", "Telegram"]
desen = re.compile(r"\b(" + "|".join(PLATFORMLAR) + r")", re.IGNORECASE)

def tfidf(n): return TfidfVectorizer(max_features=n, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=tr_kucuk)
def lr(): return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)

def secici_ozellik(D, vek, fit=False):
    X = vek.fit_transform(D["cumle"]) if fit else vek.transform(D["cumle"])
    ek = np.c_[D["sira"] / D["n"], (D["sira"] == 0), D["iddia_benzerlik"], np.log1p(D["cumle"].str.len())]
    return hstack([X, csr_matrix(ek.astype(float))]).tocsr()

def esikli(P, S, esik):
    """'Yanlış' olasılığı eşiği geçmezse diğer iki sınıftan olasılığı yüksek olan seçilir."""
    iY = S.index("Yanlış"); d = P.copy(); d[:, iY] = -1
    return np.where(P[:, iY] >= esik, "Yanlış", np.array(S)[d.argmax(1)])

# ---------------- A) 5 FARKLI BÖLMEDE BÜTÜN DENEYLERİ TEKRARLA ----------------
def bir_bolme(tohum):
    random.seed(tohum)
    egt, tst = train_test_split(ham, test_size=0.2, random_state=tohum, stratify=ham["kategori"])
    y = tst["kategori"].values; dogru = y == "Doğru"; sonuc = {"tohum": tohum}

    # A1) Kara kutu (yalnızca iddia) ve Deney 1: platform adı değişince karar değişiyor mu?
    v0 = tfidf(5000); m0 = lr().fit(v0.fit_transform(egt["claim"]), egt["kategori"])
    sonuc["kara_kutu_macroF1"] = f1_score(y, m0.predict(v0.transform(tst["claim"])), average="macro")
    o = tst[tst["claim"].str.contains(desen)]
    sozluk = [k for k in v0.get_feature_names_out() if " " not in k and len(k) > 3 and not desen.search(k)]
    pl, rs = [], []
    for metin in o["claim"]:
        asil = m0.predict(v0.transform([metin]))[0]; bul = desen.search(metin).group(1)
        yeni = [desen.sub(p, metin) for p in PLATFORMLAR if p.lower() != bul.lower()]
        pl.append(np.mean(m0.predict(v0.transform(yeni)) != asil))
        kel = [k for k in re.findall(r"\w+", metin) if len(k) > 3 and not desen.search(k)]
        yeni = [re.sub(r"\b" + re.escape(random.choice(kel)) + r"\b", random.choice(sozluk), metin, count=1) for _ in range(6)]
        rs.append(np.mean(m0.predict(v0.transform(yeni)) != asil))
    sonuc["platform_degisim_%"] = 100 * np.mean(pl); sonuc["rastgele_degisim_%"] = 100 * np.mean(rs)

    # A2) İzan karar modeli (iddia + kanıt)
    v1 = tfidf(20000); m1 = lr().fit(v1.fit_transform(egt["girdi"]), egt["kategori"]); S = list(m1.classes_)
    Pt = m1.predict_proba(v1.transform(tst["girdi"])); t_arg = np.array(S)[Pt.argmax(1)]
    sonuc["izan_macroF1"] = f1_score(y, t_arg, average="macro")
    sonuc["yanlis_alarm_esiksiz_%"] = 100 * np.mean(t_arg[dogru] == "Yanlış")

    # A3) Karar eşiği: YALNIZCA bu bölmenin eğitim verisinde 5 katlı çapraz doğrulamayla seçilir
    oof = np.zeros((len(egt), 3)); ye = egt["kategori"].values
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(egt, ye):
        v = tfidf(20000); m = lr().fit(v.fit_transform(egt["girdi"].iloc[tr]), ye[tr])
        oof[va] = m.predict_proba(v.transform(egt["girdi"].iloc[va]))[:, [list(m.classes_).index(s) for s in S]]
    adaylar = []
    for e in np.round(np.arange(0.30, 0.96, 0.01), 2):
        t = esikli(oof, S, e)
        if 100 * np.mean(t[ye == "Doğru"] == "Yanlış") <= 30: adaylar.append((np.mean(t[ye == "Yanlış"] == "Yanlış"), e))
    esik = max(adaylar)[1] if adaylar else 0.5
    t_esik = esikli(Pt, S, esik)
    sonuc["esik"] = float(esik); sonuc["izan_esikli_macroF1"] = f1_score(y, t_esik, average="macro")
    sonuc["yanlis_alarm_esikli_%"] = 100 * np.mean(t_esik[dogru] == "Yanlış")
    sonuc["yanlis_yakalama_esikli_%"] = 100 * np.mean(t_esik[y == "Yanlış"] == "Yanlış")

    # A4) Gerekçe seçici (Deney 2): İzan, standart XAI ve rastgele cümle
    E = CUM[CUM["belge"].isin(egt.index)].copy(); T = CUM[CUM["belge"].isin(tst.index)].copy()
    E["etiket"] = (E.groupby("belge")["skor_duzeltici"].transform("max") == E["skor_duzeltici"]).astype(int)
    vs = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, preprocessor=tr_kucuk)
    sec = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5, random_state=42).fit(secici_ozellik(E, vs, True), E["etiket"])
    T["p"] = sec.predict_proba(secici_ozellik(T, vs))[:, 1]
    karar_belge = dict(zip(tst.index, t_arg))
    katki = v1.transform(T["cumle"]) @ m1.coef_.T
    T["xai"] = katki[np.arange(len(T)), [S.index(karar_belge[b]) for b in T["belge"]]]
    sec_f = lambda col: T.loc[T.groupby("belge")[col].idxmax(), "skor_duzeltici"].mean()
    sonuc["gerekce_izan_F1"] = sec_f("p"); sonuc["gerekce_standartXAI_F1"] = sec_f("xai")
    sonuc["gerekce_rastgele_F1"] = T.groupby("belge")["skor_duzeltici"].mean().mean()

    # A5) Karar–gerekçe tutarlılık denetimi: iddia + seçilen gerekçeyle eğitilen ikinci model
    E["p"] = sec.predict_proba(secici_ozellik(E, vs))[:, 1]
    gerekce_e = E.loc[E.groupby("belge")["p"].idxmax()].set_index("belge")["cumle"]
    gerekce_t = T.loc[T.groupby("belge")["p"].idxmax()].set_index("belge")["cumle"]
    ge = egt["claim"] + " " + egt.index.map(lambda i: gerekce_e.get(i, "")).to_series(index=egt.index)
    gt = tst["claim"] + " " + tst.index.map(lambda i: gerekce_t.get(i, "")).to_series(index=tst.index)
    vg = tfidf(20000); mg = lr().fit(vg.fit_transform(ge), egt["kategori"])
    ger = mg.predict(vg.transform(gt)); tutarli = t_esik == ger
    h_t = 1 - np.mean(t_esik[tutarli] == y[tutarli]); h_u = 1 - np.mean(t_esik[~tutarli] == y[~tutarli])
    sonuc["tutarli_dogruluk_%"] = 100 * np.mean(t_esik[tutarli] == y[tutarli])
    sonuc["uyarili_dogruluk_%"] = 100 * np.mean(t_esik[~tutarli] == y[~tutarli])
    sonuc["uyarili_hata_kati"] = h_u / h_t
    # Karşılaştırma: aynı sayıda kayda, modelin EN AZ EMİN olduğu kararlarda uyarı verilseydi?
    guven = Pt[np.arange(len(Pt)), [S.index(k) for k in t_esik]]
    dusuk = np.isin(np.arange(len(Pt)), np.argsort(guven)[:int((~tutarli).sum())])
    hata = t_esik != y
    sonuc["dusuk_guven_uyari_hata_kati"] = hata[dusuk].mean() / hata[~dusuk].mean()
    # Birleşik uyarı: güven eşiği bu bölmenin EĞİTİM verisinde (OOF) kararların %20'si uyarı alacak biçimde seçilir
    oof_k = esikli(oof, S, esik); oof_g = oof[np.arange(len(oof)), [S.index(k) for k in oof_k]]
    c_guven = float(np.quantile(oof_g, 0.20))
    birlesik = (guven < c_guven) | (~tutarli)
    ayni_oran = np.isin(np.arange(len(Pt)), np.argsort(guven)[:int(birlesik.sum())])
    sonuc["birlesik_uyari_orani_%"] = 100 * birlesik.mean()
    sonuc["birlesik_yakalanan_hata_%"] = 100 * hata[birlesik].sum() / hata.sum()
    sonuc["ayni_oranda_dusuk_guven_yakalanan_hata_%"] = 100 * hata[ayni_oran].sum() / hata.sum()
    sonuc["birlesik_uyarisiz_dogruluk_%"] = 100 * (1 - hata[~birlesik].mean())
    sonuc["birlesik_uyarisiz_hep_yanlis_%"] = 100 * np.mean(y[~birlesik] == "Yanlış")
    sonuc["taban_hep_yanlis_dogruluk_%"] = 100 * np.mean(y == "Yanlış")
    sonuc["izan_esikli_dogruluk_%"] = 100 * np.mean(t_esik == y)
    print(f"Bölme {tohum}: " + ", ".join(f"{k}={v:.3f}" for k, v in sonuc.items() if k != "tohum"))
    return sonuc

bolmeler = [bir_bolme(t) for t in TOHUMLAR]
B = pd.DataFrame(bolmeler).set_index("tohum")
ozet = {k: {"ortalama": round(float(B[k].mean()), 3), "sd": round(float(B[k].std(ddof=1)), 3),
            "en_dusuk": round(float(B[k].min()), 3), "en_yuksek": round(float(B[k].max()), 3)} for k in B.columns}

# ---------------- B) HATA ANALİZİ (asıl test seti, asıl modeller) ----------------
test = pd.read_csv(f"{KOK}/veri/test.csv")
km = joblib.load(f"{C}/karar_modeli.joblib"); gs = joblib.load(f"{C}/gerekce_secici.joblib")
gm = joblib.load(f"{C}/gerekceli_karar_modeli.joblib"); esik0 = json.load(open(f"{C}/esik_analizi.json"))["esik_alarm_en_fazla_30"]["esik"]
S0 = list(km["model"].classes_)
P0 = km["model"].predict_proba(km["vek"].transform(test["claim"] + " " + test["evidence"].astype(str)))
t0 = esikli(P0, S0, esik0); y0 = test["kategori"].values

# B1) Karar hataları: hangi sınıf hangi sınıfla karışıyor?
karisma = pd.crosstab(pd.Series(y0, name="gercek"), pd.Series(t0, name="tahmin")).to_dict()

# B2) Gerekçe hataları: İzan'ın seçtiği cümle düzeltici bilgiyle HİÇ örtüşmüyorsa (F1 = 0) nedenini sınıflandır
hata_tur = {"kanit_kisa_veya_ozet_bos": 0, "dogru_cumle_metnin_sonunda": 0, "iddiayi_tekrar_eden_cumle_secildi": 0, "diger": 0}
ornek_gerekce = []
for i, r in test.iterrows():
    cs = cumlelere_bol(r["evidence"])
    if len(cs) < 3: continue
    ik = kelimeler(r["claim"]); duz = kelimeler(r["summary"]) - ik
    D = pd.DataFrame({"cumle": cs, "sira": range(len(cs))}); D["n"] = len(cs)
    D["iddia_benzerlik"] = [f1(kelimeler(c), ik) for c in cs]
    p = gs["secici"].predict_proba(secici_ozellik(D, gs["vek"]))[:, 1]; g = int(np.argmax(p))
    puan = [f1(kelimeler(c), duz) for c in cs]
    if puan[g] > 0: continue
    en_iyi = int(np.argmax(puan))
    if len(duz) < 4 or max(puan) == 0: tur = "kanit_kisa_veya_ozet_bos"
    elif en_iyi >= 0.7 * len(cs): tur = "dogru_cumle_metnin_sonunda"
    elif D["iddia_benzerlik"].iloc[g] >= 0.3: tur = "iddiayi_tekrar_eden_cumle_secildi"
    else: tur = "diger"
    hata_tur[tur] += 1
    if len(ornek_gerekce) < 6 and tur != "kanit_kisa_veya_ozet_bos":
        ornek_gerekce.append({"tur": tur, "iddia": r["claim"], "izan_secti": cs[g][:220], "olmasi_gereken": cs[en_iyi][:220]})

# B3) Yanlış alarm örnekleri: gerçekte DOĞRU olan ama İzan'ın "Yanlış" dediği iddialar
ornek_alarm = [{"iddia": test.loc[i, "claim"], "ozet": str(test.loc[i, "summary"])[:200]}
               for i in np.where((y0 == "Doğru") & (t0 == "Yanlış"))[0][:4]]

sonuc = {"bolme_sayisi": len(TOHUMLAR), "tohumlar": TOHUMLAR, "bolmeler": bolmeler, "ozet": ozet,
         "hata_analizi": {"karar_karisma_matrisi": karisma, "gerekce_F1_sifir_sayisi": int(sum(hata_tur.values())),
                          "gerekce_hata_turleri": hata_tur, "gerekce_hata_ornekleri": ornek_gerekce, "yanlis_alarm_ornekleri": ornek_alarm}}
json.dump(sonuc, open(f"{C}/tekrar_ve_hata.json", "w"), ensure_ascii=False, indent=2, default=float)
print(json.dumps(ozet, ensure_ascii=False, indent=1)); print("Gerekçe hata türleri:", hata_tur)

# ---------------- C) ŞEKİL: 5 bölmede ana sonuçlar ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as tk
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
paneller = [
    (ax[0], [("Platform adı\ndeğişince", "platform_degisim_%"), ("Rastgele kelime\ndeğişince", "rastgele_degisim_%")], "Deney 1: karar değişimi (%)", ["#257de0", "#80868b"]),
    (ax[1], [("İzan", "gerekce_izan_F1"), ("Standart\nXAI", "gerekce_standartXAI_F1"), ("Rastgele\ncümle", "gerekce_rastgele_F1")], "Deney 2: gerekçe kalitesi (F1)", ["#257de0", "#80868b", "#80868b"]),
    (ax[2], [("Eşiksiz", "yanlis_alarm_esiksiz_%"), ("Eşikli", "yanlis_alarm_esikli_%")], "Yanlış alarm (%)", ["#80868b", "#257de0"]),
]
for a, kalemler, baslik, renk in paneller:
    for j, (ad, k) in enumerate(kalemler):
        a.bar(j, B[k].mean(), color=renk[j], width=0.6, yerr=B[k].std(ddof=1), capsize=4, error_kw={"elinewidth": 1})
        a.scatter(np.full(len(B), j) + np.linspace(-0.12, 0.12, len(B)), B[k], color="black", s=10, zorder=3)
        a.text(j, B[k].mean() + B[k].std(ddof=1), f" {B[k].mean():.3g}".replace(".", ","), ha="center", va="bottom", fontsize=9)
    a.set_xticks(range(len(kalemler))); a.set_xticklabels([x[0] for x in kalemler]); a.set_title(baslik, fontsize=10.5)
    a.yaxis.set_major_formatter(tk.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
fig.text(0.5, -0.03, "5 farklı rastgele eğitim/test bölmesi: çubuk = ortalama, çizgi = standart sapma, noktalar = her bölme", ha="center", fontsize=8.5, color="#444")
plt.tight_layout(); plt.savefig(f"{C}/sekiller/ek_tekrar.png", dpi=300, bbox_inches="tight"); print("sekil kaydedildi")
