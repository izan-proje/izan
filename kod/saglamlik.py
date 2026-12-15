"""
saglamlik.py — SAĞLAMLIK KONTROLLERİ: SONUÇLAR TESADÜF YA DA HİLE OLABİLİR Mİ?
=============================================================================

AMAÇ
  Jürinin soracağı "bu sonuçlar gerçekten sağlam mı?" sorusunu beş kontrolle yanıtlar:
    A) Sızıntı: dış testteki bültenlerden eğitimdeki iddialara benzeyenler çıkarılınca sonuç değişiyor mu?
    B) Ezber: kanıttaki "doğru değildir", "asılsız" gibi hüküm kalıpları silinince model hâlâ çalışıyor mu?
    C) Ablasyon: gerekçe seçicinin ve karar modelinin hangi parçası ne kadar katkı yapıyor? (yalnızca eğitim verisi)
    D) Tekrar: bütün ana sonuçlar 5 farklı rastgele eğitim/test bölmesinde baştan tekrarlanınca ne oluyor?
       Ayrıca İzan'ın hataları türlerine ayrılır ve örneklenir.
    E) Daha fazla veri: eğitime teyit.org ve Doğruluk Payı verisi eklenince sonuç iyileşiyor mu?

BASİTÇE ANLATIRSAK
  Bir sonucu tek bir şanslı denemeye bağlamamak için deneyi farklı
  koşullarda tekrar tekrar yapıyoruz ve "kopya çekme" ihtimallerini tek tek
  kapatıyoruz.

NE GİRER?
  veri/ altındaki bütün hazırlanmış veriler, cikti/modeller/

NE ÇIKAR?
  cikti/sonuclar/saglamlik.json
  Şekiller: saglamlik_sizinti, saglamlik_ablasyon, saglamlik_tekrar, saglamlik_ek_veri

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py saglamlik        (yaklaşık 15–20 dakika)
"""
import re, random
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, recall_score
from ortak import (SINIFLAR, PLATFORM_DESEN, OZELLIK_GRUPLARI, TOHUM, VURGU, GRI, TURUNCU, oku, model_yukle, ayarlar,
                   iddia_kanit, tahmin, olasilik, olc, esikli_karar, esik_sec, oof_olasilik, metin_modeli, kara_kutu,
                   cumle_tablosu, secici_egit, secici_puan, gerekce_sec, gerekceli_metin, sozluk_vek, platform_testi,
                   anlam_vektoru, arama_metni, cumlelere_bol, kelimeler, f1, tfidf, lojistik, eslestirilmis, json_yaz,
                   sekil_hazirla, sekil_kaydet, virgul, cubuk_yazisi)

egitim, test, fctr, bulten = oku("egitim"), oku("test"), oku("fctr"), oku("bulten")
A = ayarlar(); sonuc = {}
yakala = lambda k, metin: round(100 * float(np.mean(tahmin(k, metin) == "Yanlış")), 1)

# ---------------- A) Sızıntı kontrolü ----------------
kt, kkt = model_yukle("karar_tum"), model_yukle("kara_kutu_tum")
benzer = (anlam_vektoru(bulten["claim"].map(arama_metni)) @ anlam_vektoru(fctr["claim"].map(arama_metni)).T).max(1)
temiz = benzer < 0.80
sonuc["sizinti"] = {"bulten_n": int(len(bulten)), "egitime_benzeyen": int((~temiz).sum()), "temiz_n": int(temiz.sum()),
                    "izan_tum": yakala(kt, iddia_kanit(bulten)), "izan_temiz": yakala(kt, iddia_kanit(bulten[temiz])),
                    "kara_kutu_tum": yakala(kkt, bulten["claim"]), "kara_kutu_temiz": yakala(kkt, bulten["claim"][temiz])}
print("Sızıntı kontrolü:", sonuc["sizinti"])

# ---------------- B) Hüküm kalıpları silinince ----------------
HUKUM = re.compile(r"\b(doğru değil\w*|doğruyu yansıtma\w*|gerçeği yansıtma\w*|gerçek dışı\w*|asılsız\w*|yalan\w*|yanlış\w*|"
                   r"manipülasyon\w*|dezenformasyon\w*|uydurma\w*|sahte\w*|çarpıtı\w*|aslı yok\w*|doğrudur|doğru\w*|"
                   r"iddia edildiği gibi değil\w*|bulunmamaktadır|söz konusu değil\w*|değildir)\b", re.IGNORECASE)
sil = lambda s: HUKUM.sub(" ", str(s))
sonuc["hukum_kaliplari"] = {
    "test_macroF1_normal": olc(test["kategori"], tahmin(model_yukle("karar"), iddia_kanit(test)))["macroF1"],
    "test_macroF1_hukumsuz": olc(test["kategori"], tahmin(metin_modeli(iddia_kanit(egitim).map(sil), egitim["kategori"]), iddia_kanit(test).map(sil)))["macroF1"],
    "bulten_yakalama_normal": sonuc["sizinti"]["izan_tum"],
    "bulten_yakalama_hukumsuz": yakala(metin_modeli(iddia_kanit(fctr).map(sil), fctr["kategori"]), iddia_kanit(bulten).map(sil))}
print("Hüküm kalıpları:", sonuc["hukum_kaliplari"])

# ---------------- C) Ablasyon: yalnızca eğitim verisi, 5 katlı çapraz doğrulama ----------------
E = cumle_tablosu(egitim); katlar = list(GroupKFold(n_splits=5).split(E, groups=E["belge"]))
tanim = {"Tüm özellikler (İzan)": OZELLIK_GRUPLARI, "Kelimeler olmadan": ["konum", "iddia", "uzunluk"],
         "Konum olmadan": ["kelime", "iddia", "uzunluk"], "İddiaya benzerlik olmadan": ["kelime", "konum", "uzunluk"],
         "Uzunluk olmadan": ["kelime", "konum", "iddia"], "Yalnızca kelimeler": ["kelime"], "Yalnızca konum": ["konum"]}
secim, kat = {}, {}
for ad, g in tanim.items():
    p = np.zeros(len(E)); kat[ad] = []
    for tr, va in katlar:
        p[va] = secici_puan(secici_egit(E.iloc[tr], g), E.iloc[va])
        B_ = E.iloc[va].assign(_p=p[va]); kat[ad].append(float(B_.loc[B_.groupby("belge")["_p"].idxmax(), "skor_duzeltici"].mean()))
    D = E.assign(_p=p); secim[ad] = D.loc[D.groupby("belge")["_p"].idxmax()].set_index("belge")["skor_duzeltici"]
izan = secim["Tüm özellikler (İzan)"]; rng = np.random.default_rng(TOHUM)
abl_A = {ad: {"F1": round(float(s.mean()), 3), "kat_sd": round(float(np.std(kat[ad], ddof=1)), 3),
              "izan_eksi_bu": None if ad.startswith("Tüm") else eslestirilmis(izan.values, s.reindex(izan.index).values, rng=rng)}
         for ad, s in secim.items()}
y_e = egitim["kategori"].values; skf = list(StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(egitim, y_e))
abl_B = {}
for ad, x in {"Yalnızca iddia": egitim["claim"].astype(str), "Yalnızca kanıt": egitim["evidence"].astype(str), "İddia + kanıt (İzan)": iddia_kanit(egitim)}.items():
    mf, yy, dy = [], [], []
    for tr, va in skf:
        p = tahmin(metin_modeli(x.iloc[tr], y_e[tr]), x.iloc[va])
        mf.append(f1_score(y_e[va], p, average="macro")); yy.append(recall_score(y_e[va] == "Yanlış", p == "Yanlış")); dy.append(recall_score(y_e[va] == "Doğru", p == "Doğru"))
    abl_B[ad] = {"macroF1": round(float(np.mean(mf)), 3), "macroF1_sd": round(float(np.std(mf, ddof=1)), 3),
                 "yanlis_yakalama": round(float(np.mean(yy)), 3), "dogru_yakalama": round(float(np.mean(dy)), 3)}
sonuc["ablasyon"] = {"egitim_n": int(len(egitim)), "rastgele_cumle": round(float(E.groupby("belge")["skor_duzeltici"].mean().mean()), 3),
                     "gerekce_secici": abl_A, "karar_modeli_girdisi": abl_B}
print("Ablasyon:", {k: v["F1"] for k, v in abl_A.items()}, {k: v["macroF1"] for k, v in abl_B.items()})

# ---------------- D) 5 farklı rastgele bölmede baştan tekrar ----------------

def bir_bolme(tohum):
    """Bir bölmede bütün modeller sıfırdan kurulur; eşikler yine yalnızca o bölmenin eğitim kısmında seçilir."""
    random.seed(tohum)
    egt, tst = train_test_split(fctr, test_size=0.2, random_state=tohum, stratify=fctr["kategori"])
    egt, tst = egt.reset_index(drop=True), tst.reset_index(drop=True); y = tst["kategori"].values; s = {"tohum": tohum}
    kk = kara_kutu(egt["claim"], egt["kategori"]); s["kara_kutu_macroF1"] = olc(y, tahmin(kk, tst["claim"]))["macroF1"]
    o = tst[tst["claim"].str.contains(PLATFORM_DESEN)]
    pl, rs = platform_testi(lambda xs: tahmin(kk, xs), o["claim"].tolist(), sozluk_vek(kk["vek"]))
    s["platform_degisim"], s["rastgele_degisim"] = 100 * pl.mean(), 100 * rs.mean()
    km = metin_modeli(iddia_kanit(egt), egt["kategori"]); Pt = olasilik(km, iddia_kanit(tst)); t_arg = np.array(SINIFLAR)[Pt.argmax(1)]
    s["izan_macroF1"] = olc(y, t_arg)["macroF1"]; s["yanlis_alarm_esiksiz"] = olc(y, t_arg)["yanlis_alarm"]
    oof = oof_olasilik(iddia_kanit(egt), egt["kategori"]); esik, _ = esik_sec(oof, egt["kategori"].values)
    t_e = esikli_karar(Pt, esik); m = olc(y, t_e)
    s.update(esik=esik, izan_esikli_macroF1=m["macroF1"], yanlis_alarm_esikli=m["yanlis_alarm"], yanlis_yakalama_esikli=m["yanlis_yakalama"])
    Ee, Tt = cumle_tablosu(egt), cumle_tablosu(tst); sec = secici_egit(Ee); Tt["p"] = secici_puan(sec, Tt)
    katki = km["vek"].transform(Tt["cumle"]) @ km["model"].coef_.T
    Tt["xai"] = katki[np.arange(len(Tt)), [list(km["model"].classes_).index(t_arg[b]) for b in Tt["belge"]]]
    sf = lambda col: float(Tt.loc[Tt.groupby("belge")[col].idxmax(), "skor_duzeltici"].mean())
    s["gerekce_izan"], s["gerekce_standart"] = sf("p"), sf("xai"); s["gerekce_rastgele"] = float(Tt.groupby("belge")["skor_duzeltici"].mean().mean())
    ger = tahmin(metin_modeli(gerekceli_metin(sec, egt), egt["kategori"]), gerekceli_metin(sec, tst)); tutarli = t_e == ger; hata = t_e != y
    guven = Pt[np.arange(len(Pt)), [SINIFLAR.index(k) for k in t_e]]
    k_oof = esikli_karar(oof, esik); c_g = float(np.quantile(oof[np.arange(len(oof)), [SINIFLAR.index(k) for k in k_oof]], 0.20))
    birlesik = (guven < c_g) | ~tutarli; ayni = np.isin(np.arange(len(y)), np.argsort(guven)[:int(birlesik.sum())])
    dusuk_ayni_tutarsiz = np.isin(np.arange(len(y)), np.argsort(guven)[:int((~tutarli).sum())])
    s.update(tutarlilik_hata_kati=hata[~tutarli].mean() / hata[tutarli].mean(),
             dusuk_guven_hata_kati=hata[dusuk_ayni_tutarsiz].mean() / hata[~dusuk_ayni_tutarsiz].mean(),
             birlesik_uyari_orani=100 * birlesik.mean(), birlesik_yakalanan_hata=100 * hata[birlesik].sum() / hata.sum(),
             ayni_oranda_dusuk_guven_yakalanan_hata=100 * hata[ayni].sum() / hata.sum(),
             izan_esikli_dogruluk=100 * float(np.mean(t_e == y)), taban_hep_yanlis=100 * float(np.mean(y == "Yanlış")))
    print(f"Bölme {tohum}:", {k: round(float(v), 3) for k, v in s.items() if k != "tohum"})
    return s
B = pd.DataFrame([bir_bolme(t) for t in [1, 2, 3, 4, 5]]).set_index("tohum")
sonuc["tekrar"] = {"bolmeler": B.reset_index().to_dict("records"),
                   "ozet": {k: {"ortalama": round(float(B[k].mean()), 3), "sd": round(float(B[k].std(ddof=1)), 3),
                                "en_dusuk": round(float(B[k].min()), 3), "en_yuksek": round(float(B[k].max()), 3)} for k in B.columns}}

# Hata analizi (asıl bölme): gerekçe F1'i 0 olan kayıtlar hangi türden?
km, sec = model_yukle("karar"), model_yukle("gerekce_secici"); y0 = test["kategori"].values
t0 = esikli_karar(olasilik(km, iddia_kanit(test)), A["karar_esigi"])
tur_say = {"kanit_kisa_veya_ozet_bos": 0, "dogru_cumle_metnin_sonunda": 0, "iddiayi_tekrar_eden_cumle_secildi": 0, "diger": 0}; ornek = []
for _, r in test.iterrows():
    cs, g = gerekce_sec(sec, r["claim"], r["evidence"])
    if len(cs) < 3: continue
    ik = kelimeler(r["claim"]); duz = kelimeler(r["summary"]) - ik; puan = [f1(kelimeler(c), duz) for c in cs]
    if puan[g] > 0: continue
    en = int(np.argmax(puan))
    tur = ("kanit_kisa_veya_ozet_bos" if len(duz) < 4 or max(puan) == 0 else "dogru_cumle_metnin_sonunda" if en >= 0.7 * len(cs)
           else "iddiayi_tekrar_eden_cumle_secildi" if f1(kelimeler(cs[g]), ik) >= 0.3 else "diger")
    tur_say[tur] += 1
    if len(ornek) < 6 and tur != "kanit_kisa_veya_ozet_bos":
        ornek.append({"tur": tur, "iddia": r["claim"], "izan_secti": cs[g][:220], "olmasi_gereken": cs[en][:220]})
sonuc["hata_analizi"] = {"karisma": pd.crosstab(pd.Series(y0, name="gercek"), pd.Series(t0, name="tahmin")).to_dict("index"),
                         "gerekce_F1_sifir": int(sum(tur_say.values())), "gerekce_hata_turleri": tur_say, "gerekce_hata_ornekleri": ornek,
                         "yanlis_alarm_ornekleri": [{"iddia": test.loc[i, "claim"], "ozet": str(test.loc[i, "summary"])[:200]}
                                                    for i in np.where((y0 == "Doğru") & (t0 == "Yanlış"))[0][:4]]}

# ---------------- E) Daha fazla veri işe yarar mı? ----------------
# Ek veri YALNIZCA eğitime eklenir; eşik yine eğitimde (yalnızca FCTR kayıtlarında, katlar dışı) seçilir; test aynıdır.
teyit, dp = oku("teyit_ek"), oku("dogrulukpayi_ek")
def ek_deney(tr, te, ek):
    tr = tr.reset_index(drop=True); oof = np.zeros((len(tr), 3))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(tr, tr["kategori"]):
        x = tr.iloc[a] if ek is None else pd.concat([tr.iloc[a], ek])
        oof[b] = olasilik(metin_modeli(iddia_kanit(x), x["kategori"]), iddia_kanit(tr.iloc[b]))
    e, _ = esik_sec(oof, tr["kategori"].values)
    x = tr if ek is None else pd.concat([tr, ek]); P = olasilik(metin_modeli(iddia_kanit(x), x["kategori"]), iddia_kanit(te))
    return {"esik": e, "esiksiz": olc(te["kategori"], np.array(SINIFLAR)[P.argmax(1)]), "esikli": olc(te["kategori"], esikli_karar(P, e))}
bolmeler = [("asil", egitim, test)] + [(f"bolme_{t}", *train_test_split(fctr, test_size=0.2, stratify=fctr["kategori"], random_state=t)) for t in range(1, 6)]
VARYANT = {"yalniz_fctr": None, "fctr_teyit": teyit, "fctr_dogrulukpayi": dp, "fctr_ikisi": pd.concat([teyit, dp])}
ek_sonuc = {"teyit_n": int(len(teyit)), "teyit_sinif": teyit["kategori"].value_counts().to_dict(),
            "dogrulukpayi_n": int(len(dp)), "dogrulukpayi_sinif": dp["kategori"].value_counts().to_dict()}
for ad, ek in VARYANT.items():
    R = {b: ek_deney(tr, te, ek) for b, tr, te in bolmeler}
    ozet = {}
    for tur in ["esiksiz", "esikli"]:
        for k in ["macroF1", "yanlis_yakalama", "yanlis_alarm"]:
            x = [R[b][tur][k] for b in R if b != "asil"]
            ozet[f"{tur}_{k}"] = {"asil": R["asil"][tur][k], "ort": round(float(np.mean(x)), 3), "sd": round(float(np.std(x)), 3)}
    ek_sonuc[ad] = {"ozet": ozet, "bolmeler": R}
    print("Ek veri", ad, {k: v["ort"] for k, v in ozet.items()})
for k in ["esiksiz_macroF1", "esikli_macroF1"]:
    tur, o = k.split("_", 1)
    ek_sonuc[f"iyilesen_bolme_{k}"] = int(sum(ek_sonuc["fctr_ikisi"]["bolmeler"][b][tur][o] > ek_sonuc["yalniz_fctr"]["bolmeler"][b][tur][o]
                                              for b in ek_sonuc["yalniz_fctr"]["bolmeler"] if b != "asil"))
sonuc["ek_veri"] = ek_sonuc
json_yaz("saglamlik", sonuc)

# ---------------- Şekiller ----------------
plt = sekil_hazirla()
s1, s2 = sonuc["sizinti"], sonuc["hukum_kaliplari"]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
b = axes[0].bar([f"Tüm bülten\n(n={s1['bulten_n']})", f"Eğitime benzeyenler\nçıkarılınca (n={s1['temiz_n']})"], [s1["izan_tum"], s1["izan_temiz"]], color=[GRI, VURGU], width=0.5)
cubuk_yazisi(axes[0], b, "%{:.1f}"); axes[0].set_ylim(0, 105); axes[0].set_title("Sızıntı kontrolü", fontsize=10); axes[0].set_ylabel("Yakalanan yanlış iddia (%)")
b = axes[1].bar(["Normal kanıt", "Hüküm kalıpları\nsilinmiş kanıt"], [s2["bulten_yakalama_normal"], s2["bulten_yakalama_hukumsuz"]], color=[GRI, VURGU], width=0.5)
cubuk_yazisi(axes[1], b, "%{:.1f}"); axes[1].set_ylim(0, 105); axes[1].set_title("\"Doğru değildir\" ezberi kontrolü", fontsize=10)
for a in axes: a.yaxis.grid(True, color="#eeeeee"); a.set_axisbelow(True); a.tick_params(axis="x", labelsize=8.5)
sekil_kaydet(fig, "saglamlik_sizinti")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.25, 1]})
for a, veri, sd, bas, xl in [(ax[0], {k: v["F1"] for k, v in abl_A.items()}, {k: v["kat_sd"] for k, v in abl_A.items()}, "Gerekçe seçici: özellik ablasyonu", "Düzeltici bilgiyle örtüşme (F1)"),
                             (ax[1], {k: v["macroF1"] for k, v in abl_B.items()}, {k: v["macroF1_sd"] for k, v in abl_B.items()}, "Karar modeli: girdi ablasyonu", "Makro F1")]:
    ad = list(veri)[::-1]; d = [veri[k] for k in ad]; e = [sd[k] for k in ad]
    a.barh(ad, d, xerr=e, color=[VURGU if "İzan" in k else GRI for k in ad], height=0.6, error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#444"})
    for i, (v, er) in enumerate(zip(d, e)): a.text(v + er + 0.004, i, f"{v:.3f}".replace(".", ","), va="center", fontsize=9)
    a.xaxis.set_major_formatter(virgul("{:.2f}")); a.set_title(bas, fontsize=10.5); a.set_xlabel(xl); a.set_xlim(0, max(d) * 1.25)
ax[0].axvline(sonuc["ablasyon"]["rastgele_cumle"], color="#c0392b", ls="--", lw=1)
ax[0].text(sonuc["ablasyon"]["rastgele_cumle"] + 0.002, len(abl_A) - 0.45, "rastgele cümle", color="#c0392b", fontsize=8, va="center")
fig.text(0.5, -0.02, "Yalnızca eğitim verisi, 5 katlı çapraz doğrulama (hata çubukları: katlar arası standart sapma). Test verisi kullanılmamıştır.", ha="center", fontsize=8.5, color="#444")
sekil_kaydet(fig, "saglamlik_ablasyon")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, kal, bas, renk, bicim in [(ax[0], [("Platform adı\ndeğişince", "platform_degisim"), ("Rastgele kelime\ndeğişince", "rastgele_degisim")], "Deney 1: karar değişimi (%)", [VURGU, GRI], "%{:.1f}"),
                          (ax[1], [("İzan", "gerekce_izan"), ("Standart\nXAI", "gerekce_standart"), ("Rastgele\ncümle", "gerekce_rastgele")], "Deney 2: gerekçe kalitesi (F1)", [VURGU, GRI, GRI], "{:.3f}"),
                          (ax[2], [("Eşiksiz", "yanlis_alarm_esiksiz"), ("Eşikli", "yanlis_alarm_esikli")], "Deney 3: yanlış alarm (%)", [GRI, VURGU], "%{:.1f}")]:
    tepe = max(max(B[k].max(), B[k].mean() + B[k].std(ddof=1)) for _, k in kal)
    for j, (ad, k) in enumerate(kal):
        a.bar(j, B[k].mean(), color=renk[j], width=0.6, yerr=B[k].std(ddof=1), capsize=4, error_kw={"elinewidth": 1})
        a.scatter(np.full(len(B), j) + np.linspace(-0.12, 0.12, len(B)), B[k], color="black", s=10, zorder=3)
        a.text(j, max(B[k].max(), B[k].mean() + B[k].std(ddof=1)) + 0.04 * tepe, bicim.format(B[k].mean()).replace(".", ","), ha="center", va="bottom", fontsize=9)
    a.set_ylim(0, tepe * 1.18)
    a.set_xticks(range(len(kal))); a.set_xticklabels([x[0] for x in kal]); a.set_title(bas, fontsize=10.5); a.yaxis.set_major_formatter(virgul())
fig.text(0.5, -0.03, "5 farklı rastgele eğitim/test bölmesi: çubuk = ortalama, çizgi = standart sapma, noktalar = her bölme", ha="center", fontsize=8.5, color="#444")
sekil_kaydet(fig, "saglamlik_tekrar")

renk = {"yalniz_fctr": GRI, "fctr_teyit": "#8fbcef", "fctr_dogrulukpayi": "#e8a33d", "fctr_ikisi": VURGU}
etiket = {"yalniz_fctr": f"Yalnızca FCTR ({len(egitim)})", "fctr_teyit": f"+ 1. ek kaynak (+{len(teyit)})",
          "fctr_dogrulukpayi": f"+ 2. ek kaynak (+{len(dp)})", "fctr_ikisi": f"+ ikisi birlikte (+{len(teyit) + len(dp)})"}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8)); G = 0.2
for a, (k, bas) in zip(axes, [("macroF1", "Makro F1 (yüksek iyi)"), ("yanlis_yakalama", "Yanlış iddiaları yakalama, % (yüksek iyi)"), ("yanlis_alarm", "Doğru iddiaya yanlış alarm, % (düşük iyi)")]):
    for j, tur in enumerate(["esiksiz", "esikli"]):
        for i, ad in enumerate(VARYANT):
            o = ek_sonuc[ad]["ozet"][f"{tur}_{k}"]; x = j + (i - 1.5) * G
            a.bar(x, o["ort"], G * 0.92, yerr=o["sd"], color=renk[ad], label=etiket[ad] if (j == 0 and k == "macroF1") else None, error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#444"})
            a.text(x, o["ort"] + o["sd"] + (0.01 if k == "macroF1" else 1), (f"{o['ort']:.2f}" if k == "macroF1" else f"{o['ort']:.0f}").replace(".", ","), ha="center", fontsize=7.5)
    a.set_xticks([0, 1]); a.set_xticklabels(["Eşiksiz", "Eğitimde seçilen eşikle"]); a.set_title(bas, fontsize=10)
    if k == "macroF1": a.yaxis.set_major_formatter(virgul("{:.1f}"))
fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.text(0.5, -0.03, "Aynı test setleri; 5 rastgele bölmenin ortalaması (hata çubukları: bölmeler arası standart sapma). Ek veri yalnızca eğitime eklendi.", ha="center", fontsize=8.5, color="#444")
sekil_kaydet(fig, "saglamlik_ek_veri")
