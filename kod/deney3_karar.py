"""
deney3_karar.py — DENEY 3: İZAN'IN KARARI NE KADAR GÜVENİLİR, NE ZAMAN UYARMALI?
================================================================================

AMAÇ
  İzan'ın karar modelini dört açıdan sınar:
    1) Başarı: test setinde Makro F1 ve sınıf bazlı ölçütler (kara kutuyla karşılaştırmalı)
    2) Genelleme: hiç görülmemiş resmî bültenler, zamana göre bölme, afet iddiaları
    3) Yanlış alarm: doğru iddialara "yanlış" deme oranı; eğitimde seçilen eşik ve
       "önce gerekçe, sonra karar" modeli
    4) Uyarı: İzan hangi kararlarında kullanıcıyı uyarmalı? Düşük güven ve
       karar–gerekçe tutarlılığı karşılaştırılır.

BASİTÇE ANLATIRSAK
  Bir öğrenciyi yalnızca kendi sınıfının sınavında değil, başka okulun
  sorularında, yeni çıkan sorularda ve deprem gibi zor konularda da
  deniyoruz. Ayrıca "emin değilim" demesi gereken soruları bilip bilmediğine
  bakıyoruz.

NE GİRER?
  veri/egitim.csv, veri/test.csv, veri/fctr_temiz.csv, veri/bulten_test.csv
  cikti/modeller/ (kara_kutu, karar, karar_tum, kara_kutu_tum, gerekce_secici, gerekceli_karar, ayarlar.json)

NE ÇIKAR?
  cikti/sonuclar/deney3.json
  Şekiller: deney3_dis_test, deney3_karmasiklik, deney3_zaman, deney3_esik, deney3_yanlis_alarm

TEST VERİSİ KİLİDİ
  Eşik ve güven eşiği modeller.py'de yalnızca eğitim verisiyle seçildi. Bu
  dosya test verisini yalnızca son ölçüm için kullanır.

NASIL ÇALIŞTIRILIR?
  python kod/calistir.py deney3
"""
import numpy as np, pandas as pd
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, balanced_accuracy_score,
                             average_precision_score, f1_score, recall_score)
from sklearn.model_selection import train_test_split
from ortak import (SINIFLAR, AFET, VURGU, GRI, TURUNCU, YAZI, TOHUM, oku, model_yukle, ayarlar, iddia_kanit, tahmin,
                   olasilik, olc, esikli_karar, gerekceli_metin, metin_modeli, kara_kutu, cohen_h, json_yaz,
                   sekil_hazirla, sekil_kaydet, virgul, cubuk_yazisi)

egitim, test, fctr, bulten = oku("egitim"), oku("test"), oku("fctr"), oku("bulten")
kk, karar, secici, gk = model_yukle("kara_kutu"), model_yukle("karar"), model_yukle("gerekce_secici"), model_yukle("gerekceli_karar")
A = ayarlar(); esik = A["karar_esigi"]
y = test["kategori"].values
sonuc = {"karar_esigi": esik, "taban_hep_yanlis_dogruluk_%": round(100 * float(np.mean(y == "Yanlış")), 1)}

# ---------------- 1) Başarı ve sınıf bazlı ölçütler ----------------
def dengeli(k, metin):
    """Makro F1, dengeli doğruluk ve her sınıf için kesinlik, duyarlılık, F1, özgüllük, PR-AUC."""
    p = tahmin(k, metin); P = olasilik(k, metin)
    Pr, R, F, _ = precision_recall_fscore_support(y, p, labels=SINIFLAR, zero_division=0)
    cm = confusion_matrix(y, p, labels=SINIFLAR); n = len(SINIFLAR)
    ozg = [cm[np.arange(n) != i][:, np.arange(n) != i].sum() / cm[np.arange(n) != i].sum() for i in range(n)]
    return {"macroF1": round(float(f1_score(y, p, average="macro")), 3), "dengeli_dogruluk": round(float(balanced_accuracy_score(y, p)), 3),
            "sinif": {s: {"kesinlik": round(float(Pr[i]), 3), "duyarlilik": round(float(R[i]), 3), "F1": round(float(F[i]), 3),
                          "ozgulluk": round(float(ozg[i]), 3), "PR_AUC": round(float(average_precision_score(y == s, P[:, i])), 3),
                          "sans_PR_AUC": round(float(np.mean(y == s)), 3)} for i, s in enumerate(SINIFLAR)}}
sonuc["basari"] = {"kara_kutu": dengeli(kk, test["claim"]), "izan": dengeli(karar, iddia_kanit(test))}

# ---------------- 2) Genelleme: bültenler, zaman, afet ----------------
kkt, kt = model_yukle("kara_kutu_tum"), model_yukle("karar_tum")
yakala = lambda t, m=None: round(100 * float(np.mean((t if m is None else t[m]) == "Yanlış")), 1)
t_kk, t_iz = tahmin(kkt, bulten["claim"]), tahmin(kt, iddia_kanit(bulten)); af = bulten["afet"].values
sonuc["dis_test"] = {"n": int(len(bulten)), "afet_n": int(af.sum()),
                     "kara_kutu": {"yakalama": yakala(t_kk), "afet_yakalama": yakala(t_kk, af)},
                     "izan": {"yakalama": yakala(t_iz), "afet_yakalama": yakala(t_iz, af)}}
sonuc["dis_test"]["cohen_h"] = cohen_h(sonuc["dis_test"]["izan"]["yakalama"] / 100, sonuc["dis_test"]["kara_kutu"]["yakalama"] / 100)

fctr["tarih"] = pd.to_datetime(fctr["tarih"], errors="coerce")
eski, yeni = fctr[fctr["tarih"] < "2022-07-01"], fctr[fctr["tarih"] >= "2022-07-01"]
tr_, te_ = train_test_split(fctr, test_size=len(yeni) / len(fctr), random_state=TOHUM, stratify=fctr["kategori"])
sonuc["zaman"] = {"egitim_n": int(len(eski)), "test_n": int(len(yeni))}
for ad, kur, metin in [("kara_kutu", kara_kutu, lambda d: d["claim"]), ("izan", metin_modeli, iddia_kanit)]:
    f_rast = olc(te_["kategori"], tahmin(kur(metin(tr_), tr_["kategori"]), metin(te_)))["macroF1"]
    f_zaman = olc(yeni["kategori"], tahmin(kur(metin(eski), eski["kategori"]), metin(yeni)))["macroF1"]
    sonuc["zaman"][ad] = {"rastgele_bolme_macroF1": f_rast, "eskiden_yeniye_macroF1": f_zaman}

t_test = tahmin(karar, iddia_kanit(test))
af_t = (test["claim"].str.contains(AFET, case=False) | test["summary"].astype(str).str.contains(AFET, case=False)).values
sonuc["afet"] = {g: {"n": int(m.sum()), "macroF1": round(float(f1_score(y[m], t_test[m], average="macro")), 3),
                     "yanlis_duyarlilik": round(float(recall_score(y[m], t_test[m], labels=["Yanlış"], average="macro")), 3)}
                 for g, m in [("afet", af_t), ("diger", ~af_t)]}

# ---------------- 3) Yanlış alarm: eşik ve "önce gerekçe, sonra karar" ----------------
Pt, Pb = olasilik(karar, iddia_kanit(test)), olasilik(karar, iddia_kanit(bulten))
argmax = lambda P: np.array(SINIFLAR)[P.argmax(1)]
tam = esikli_karar(Pt, esik)
sonuc["esik"] = {"esiksiz": {**olc(y, argmax(Pt)), "bulten_yakalama": yakala(argmax(Pb))},
                 "esikli": {**olc(y, tam), "bulten_yakalama": yakala(esikli_karar(Pb, esik))},
                 "makroF1_esigi": {"esik": A["karar_esigi_makroF1"], **olc(y, esikli_karar(Pt, A["karar_esigi_makroF1"]))},
                 "test_dogru_n": int((y == "Doğru").sum())}
ger = tahmin(gk, gerekceli_metin(secici, test))
sonuc["once_gerekce"] = {ad: {**olc(y, t), "tahmin_edilen_yanlis_%": round(100 * float(np.mean(t == "Yanlış")), 1)}
                         for ad, t in [("kara_kutu", tahmin(kk, test["claim"])), ("izan_tum_kanit", argmax(Pt)), ("izan_once_gerekce", ger)]}

# ---------------- 4) İzan ne zaman uyarmalı? ----------------
# İki işaret: (a) modelin kararına güveni düşük mü? (b) yalnızca gerekçe cümlesine bakan ikinci model
# aynı kararı veriyor mu? Bunları ve birleşimini, aynı uyarı oranında düşük güvenle karşılaştırıyoruz.
tutarli = tam == ger; hata = tam != y
guven = Pt[np.arange(len(Pt)), [SINIFLAR.index(k) for k in tam]]
def uyari_olc(u):
    return {"uyari_orani_%": round(100 * float(u.mean()), 1), "uyarili_hata_%": round(100 * float(hata[u].mean()), 1),
            "uyarisiz_hata_%": round(100 * float(hata[~u].mean()), 1), "hata_kati": round(float(hata[u].mean() / hata[~u].mean()), 2),
            "yakalanan_hata_%": round(100 * float(hata[u].sum() / hata.sum()), 1),
            "uyarisiz_hep_yanlis_dogrulugu_%": round(100 * float(np.mean(y[~u] == "Yanlış")), 1)}
dusuk = guven < A["guven_esigi"]; birlesik = dusuk | ~tutarli
ayni_oran = np.isin(np.arange(len(y)), np.argsort(guven)[:int(birlesik.sum())])
sonuc["uyari"] = {"guven_esigi": A["guven_esigi"], "tutarli_%": round(100 * float(tutarli.mean()), 1),
                  "yalnizca_tutarlilik": uyari_olc(~tutarli), "yalnizca_dusuk_guven": uyari_olc(dusuk),
                  "birlesik_izan": uyari_olc(birlesik), "ayni_oranda_dusuk_guven": uyari_olc(ayni_oran)}
# Kullanıcıya etiket ters gösterilirse (ör. biri İzan'ın çıktısını değiştirirse) tutarlılık denetimi bunu yakalar mı?
maske = np.isin(tam, ["Yanlış", "Doğru"]); ters = {"Yanlış": "Doğru", "Doğru": "Yanlış"}
sonuc["uyari"]["ters_etiket_yakalama_%"] = round(100 * float(np.mean(np.array([ters[t] for t in tam[maske]]) != ger[maske])), 1)
sonuc["uyari"]["ters_etiket_n"] = int(maske.sum())
json_yaz("deney3", sonuc)

# ---------------- 5) Şekiller ----------------
plt = sekil_hazirla(); dt = sonuc["dis_test"]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
b = ax.bar(["Yalnızca iddiayı okuyan\n(kara kutu)", "İddia + kanıtı okuyan\n(İzan)"], [dt["kara_kutu"]["yakalama"], dt["izan"]["yakalama"]], color=[GRI, VURGU], width=0.55)
cubuk_yazisi(ax, b, "%{:.1f}"); ax.set_ylim(0, 105); ax.set_ylabel("Yanlış olarak yakalanan (%)"); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title(f"Hiç görülmemiş resmî bültenlerdeki {dt['n']} yanlış iddia")
sekil_kaydet(fig, "deney3_dis_test")

SIRA = ["Yanlış", "Belirsiz/Karışık", "Doğru"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, t, bas in zip(axes, [tahmin(kk, test["claim"]), argmax(Pt)], ["Kara kutu (yalnızca iddia)", "İzan karar modeli (iddia + kanıt)"]):
    cm = confusion_matrix(y, t, labels=SIRA); oran = cm / cm.sum(1, keepdims=True)
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n(%{100 * oran[i, j]:.0f})", ha="center", va="center", fontsize=8.5, color="white" if oran[i, j] > 0.55 else YAZI)
    ax.set_xticks(range(3), ["Yanlış", "Belirsiz", "Doğru"]); ax.set_yticks(range(3), ["Yanlış", "Belirsiz", "Doğru"])
    ax.set_xlabel("Model tahmini"); ax.set_ylabel("Gerçek etiket"); ax.set_title(bas, fontsize=10)
    for sp in ax.spines.values(): sp.set_visible(False)
sekil_kaydet(fig, "deney3_karmasiklik")

z = sonuc["zaman"]; fig, ax = plt.subplots(figsize=(6.4, 3.4)); x = np.arange(2)
b1 = ax.bar(x - 0.18, [z["kara_kutu"]["rastgele_bolme_macroF1"], z["izan"]["rastgele_bolme_macroF1"]], 0.36, color=GRI, label="Rastgele bölme")
b2 = ax.bar(x + 0.18, [z["kara_kutu"]["eskiden_yeniye_macroF1"], z["izan"]["eskiden_yeniye_macroF1"]], 0.36, color=VURGU, label="Eski → yeni (zamana göre)")
cubuk_yazisi(ax, b1, "{:.3f}"); cubuk_yazisi(ax, b2, "{:.3f}")
ax.set_xticks(x, ["Kara kutu (yalnızca iddia)", "İzan (iddia + kanıt)"]); ax.set_ylabel("Makro F1"); ax.set_ylim(0, 0.75); ax.yaxis.set_major_formatter(virgul())
ax.legend(frameon=False, fontsize=8.5); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True); ax.set_title("Modeller zamanla eskiyor: arşiv güncel tutulmalı")
sekil_kaydet(fig, "deney3_zaman")

E = np.round(np.arange(0.30, 0.96, 0.01), 2)
egri = [(olc(y, esikli_karar(Pt, e)), yakala(esikli_karar(Pb, e))) for e in E]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.plot(E, [r[0]["yanlis_yakalama"] for r in egri], color=VURGU, lw=2, label="FCTR testinde yanlış iddiaları yakalama")
ax.plot(E, [r[1] for r in egri], color=VURGU, lw=2, ls="--", label="Hiç görülmemiş bültenlerde yakalama")
ax.plot(E, [r[0]["yanlis_alarm"] for r in egri], color=TURUNCU, lw=2, label="Yanlış alarm (doğru iddialara \"yanlış\" deme)")
ax.axvline(esik, color=GRI, lw=1, ls=":"); ax.text(esik + 0.008, 50, "Eğitimde seçilen eşik\n(alarm ≤ %30)", fontsize=8, color="#5f6368", va="center")
ax.set_xlabel("\"Yanlış\" demek için gereken en düşük olasılık (eşik)"); ax.set_ylabel("Oran (%)"); ax.set_ylim(0, 102)
ax.xaxis.set_major_formatter(virgul("{:.1f}")); ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.9), frameon=False)
ax.set_title("Eşik seçimi: yakalama ve yanlış alarm dengesi (eşik test verisine bakılmadan seçildi)")
sekil_kaydet(fig, "deney3_esik")

og = sonuc["once_gerekce"]; kl = ["kara_kutu", "izan_tum_kanit", "izan_once_gerekce"]; x = np.arange(3)
fig, ax = plt.subplots(figsize=(7.2, 3.4))
b1 = ax.bar(x - 0.18, [100 * og[k]["macroF1"] for k in kl], 0.36, color=VURGU, label="Makro F1 (×100)")
b2 = ax.bar(x + 0.18, [og[k]["yanlis_alarm"] for k in kl], 0.36, color=GRI, label="Doğru iddiaya \"yanlış\" deme (%)")
cubuk_yazisi(ax, b1, "{:.1f}"); cubuk_yazisi(ax, b2, "%{:.1f}")
ax.set_xticks(x, ["Kara kutu\n(yalnızca iddia)", "İzan\n(tüm kanıt)", "İzan\n(önce gerekçe, sonra karar)"], fontsize=8.5); ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=8.5); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title(f"Başarı ve yanlış alarm (FCTR test, doğru iddia n = {sonuc['esik']['test_dogru_n']})")
sekil_kaydet(fig, "deney3_yanlis_alarm")
