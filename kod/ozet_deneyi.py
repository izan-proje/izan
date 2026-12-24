"""
ozet_deneyi.py: Dil modeli neden bültenlerde kararsız? (GPU gerekir)

Model, doğrulayıcının kısa özetini okuyarak eğitilmişti. Resmî bültenlerde ve yeni çıkan
haberlerde böyle bir özet yoktur. Bu deneyde iki çözüm sınanır:
  karma   : eğitimde özet yarı yarıya gizlenir; model özet olmadan da karar vermeyi öğrenir
  ozetsiz : model özeti hiç görmez
Her çözümde beş model eğitilir. Hem tek tek modellere hem beş modelin ortak kararına bakılır.
Hangi çözümün seçileceğine yalnızca eğitim verisindeki sonuca bakılarak karar verilir.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from araclar import oku, basari, sonuc_kaydet, MODEL, SINIFLAR, TOHUM
from dil_araclari import egit, olasilik

egitim, test, bulten = oku("egitim.csv"), oku("test.csv"), oku("bulten_test.csv")
y, y_test = egitim["kategori"].values, test["kategori"].values
KOSULLAR = {"ozetle": True, "ozet_olmadan": False}                       # modelin sınandığı iki durum

# ---------- 1) Ek veri: yalnızca az olan "Doğru" ve "Karışık" iddialar çoğaltılır ----------
basi = lambda s: s.astype(str).str.lower().str[:60]                      # iddianın ilk 60 harfi
ek = pd.concat([oku("teyit_ek.csv.gz"), oku("dogrulukpayi_ek.csv"), oku("dogrula_ek.csv.gz")], ignore_index=True)
ek = ek[(ek["kategori"] != "Yanlış") & ~basi(ek["claim"]).isin(basi(test["claim"])) & ~basi(ek["claim"]).isin(basi(egitim["claim"]))]


# ---------- 2) Beş parçalı eğitim ----------
kalan = [int(sys.argv[1]) if len(sys.argv) > 1 else 10]                  # bu çalıştırmada en çok kaç model eğitilsin?


def bes_model(ad, gizleme):
    """Beş model eğitir; her model eğitimde görmediği parçayı, test setini ve bültenleri tahmin eder."""
    klasor = f"{MODEL}/ozet_deneyi_{ad}"
    os.makedirs(klasor, exist_ok=True)
    saklanan = {k: np.zeros((len(egitim), 3)) for k in KOSULLAR}         # her eğitim iddiası için, onu görmemiş modelin tahmini
    testler, bultenler = {k: [] for k in KOSULLAR}, []
    for no, (egitilen, disarida) in enumerate(StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(egitim, y)):
        dosya = f"{klasor}/parca{no}.npz"
        if not os.path.exists(dosya):                                    # biten parça yeniden eğitilmez
            if kalan[0] == 0:
                sys.exit("Bu bölüm bitti. Kalan modeller sonraki defterde eğitilecek.")
            kalan[0] -= 1
            print(f"{ad}: {no + 1}. model eğitiliyor", flush=True)
            model = egit(pd.concat([egitim.iloc[egitilen], ek], ignore_index=True), gizleme)
            tahminler = {"bulten": olasilik(model, bulten)}
            for k, goster in KOSULLAR.items():
                tahminler["saklanan_" + k] = olasilik(model, egitim.iloc[disarida], goster)
                tahminler["test_" + k] = olasilik(model, test, goster)
            np.savez(dosya, **tahminler)
        p = np.load(dosya)
        bultenler.append(p["bulten"])
        for k in KOSULLAR:
            saklanan[k][disarida] = p["saklanan_" + k]
            testler[k].append(p["test_" + k])
    return saklanan, testler, bultenler


# ---------- 3) Karar ve ölçüm ----------
def karar_ver(P, pay):
    """Olasılığı en yüksek sınıf; az örnekli sınıflara küçük bir pay eklenir."""
    return np.array(SINIFLAR)[(np.log(P + 1e-9) + pay).argmax(axis=1)]


def pay_sec(P):
    """Payı yalnızca eğitim verisinde, Makro F1 en yüksek olacak biçimde seçer."""
    adaylar = [np.array([a, b, 0.0]) for a in np.arange(-0.5, 1.51, 0.25) for b in np.arange(-0.5, 1.51, 0.25)]
    return max(adaylar, key=lambda pay: f1_score(y, karar_ver(P, pay), average="macro"))


kesin = np.isin(y_test, ["Doğru", "Yanlış"])                             # doğrulayıcının açıkça doğru ya da yanlış dediği iddialar


def kesin_basari(karar, secim):
    """Seçilen kesin hükümlü iddialardaki başarı."""
    return {"iddia": int(secim.sum()), "dogruluk": round(100 * np.mean(y_test[secim] == karar[secim]), 1),
            "makro_F1": round(100 * f1_score(y_test[secim], karar[secim], labels=["Doğru", "Yanlış"], average="macro"), 1)}


yakalama = lambda P, pay: round(100 * np.mean(karar_ver(P, pay) == "Yanlış"), 1)
sonuc, PAYSIZ = {}, np.zeros(3)
for ad, gizleme in [("karma", 0.5), ("ozetsiz", 1.0)]:
    saklanan, testler, bultenler = bes_model(ad, gizleme)
    r = {}
    for k in KOSULLAR:
        pay, ortak = pay_sec(saklanan[k]), np.mean(testler[k], axis=0)   # ortak karar: beş modelin olasılık ortalaması
        esik = np.quantile(saklanan[k].max(axis=1), 0.20)                # eğitimde en az emin olunan %20'nin sınırı
        emin = ortak.max(axis=1) >= esik                                 # model bu iddialarda karar verir
        r[k] = {"egitim_makro_F1": round(100 * f1_score(y, karar_ver(saklanan[k], PAYSIZ), average="macro"), 1),
                "test_tek_model_makro_F1": [basari(y_test, karar_ver(P, PAYSIZ))["makro_F1"] for P in testler[k]],
                "test_bes_model": basari(y_test, karar_ver(ortak, PAYSIZ)),
                "test_bes_model_payli": {"pay": pay.tolist(), **basari(y_test, karar_ver(ortak, pay))},
                "karar_verilen_%": round(100 * emin.mean(), 1),
                "emin_oldugu_iddialar": basari(y_test[emin], karar_ver(ortak, PAYSIZ)[emin]),
                "kesin_hukumlu": kesin_basari(karar_ver(ortak, PAYSIZ), kesin),
                "kesin_hukumlu_ve_emin": kesin_basari(karar_ver(ortak, PAYSIZ), kesin & emin)}
    tek = [yakalama(P, PAYSIZ) for P in bultenler]
    r["bulten_yakalama_%"] = {"tek_tek": tek, "ortalama": round(np.mean(tek), 1), "standart_sapma": round(np.std(tek, ddof=1), 1),
                              "bes_model": yakalama(np.mean(bultenler, axis=0), PAYSIZ),
                              "bes_model_payli": yakalama(np.mean(bultenler, axis=0), pay_sec(saklanan["ozet_olmadan"]))}
    sonuc[ad] = r
    sonuc_kaydet("ozet_deneyi", sonuc)                                   # her çözüm bitince kaydet

# ---------- 4) Seçim: gerçek kullanımda özet olmadığı için "özet olmadan" sonucuna bakılır ----------
sonuc["secilen"] = max(["karma", "ozetsiz"], key=lambda ad: sonuc[ad]["ozet_olmadan"]["egitim_makro_F1"])
sonuc_kaydet("ozet_deneyi", sonuc)
