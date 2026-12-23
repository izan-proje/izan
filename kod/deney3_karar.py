"""
deney3_karar.py: Deney 3, basit karar modeli hiç görmediği veride güvenilir mi?

Model FCTR testinde ve hiç görmediği 2510 bülten kaydında sınanır. Beş kez yeniden
eğitilerek sonucun tek bir eğitime bağlı olup olmadığına bakılır. Son bölümde
ters gösterilen kararların denetim modeliyle yakalanıp yakalanmadığı ölçülür.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from araclar import (oku, model_ac, ek_veri, iddia_ve_kanit, karar_modeli, olasilik, tahmin, basari, yakalama, gerekce_bul,
                     sonuc_kaydet, cubuk_grafik, SINIFLAR, TOHUM)

egitim, test, bulten = oku("egitim.csv"), oku("test.csv"), oku("bulten_test.csv")
gercek, sonuc = test["kategori"].values, {}

# ---------- 1) Test setindeki başarı ----------
karar = model_ac("karar_modeli")
sonuc["yalnizca_iddia"] = basari(gercek, tahmin(model_ac("iddia_modeli"), test["claim"]))
sonuc["iddia_ve_kanit"] = basari(gercek, tahmin(karar, iddia_ve_kanit(test)))

# ---------- 2) Hiç görülmemiş bültenler ----------
iddia_tum, karar_tum = model_ac("iddia_modeli_tum"), model_ac("karar_modeli_tum")
afet = bulten[bulten["afet"]]                                            # deprem, sel, yangın gibi konular
sonuc["bulten_yakalama_%"] = {"yalnizca_iddia": yakalama(iddia_tum, bulten["claim"]),
                              "iddia_ve_kanit": yakalama(karar_tum, iddia_ve_kanit(bulten)),
                              "afet_yalnizca_iddia": yakalama(iddia_tum, afet["claim"]),
                              "afet_iddia_ve_kanit": yakalama(karar_tum, iddia_ve_kanit(afet))}

# ---------- 3) Beş kez yeniden eğitim ----------
ek, oranlar = ek_veri(test), []
for parca, _ in StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(egitim, egitim["kategori"]):
    veri = pd.concat([egitim.iloc[parca], ek])                           # her seferinde eğitimin farklı %80'i
    oranlar.append(yakalama(karar_modeli(iddia_ve_kanit(veri), veri["kategori"]), iddia_ve_kanit(bulten)))
sonuc["bes_egitimde_bulten_%"] = {"her_egitim": oranlar, "ortalama": round(np.mean(oranlar), 1),
                                  "standart_sapma": round(np.std(oranlar, ddof=1), 1)}

# ---------- 4) Karar ters gösterilirse denetim modeli fark ediyor mu? ----------
ESIK = 0.54                                                              # "Yanlış" demek için gereken olasılık (eğitim verisinde seçildi)
P = olasilik(karar, iddia_ve_kanit(test))
diger = np.where(P[:, 0] >= P[:, 1], SINIFLAR[0], SINIFLAR[1])           # eşik aşılmazsa diğer iki sınıftan büyük olan
esikli = np.where(P[:, 2] >= ESIK, "Yanlış", diger)
secici, metinler = model_ac("secici"), []
for _, r in test.iterrows():
    cumleler, sira, _ = gerekce_bul(secici, r["claim"], r["evidence"])
    metinler.append(r["claim"] + " " + (cumleler[sira] if cumleler else ""))
denetim = tahmin(model_ac("gerekce_modeli"), metinler)                   # yalnızca gerekçeye bakan modelin kararı
kesin = np.isin(esikli, ["Doğru", "Yanlış"])                             # ters çevrilebilen kararlar
ters = np.where(esikli[kesin] == "Doğru", "Yanlış", "Doğru")             # kararı bilerek ters çevir
sonuc["ters_karari_yakalama"] = {"karar_sayisi": int(kesin.sum()), "yakalanan_%": round(100 * np.mean(ters != denetim[kesin]), 1)}

sonuc_kaydet("deney3", sonuc)
cubuk_grafik("deney3_bulten", "Hiç görülmemiş bültenlerde yakalanan yanlış iddialar",
             {"Yalnızca iddia": sonuc["bulten_yakalama_%"]["yalnizca_iddia"], "İddia + kanıt": sonuc["bulten_yakalama_%"]["iddia_ve_kanit"]})
