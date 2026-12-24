"""
ablasyon.py: Yöntemin hangi parçası ne kadar işe yarıyor?

Ablasyon, bir parçayı çıkarıp sonucun ne kadar düştüğüne bakmaktır. Çok düşüyorsa o parça önemlidir.
1) Gerekçe seçici : özelliklerden biri çıkarılınca seçilen cümle ne kadar kötüleşiyor?
2) Karar modeli   : yalnızca iddiayı ya da yalnızca kanıtı okursa ne oluyor?
3) Dil modeli     : kanıtı okumazsa ya da ek veriyle eğitilmezse ne oluyor? (GPU gerekir, yaklaşık 25 dakika)
"""
import os
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from araclar import (oku, tahmin, basari, iddia_ve_kanit, kelime_modeli, cumle_tablosu, secici_egit, secici_puani,
                     sonuc_kaydet, cubuk_grafik, OZELLIKLER, MODEL, SINIFLAR, TOHUM)

egitim, test, sonuc = oku("egitim.csv"), oku("test.csv"), {}             # 1 ve 2 yalnızca eğitim verisiyle yapılır

# ---------- 1) Gerekçe seçicinin özellikleri ----------
t = cumle_tablosu(egitim)
denemeler = {"Bütün özellikler": OZELLIKLER, "Yalnızca kelimeler": ["kelime"], "Yalnızca konum": ["konum"]}
for o in OZELLIKLER:
    denemeler[o + " olmadan"] = [x for x in OZELLIKLER if x != o]        # özelliklerden birini çıkar
sonuc["gerekce_secici_F1"] = {}
for ad, ozellikler in denemeler.items():
    t["puan"] = 0.0
    for e, s in GroupKFold(5).split(t, groups=t["yazi"]):                # aynı yazının cümleleri aynı parçada kalır
        t.loc[t.index[s], "puan"] = secici_puani(secici_egit(t.iloc[e], ozellikler), t.iloc[s])
    sonuc["gerekce_secici_F1"][ad] = round(t.loc[t.groupby("yazi")["puan"].idxmax(), "F1"].mean(), 3)

# ---------- 2) Karar modelinin okuduğu metin ----------
sonuc["karar_modeli_makro_F1"] = {}
for ad, metin in {"Yalnızca iddia": egitim["claim"], "Yalnızca kanıt": egitim["evidence"].astype(str), "İddia + kanıt": iddia_ve_kanit(egitim)}.items():
    puanlar = []
    for e, s in StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(egitim, egitim["kategori"]):
        karar = tahmin(kelime_modeli(metin.iloc[e], egitim["kategori"].iloc[e]), metin.iloc[s])
        puanlar.append(f1_score(egitim["kategori"].iloc[s], karar, average="macro"))
    sonuc["karar_modeli_makro_F1"][ad] = round(100 * np.mean(puanlar), 1)

# ---------- 3) Dil modeli ----------
KAYIT = MODEL + "/ablasyon"                                             # eğitilen modellerin tahminleri burada saklanır
os.makedirs(KAYIT, exist_ok=True)
bos = lambda tablo: tablo.assign(evidence="", summary="")                # kanıtı ve özeti siler, yalnızca iddia kalır
sonuc["dil_modeli_test"] = {}
for ad, dosya, hazirla in [("Yalnızca iddia", "iddia", bos), ("Ek veri olmadan", "eksiz", lambda tablo: tablo)]:
    yol = f"{KAYIT}/{dosya}.npy"
    if not os.path.exists(yol):                                          # daha önce eğitildiyse yeniden eğitme
        from dil_araclari import egit, olasilik
        np.save(yol, olasilik(egit(hazirla(egitim)), hazirla(test)))
    sonuc["dil_modeli_test"][ad] = basari(test["kategori"], np.array(SINIFLAR)[np.load(yol).argmax(axis=1)])
asil = np.load(MODEL + "/berturk/test.npy")                              # asıl modelin tahminleri (dil_modeli.py)
sonuc["dil_modeli_test"]["İzan (kanıt + ek veri)"] = basari(test["kategori"], np.array(SINIFLAR)[asil.argmax(axis=1)])

sonuc_kaydet("ablasyon", sonuc)
cubuk_grafik("ablasyon", "Gerekçe seçiciden bir özellik çıkarılınca (F1)", {k.replace(" ", "\n"): v for k, v in sonuc["gerekce_secici_F1"].items()}, "F1")
