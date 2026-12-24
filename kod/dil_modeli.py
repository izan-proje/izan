"""
dil_modeli.py: İzan'ın Türkçe dil modeli (BERTurk). Ekran kartı (GPU) gerekir.

Basit model kelimeleri sayar; BERTurk cümleyi bütün olarak okur ve "doğru" ile
"doğru değil" arasındaki farkı anlar. Hazır BERTurk modeli, doğrulanmış iddialarla
yeniden eğitilir. Model emin değilse karar vermez (çekimser kalır).
Bu, ilk sürümdür; İzan'da kullanılan son sürüm ozet_deneyi.py dosyasındadır.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from araclar import oku, basari, sonuc_kaydet, MODEL, SINIFLAR, TOHUM
from dil_araclari import egit, olasilik, ayirici

KAC_MODEL = int(sys.argv[1]) if len(sys.argv) > 1 else 6                  # bu çalıştırmada en çok kaç model eğitilsin?
KAYIT = MODEL + "/berturk"                                               # olasılıkların kaydedileceği klasör
os.makedirs(KAYIT, exist_ok=True)

egitim, test, bulten = oku("egitim.csv"), oku("test.csv"), oku("bulten_test.csv")

# ---------- 1) Ek veri: yalnızca az olan "Doğru" ve "Karışık" iddialar çoğaltılır ----------
ek = pd.concat([oku("teyit_ek.csv.gz"), oku("dogrulukpayi_ek.csv"), oku("dogrula_ek.csv.gz")], ignore_index=True)
ek = ek[ek["kategori"] != "Yanlış"]
basi = lambda s: s.astype(str).str.lower().str[:60]                      # iddianın ilk 60 harfi
ek_test_disi = ek[~basi(ek["claim"]).isin(basi(test["claim"]))]          # testteki iddialar eğitime karışmasın

# ---------- 2) Asıl model: bütün eğitim verisiyle eğitilir ----------
if not os.path.exists(f"{KAYIT}/test.npy"):                              # daha önce eğitildiyse yeniden eğitme
    yeni = ek_test_disi[~basi(ek_test_disi["claim"]).isin(basi(egitim["claim"]))]
    model = egit(pd.concat([egitim, yeni], ignore_index=True))
    np.save(f"{KAYIT}/bulten.npy", olasilik(model, bulten))
    np.save(f"{KAYIT}/test.npy", olasilik(model, test))
    model.save_pretrained(f"{KAYIT}/model"); ayirici.save_pretrained(f"{KAYIT}/model")
    KAC_MODEL -= 1

# ---------- 3) Beş parçalı eğitim: her seferinde verinin beşte biri saklanır, model onu tahmin eder ----------
bolme = StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(egitim, egitim["kategori"])
for no, (egitilen, saklanan) in enumerate(bolme):
    if os.path.exists(f"{KAYIT}/parca{no}.npz"):
        continue
    if KAC_MODEL == 0:
        sys.exit("Bu bölüm bitti. Kalan modeller sonraki defterde eğitilecek.")
    KAC_MODEL -= 1
    parca = egitim.iloc[egitilen]
    yeni = ek_test_disi[~basi(ek_test_disi["claim"]).isin(basi(parca["claim"]))]
    model = egit(pd.concat([parca, yeni], ignore_index=True))
    np.savez(f"{KAYIT}/parca{no}.npz", saklanan=olasilik(model, egitim.iloc[saklanan]), bulten=olasilik(model, bulten))

# ---------- 4) Emin değilse karar verme ----------
P, gercek = np.load(f"{KAYIT}/test.npy"), test["kategori"].values
karar, guven = np.array(SINIFLAR)[P.argmax(axis=1)], P.max(axis=1)       # karar ve modelin karara güveni
parcalar = [np.load(f"{KAYIT}/parca{no}.npz") for no in range(5)]
egitim_guveni = np.concatenate([p["saklanan"].max(axis=1) for p in parcalar])
esik = np.quantile(egitim_guveni, 0.20)                                  # eğitim verisinde en az emin olunan %20'nin sınırı
emin = guven >= esik                                                     # model bu iddialarda karar verir
kesin = np.isin(gercek, ["Doğru", "Yanlış"])                             # doğrulayıcının açıkça doğru ya da yanlış dediği iddialar


def kesin_basari(secim):
    """Kesin hükümlü iddialardaki başarı."""
    return {"iddia": int(secim.sum()), "dogruluk": round(100 * np.mean(gercek[secim] == karar[secim]), 1),
            "makro_F1": round(100 * f1_score(gercek[secim], karar[secim], labels=["Doğru", "Yanlış"], average="macro"), 1)}


yakalama = lambda olasiliklar: round(100 * np.mean(olasiliklar.argmax(axis=1) == SINIFLAR.index("Yanlış")), 1)
bulten_oranlari = [yakalama(p["bulten"]) for p in parcalar]
sonuc = {"butun_iddialar": basari(gercek, karar),
         "karar_verilen_%": round(100 * emin.mean(), 1), "guven_esigi": round(esik, 3),
         "emin_oldugu_iddialar": basari(gercek[emin], karar[emin]),
         "kesin_hukumlu": kesin_basari(kesin), "kesin_hukumlu_ve_emin": kesin_basari(kesin & emin),
         "bes_egitimde_bulten_%": {"her_egitim": bulten_oranlari, "ortalama": round(np.mean(bulten_oranlari), 1),
                                   "standart_sapma": round(np.std(bulten_oranlari, ddof=1), 1)}}
if os.path.exists(f"{KAYIT}/bulten.npy"):
    sonuc["bulten_yakalama_%"] = yakalama(np.load(f"{KAYIT}/bulten.npy"))
sonuc_kaydet("dil_modeli", sonuc)
