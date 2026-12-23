"""
deney2_gerekce.py: Deney 2, gösterilen gerekçe doğrulayıcının gerekçesine benziyor mu?

Her doğrulama yazısından farklı yöntemlerle bir cümle seçilir. Seçilen cümlenin,
doğrulayıcının özetindeki düzeltici bilgiye benzerliği (F1) karşılaştırılır.
Son bölümde uzmanların eleştirisi üzerine denenen iki cümlelik gerekçe ölçülür.
"""
import re
import numpy as np
from scipy.stats import wilcoxon
from araclar import (oku, model_ac, tahmin, iddia_ve_kanit, cumle_tablosu, secici_puani, iki_cumle_sec, kelimeler, benzerlik,
                     yazimi_duzelt, kucuk_harf, guven_araligi, dil_modeli_ac, anlam_vektorleri, sonuc_kaydet, cubuk_grafik)

test = oku("test.csv")
karar, secici = model_ac("karar_modeli"), model_ac("secici")
t = cumle_tablosu(test)                                                  # testteki bütün cümleler

# ---------- 1) Her yöntem her cümleye bir puan verir; puanı en yüksek cümle gerekçe olur ----------
t["İzan"] = secici_puani(secici, t)
kararlar = tahmin(karar, iddia_ve_kanit(test))
siniflar = list(karar["model"].classes_)
katki = karar["sayac"].transform(t["cumle"]) @ karar["model"].coef_.T    # her cümlenin her karara katkısı
t["Yaygın yöntem"] = [katki[i, siniflar.index(kararlar[y])] for i, y in enumerate(t["yazi"])]   # verilen kararı en çok etkileyen cümle
t["İlk cümle"] = -t["sira"]
t["En uzun cümle"] = t["cumle"].str.len()
t["İddiaya en benzeyen"] = t["iddia_benzerligi"]

def secilen(yontem, olcu="F1"):
    """Her yazıda yöntemin seçtiği cümlenin puanı."""
    return t.loc[t.groupby("yazi")[yontem].idxmax(), olcu].values

yontemler = ["İzan", "Yaygın yöntem", "İlk cümle", "En uzun cümle", "İddiaya en benzeyen"]
F1 = {y: secilen(y) for y in yontemler}
F1["Rastgele cümle"] = t.groupby("yazi")["F1"].mean().values             # rastgele seçimin beklenen puanı
fark = F1["İzan"] - F1["Yaygın yöntem"]
sonuc = {"yazi_sayisi": t["yazi"].nunique(),
         "benzerlik_F1": {y: round(v.mean(), 3) for y, v in F1.items()},
         "izan_yaygin_farki": {"ortalama": round(fark.mean(), 3), "guven_araligi": guven_araligi(fark),
                               "p": wilcoxon(F1["İzan"], F1["Yaygın yöntem"]).pvalue}}       # fark şans eseri mi?

# ---------- 2) Aynı karşılaştırma anlam benzerliğiyle ----------
dil = dil_modeli_ac("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
ozetler = anlam_vektorleri(dil, test["summary"].astype(str))
t["anlam"] = (anlam_vektorleri(dil, t["cumle"]) * ozetler[t["yazi"]]).sum(axis=1)            # cümle ile özetin yakınlığı
sonuc["anlam_benzerligi"] = {y: round(secilen(y, "anlam").mean(), 3) for y in ["İzan", "Yaygın yöntem"]}

# ---------- 3) Uzman görüşünden sonra: bir cümle mi, iki cümle mi? ----------
HUKUM = re.compile(r"yanlış bilgi\w* .{0,40}(tür|örnek)|gerçeği yansıtm|gerçek dışı|(iddia|haber|paylaşım|bilgi)\w*.{0,60}"
                   r"(doğru değil|asılsız|yanlış|gerçek değil|doğru)(dır|dir)?\W*$|teyit|doğrula\w+ (yazı|sonuç)|incele\w*[.:]?$")
OZEL_AD = re.compile(r"(?<=[a-zçğıöşü,;] )[A-ZÇĞİÖŞÜ][\wçğıöşü’']+|\d")   # cümle içindeki özel adlar ve sayılar

def kanitsiz(cumle):
    """Yarım kalan ya da "bu iddia yanlıştır" deyip nedenini söylemeyen kısa cümle mi?"""
    cumle = cumle.strip()
    if not re.search(r'[.!”"\')]$', cumle):                              # noktayla bitmiyorsa yarımdır
        return True
    return bool(HUKUM.search(kucuk_harf(cumle))) and len(cumle) < 130 and len(OZEL_AD.findall(cumle)) < 2

def olc(yontem):
    """Yöntemin bir ve iki cümlelik gerekçelerini ölçer."""
    bir, iki, bos = [], [], []
    for no, g in t.groupby("yazi"):
        bilgi = kelimeler(test["summary"][no]) - kelimeler(test["claim"][no])                # düzeltici bilgi
        cumleler, puanlar = g["cumle"].values, g[yontem].values
        en_iyi = int(np.argsort(-puanlar)[0])
        for liste, secim in [(bir, [en_iyi]), (iki, iki_cumle_sec(cumleler, puanlar))]:
            k = set().union(*[kelimeler(yazimi_duzelt(cumleler[i])) for i in secim])         # gerekçedeki kelimeler
            liste.append([benzerlik(k, bilgi), len(k & bilgi) / max(1, len(bilgi))])         # benzerlik ve kapsama
        bos.append(kanitsiz(cumleler[en_iyi]))
    return np.array(bir), np.array(iki), 100 * np.mean(bos)

for yontem in ["İzan", "Yaygın yöntem"]:
    bir, iki, bos = olc(yontem)
    sonuc[yontem + ": bir ve iki cümle"] = {
        "F1": [round(bir[:, 0].mean(), 3), round(iki[:, 0].mean(), 3)],
        "duzeltici_bilginin_yuzdesi": [round(100 * bir[:, 1].mean(), 1), round(100 * iki[:, 1].mean(), 1)],
        "kanitsiz_cumle_secme_%": round(bos, 1), "p": wilcoxon(iki[:, 0], bir[:, 0]).pvalue}

sonuc_kaydet("deney2", sonuc)
cubuk_grafik("deney2_gerekce", "Seçilen gerekçe düzeltici bilgiye ne kadar benziyor?", sonuc["benzerlik_F1"], "F1")
