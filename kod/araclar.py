"""
araclar.py: Bütün dosyaların ortak kullandığı fonksiyonlar

Aynı kodu her dosyada tekrar yazmamak için ortak işler burada toplandı:
metni temizleme, model kurma, başarı ölçme ve gerekçe cümlesi seçme.
"""
import os          # klasör işlemleri
import re          # metin içinde kalıp arama
import json        # sonuçları kaydetme
import random      # rastgele seçim
import joblib      # eğitilmiş modeli dosyaya kaydetme
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# ---------- 1) Klasörler ve sabit değerler ----------
ANA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # projenin ana klasörü
VERI = ANA + "/veri"                 # veri dosyaları
MODEL = ANA + "/cikti/modeller"      # eğitilmiş modeller
SONUC = ANA + "/cikti/sonuclar"      # deney sonuçları
SEKIL = ANA + "/cikti/sekiller"      # grafikler
for klasor in [MODEL, SONUC, SEKIL]:
    os.makedirs(klasor, exist_ok=True)      # klasör yoksa oluştur

TOHUM = 42                                           # rastgelelik sabit: her çalıştırmada aynı sonuç çıkar
SINIFLAR = ["Belirsiz/Karışık", "Doğru", "Yanlış"]   # modelin verebileceği üç karar
SINIF_PAYI = np.array([0.25, 0.25, 0.0])             # az örnekli sınıflara eklenen pay (yalnızca eğitim verisinde seçildi)
PLATFORMLAR = ["Twitter", "Instagram", "Facebook", "TikTok", "YouTube", "WhatsApp", "Telegram"]
PLATFORM = re.compile(r"\b(?:" + "|".join(PLATFORMLAR) + ")", re.IGNORECASE)   # metinde platform adı arar


# ---------- 2) Metin işlemleri ----------
def kucuk_harf(metin):
    """Türkçe küçük harfe çevirir. Python'un lower() komutu I ve İ harflerini yanlış çevirir."""
    return str(metin).replace("I", "ı").replace("İ", "i").lower()


def cumlelere_bol(metin):
    """Metni cümlelere ayırır. 20 harften kısa parçalar atılır, en çok 40 cümle alınır."""
    parcalar = re.split(r'(?<=[.!?])\s*(?=[A-ZÇĞİÖŞÜ“"])', str(metin))   # noktadan sonra büyük harf gelirse böl
    return [p.strip() for p in parcalar if len(p.strip()) > 20][:40]


def kelimeler(metin):
    """Metindeki farklı kelimelerin kümesi (üç harften kısa olanlar sayılmaz)."""
    return {k for k in re.findall(r"\w+", kucuk_harf(metin)) if len(k) > 2}


def benzerlik(a, b):
    """İki kelime kümesinin benzerliği (F1): 0 = ortak kelime yok, 1 = tamamen aynı."""
    ortak = len(a & b)                                   # iki kümede de olan kelime sayısı
    return 2 * ortak / (len(a) + len(b)) if ortak else 0.0


def gonderi_temizle(metin):
    """Gönderiden bağlantıları, kullanıcı adlarını ve # işaretini siler."""
    metin = re.sub(r"https?://\S+|www\.\S+", " ", str(metin))          # bağlantılar
    metin = re.sub(r"(^|\s)@\w+", " ", metin).replace("#", " ")        # @kullanıcı ve #
    return re.sub(r"\s+", " ", metin).strip()                          # fazla boşluklar


def arama_metni(metin):
    """Arşivdeki iddiayı ve gönderiyi aynı biçime getirir ("... iddiası" ekini ve sondaki noktayı atar)."""
    metin = str(metin)
    for eski, yeni in [("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')]:
        metin = metin.replace(eski, yeni)                              # tırnakları tek tipe çevir
    metin = re.sub(r"[\s.!?…:;,]+$", "", metin.strip())                # sondaki noktalama
    metin = re.sub(r"\s*(iddiası|iddiaları|İddiası|İddiaları)$", "", metin)
    metin = re.sub(r'^["\s]+|["\s]+$', "", metin)                      # baştaki ve sondaki tırnak
    return kucuk_harf(metin)


def iddia_ve_kanit(tablo):
    """Karar modelinin okuduğu metin: iddia + doğrulama yazısı."""
    return tablo["claim"].astype(str) + " " + tablo["evidence"].astype(str)


# ---------- 3) Dosya işlemleri ----------
def oku(ad):
    """veri/ klasöründeki tabloyu açar."""
    return pd.read_csv(f"{VERI}/{ad}")


def sonuc_kaydet(ad, sonuc):
    """Deney sonucunu ekrana yazar ve cikti/sonuclar/ klasörüne kaydeder."""
    with open(f"{SONUC}/{ad}.json", "w", encoding="utf-8") as dosya:
        json.dump(sonuc, dosya, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(sonuc, ensure_ascii=False, indent=2, default=float))


def model_kaydet(ad, model):
    joblib.dump(model, f"{MODEL}/{ad}.joblib")


def model_ac(ad):
    return joblib.load(f"{MODEL}/{ad}.joblib")


def ek_veri(test):
    """Eğitime eklenen 3164 doğrulama. Test setindeki yazılar kopya olmasın diye çıkarılır."""
    ek = pd.concat([oku("teyit_ek.csv.gz"), oku("dogrulukpayi_ek.csv")], ignore_index=True)
    son_parca = lambda adres: str(adres).rstrip("/").split("/")[-1].lower()   # adresin son bölümü yazıyı tanıtır
    return ek[~ek["url"].map(son_parca).isin(set(test["url"].map(son_parca)))]


# ---------- 4) Karar modelleri ----------
def lojistik(C):
    """Lojistik regresyon. "balanced": az görülen sınıflara daha çok önem verir (verinin %86'sı "Yanlış")."""
    return LogisticRegression(max_iter=2000, class_weight="balanced", C=C, random_state=TOHUM)


def kelime_modeli(metinler, kararlar, kelime_sayisi=20000, C=1.0):
    """Metindeki kelimelere ve ikili kelimelere bakarak karar veren model (TF-IDF + lojistik regresyon)."""
    sayac = TfidfVectorizer(max_features=kelime_sayisi, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=kucuk_harf)
    sayilar = sayac.fit_transform(list(metinler))         # kelimeleri sayılara çevir
    return {"sayac": sayac, "model": lojistik(C).fit(sayilar, list(kararlar))}


def iddia_modeli(iddialar, kararlar):
    """Yalnızca iddiayı okuyan model (5000 kelime)."""
    return kelime_modeli(iddialar, kararlar, kelime_sayisi=5000)


def karar_modeli(metinler, kararlar):
    """İzan'ın basit karar modeli: kelimelere bakan model ile harf parçalarına bakan modelin ortalaması."""
    metinler, kararlar = list(metinler), list(kararlar)
    model = kelime_modeli(metinler, kararlar, C=20)
    # 3-5 harflik parçalar Türkçe ekleri yakalar: "yalanladı", "yalanlandı"
    sayac = TfidfVectorizer(max_features=40000, ngram_range=(3, 5), analyzer="char_wb", min_df=2, sublinear_tf=True, preprocessor=kucuk_harf)
    model["harf"] = {"sayac": sayac, "model": lojistik(5).fit(sayac.fit_transform(metinler), kararlar)}
    return model


def olasilik(model, metinler):
    """Her metin için üç sınıfın olasılığı (SINIFLAR sırasında)."""
    metinler = list(metinler)
    sonuc = model["model"].predict_proba(model["sayac"].transform(metinler))
    if "harf" in model:                                   # iki parçalı modelde ortalama alınır
        harf = model["harf"]
        sonuc = (sonuc + harf["model"].predict_proba(harf["sayac"].transform(metinler))) / 2
    return sonuc


def tahmin(model, metinler):
    """Modelin kararı: olasılığı en yüksek sınıf. Karar modelinde az örnekli sınıflara pay eklenir."""
    puan = np.log(olasilik(model, metinler) + 1e-9)
    if "harf" in model:
        puan = puan + SINIF_PAYI
    return model["model"].classes_[puan.argmax(axis=1)]


def basari(gercek, karar):
    """Rapordaki başarı ölçüleri (yüzde)."""
    gercek, karar = np.array(gercek), np.array(karar)
    return {"makro_F1": round(100 * f1_score(gercek, karar, average="macro"), 1),
            "dogruluk": round(100 * np.mean(gercek == karar), 1),
            "yanlisi_yakalama": round(100 * np.mean(karar[gercek == "Yanlış"] == "Yanlış"), 1),
            "dogruyu_tanima": round(100 * np.mean(karar[gercek == "Doğru"] == "Doğru"), 1),
            "dogruya_yanlis_deme": round(100 * np.mean(karar[gercek == "Doğru"] == "Yanlış"), 1)}


def yakalama(model, metinler):
    """Hepsi yanlış olan iddiaların yüzde kaçına "Yanlış" dendi?"""
    return round(100 * np.mean(tahmin(model, metinler) == "Yanlış"), 1)


# ---------- 5) Gerekçe seçici ----------
OZELLIKLER = ["kelime", "konum", "iddia", "uzunluk"]      # seçicinin her cümlede baktığı dört özellik


def cumle_tablosu(tablo):
    """Her doğrulama yazısını cümlelere ayırır ve her cümlenin özelliklerini hesaplar."""
    satirlar = []
    for no, r in tablo.reset_index(drop=True).iterrows():
        cumleler = cumlelere_bol(r["evidence"])
        if len(cumleler) < 3:                                    # çok kısa yazıda seçim yapılmaz
            continue
        iddia = kelimeler(r["claim"])
        yeni_bilgi = kelimeler(r["summary"]) - iddia             # özette olup iddiada olmayan: düzeltici bilgi
        for sira, cumle in enumerate(cumleler):
            k = kelimeler(cumle)
            satirlar.append({"yazi": no, "sira": sira, "toplam": len(cumleler), "cumle": cumle,
                             "iddia_benzerligi": benzerlik(k, iddia), "F1": benzerlik(k, yeni_bilgi)})
    t = pd.DataFrame(satirlar)
    t["en_iyi"] = (t.groupby("yazi")["F1"].transform("max") == t["F1"]).astype(int)   # öğrenilecek cevap
    return t


def cumle_ozellikleri(t, sayac, ozellikler):
    """Cümlenin özelliklerini modelin okuyacağı sayılara çevirir."""
    parcalar, sayilar = [], []
    if "kelime" in ozellikler: parcalar.append(sayac.transform(t["cumle"]))                      # içindeki kelimeler
    if "konum" in ozellikler: sayilar += [t["sira"] / t["toplam"], (t["sira"] == 0).astype(float)]   # yazıdaki yeri
    if "iddia" in ozellikler: sayilar += [t["iddia_benzerligi"]]                                 # iddiaya benzerliği
    if "uzunluk" in ozellikler: sayilar += [np.log1p(t["cumle"].str.len())]                      # uzunluğu
    if sayilar: parcalar.append(csr_matrix(np.column_stack(sayilar).astype(float)))
    return hstack(parcalar).tocsr()


def secici_egit(t, ozellikler=OZELLIKLER):
    """Doğrulayıcının özetine en çok benzeyen cümleyi bulmayı öğrenen model."""
    sayac = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, preprocessor=kucuk_harf)
    sayac.fit(t["cumle"])
    model = lojistik(0.5).fit(cumle_ozellikleri(t, sayac, ozellikler), t["en_iyi"])
    return {"sayac": sayac, "model": model, "ozellikler": ozellikler}


def secici_puani(secici, t):
    """Her cümlenin "iyi gerekçe" olma olasılığı."""
    return secici["model"].predict_proba(cumle_ozellikleri(t, secici["sayac"], secici["ozellikler"]))[:, 1]


def yazimi_duzelt(cumle):
    """Bitişik kalmış cümleleri ayırır: "uçak yoktuTeyit" yerine "uçak yoktu. Teyit"."""
    cumle = re.sub(r"\b([a-zçğıöşü]{3,})([A-ZÇĞİÖŞÜ][a-zçğıöşü])", r"\1. \2", str(cumle).replace("\xa0", " "))
    return re.sub(r"\s+", " ", cumle).strip()


def iki_cumle_sec(cumleler, puanlar):
    """En iyi cümleyi ve onu tekrar etmeyen en iyi ikinci cümleyi seçer."""
    sira = np.argsort(-np.array(puanlar))                        # puanı yüksekten düşüğe sırala
    ilk = kelimeler(cumleler[sira[0]])
    for i in sira[1:]:
        k = kelimeler(cumleler[i])
        tekrar = len(k & ilk) / max(1, min(len(k), max(1, len(ilk))))   # ortak kelime oranı
        if k and tekrar <= 0.5:                                  # yarıdan azı aynıysa yeni bilgi veriyordur
            if len(cumleler[sira[0]]) + len(cumleler[i]) + 1 <= 420:    # iki cümle çok uzun olmasın
                return [sira[0], i]
            break
    return [sira[0]]


def gerekce_bul(secici, iddia, kanit):
    """Bir iddia için: (bütün cümleler, en iyi cümlenin sırası, kullanıcıya gösterilen gerekçe)."""
    cumleler = cumlelere_bol(kanit)
    if not cumleler:
        return [], None, ""
    t = pd.DataFrame({"cumle": cumleler, "sira": range(len(cumleler)), "toplam": len(cumleler)})
    t["iddia_benzerligi"] = [benzerlik(kelimeler(c), kelimeler(iddia)) for c in cumleler]
    puanlar = secici_puani(secici, t)
    secilen = sorted(iki_cumle_sec(cumleler, puanlar))           # cümleler yazıdaki sırasıyla gösterilir
    return cumleler, int(puanlar.argmax()), " ".join(yazimi_duzelt(cumleler[i]) for i in secilen)


# ---------- 6) Platform testi (Deney 1) ----------
def platform_testi(karar_ver, iddialar, sozluk):
    """
    İddiadaki platform adını diğer altı platformla değiştirir ve kararın kaç kez değiştiğini sayar.
    Karşılaştırma için aynı iddiada altı kez de rastgele bir kelime değiştirilir.
    """
    platform_orani, rastgele_orani = [], []
    for iddia in iddialar:
        ilk_karar = karar_ver([iddia])[0]                                    # değişiklikten önceki karar
        eski = PLATFORM.search(iddia).group(0).lower()                       # iddiada geçen platform
        yeni = [PLATFORM.sub(p, iddia) for p in PLATFORMLAR if p.lower() != eski]
        platform_orani.append(np.mean(karar_ver(yeni) != ilk_karar))         # kararın değişme oranı
        adaylar = [k for k in re.findall(r"\w+", iddia) if len(k) > 3 and not PLATFORM.search(k)]
        yeni = []
        for _ in range(6):                                                   # altı kez rastgele kelime değiştir
            yeni.append(re.sub(r"\b" + re.escape(random.choice(adaylar)) + r"\b", random.choice(sozluk), iddia, count=1))
        rastgele_orani.append(np.mean(karar_ver(yeni) != ilk_karar))
    return 100 * np.array(platform_orani), 100 * np.array(rastgele_orani)


def model_sozlugu(model):
    """Rastgele değişiklikte kullanılan kelimeler: modelin bildiği, platform adı olmayan kelimeler."""
    return [k for k in model["sayac"].get_feature_names_out() if " " not in k and len(k) > 3 and not PLATFORM.search(k)]


def guven_araligi(degerler):
    """Ortalamanın %95 güven aralığı: veriden 2000 kez yeniden örnek çekilir (bootstrap)."""
    uretec, degerler = np.random.default_rng(TOHUM), np.array(degerler)
    ortalamalar = [degerler[uretec.integers(0, len(degerler), len(degerler))].mean() for _ in range(2000)]
    return [round(x, 3) for x in np.percentile(ortalamalar, [2.5, 97.5])]


# ---------- 7) Anlam benzerliği (hazır dil modelleri) ----------
def dil_modeli_ac(ad):
    """Cümleyi sayılara çeviren hazır modeli açar; bilgisayarda yoksa indirir."""
    from sentence_transformers import SentenceTransformer
    yerel = f"{VERI}/hazir_modeller/{ad.replace('/', '__')}"
    return SentenceTransformer(yerel if os.path.exists(yerel) else ad)


def anlam_vektorleri(model, metinler):
    """Anlamı yakın cümlelerin sayıları da birbirine yakın olur; çarpımları benzerliği verir."""
    return model.encode(list(metinler), batch_size=64, normalize_embeddings=True, show_progress_bar=False)


# ---------- 8) Grafik ----------
def cubuk_grafik(ad, baslik, degerler, birim="%"):
    """Basit çubuk grafik çizer. degerler: {çubuğun adı: değeri}"""
    import matplotlib
    matplotlib.use("Agg")                                        # pencere açmadan dosyaya çiz
    import matplotlib.pyplot as plt
    sekil, eksen = plt.subplots(figsize=(7, 3.5))
    cubuklar = eksen.bar(list(degerler), list(degerler.values()), color="#257de0", width=0.55)
    eksen.bar_label(cubuklar)                                    # değeri çubuğun üstüne yaz
    eksen.set_title(baslik); eksen.set_ylabel(birim)
    sekil.tight_layout(); sekil.savefig(f"{SEKIL}/{ad}.png", dpi=300); plt.close(sekil)
