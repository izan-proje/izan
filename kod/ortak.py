"""
ortak.py — BÜTÜN DOSYALARIN KULLANDIĞI ORTAK ARAÇLAR
====================================================

AMAÇ
  Projedeki her dosyanın aynı şekilde kullandığı her şey burada, tek yerde:
  klasör yolları, Türkçe metin işleme, modellerin kuruluşu, ölçüler,
  dosya okuma/yazma ve şekil biçimi.

BASİTÇE ANLATIRSAK
  Bir alet çantası. Her deney aynı tornavidayı kullansın diye aletleri tek
  çantada tutuyoruz. Bir ayarı değiştirmek gerekirse yalnızca burada
  değiştiririz; bütün deneyler aynı anda güncellenir.

NE GİRER / NE ÇIKAR?
  Tek başına çalıştırılmaz; diğer dosyalar "from ortak import ..." ile kullanır.

ÖNEMLİ: İNTERNET VE DRIVE
  Dil modelleri (MiniLM, CLIP, BERTurk, Whisper) ilk kullanımda indirilir ve
  veri/model_onbellegi/ klasörüne kaydedilir. Proje Drive'da durduğu için
  Colab'da ikinci çalıştırmadan itibaren hiçbir model yeniden indirilmez.
"""
import os, re, json, random
import numpy as np

# ---------------- 1) Klasörler ----------------
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = f"{KOK}/veri"                          # ham ve hazırlanmış veriler (bir kez indirilir)
CIKTI = f"{KOK}/cikti"                        # modeller, sonuçlar ve şekiller
MODEL = f"{CIKTI}/modeller"
SONUC = f"{CIKTI}/sonuclar"
SEKIL = f"{CIKTI}/sekiller"
ANKET = f"{KOK}/anket"                        # anket formları ve yanıtları
for _k in (VERI, MODEL, SONUC, SEKIL):
    os.makedirs(_k, exist_ok=True)

# Dil modelleri Drive'daki önbelleğe iner; bir kez indirildikten sonra internete çıkılmaz.
ONBELLEK = f"{VERI}/model_onbellegi"
os.environ.setdefault("HF_HOME", ONBELLEK)
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

TOHUM = 42
random.seed(TOHUM); np.random.seed(TOHUM)

# ---------------- 2) Sabitler ----------------
SINIFLAR = ["Belirsiz/Karışık", "Doğru", "Yanlış"]
# FCTR'deki 8 etiket 3 sınıfa indirgenir (az örnekli sınıflar tek başına öğrenilemez).
ETIKET = {"yanlış": "Yanlış", "çoğunlukla yanlış": "Yanlış", "doğru": "Doğru", "çoğunlukla doğru": "Doğru",
          "karma": "Belirsiz/Karışık", "kismen yanliş": "Belirsiz/Karışık", "yarı doğru": "Belirsiz/Karışık",
          "sonuçlandırılamadı": "Belirsiz/Karışık"}
PLATFORMLAR = ["Twitter", "Instagram", "Facebook", "TikTok", "YouTube", "WhatsApp", "Telegram"]
PLATFORM_DESEN = re.compile(r"\b(?:" + "|".join(PLATFORMLAR) + r")", re.IGNORECASE)
AFET = r"deprem|afet|enkaz|sel |sele |yangın|tsunami|afad|artçı|depremzede"
DIL_MODELI = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# ---------------- 3) Türkçe metin araçları ----------------
def tr_kucuk(s):
    """Türkçe küçük harf: I -> ı, İ -> i (Python'un lower() fonksiyonu bunu bilmez)."""
    return str(s).replace("I", "ı").replace("İ", "i").lower()

def cumlelere_bol(metin, maks=40):
    """Kanıt metnini cümlelere ayırır; gerekçe her zaman bir cümle olarak seçilir."""
    p = re.split(r'(?<=[.!?])\s*(?=[A-ZÇĞİÖŞÜ“"])', str(metin))
    return [x.strip() for x in p if len(x.strip()) > 20][:maks]

def kelimeler(s):
    """Metnin kelime kümesi (3 harften kısa kelimeler sayılmaz)."""
    return set(w for w in re.findall(r"\w+", tr_kucuk(s)) if len(w) > 2)

def f1(A, B):
    """İki kelime kümesinin örtüşmesi: 0 = ortak kelime yok, 1 = aynı."""
    if not A or not B:
        return 0.0
    k = len(A & B)
    return 0.0 if k == 0 else 2 * k / (len(A) + len(B))

def arama_metni(s):
    """
    Arşiv aramasında iki tarafı aynı biçime getirir: arşivdeki iddialar
    "... iddiası" diye biter, kullanıcının gönderisi "Hatay'da baraj patladı!"
    gibidir. Tırnakları birleştirir, sondaki noktalamayı ve "iddiası"nı atar.
    """
    s = str(s).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').strip()
    s = re.sub(r"[\s.!?…:;,]+$", "", s)
    s = re.sub(r"\s*(iddiası|iddiaları|İddiası|İddiaları)$", "", s)
    s = re.sub(r'^["\s]+|["\s]+$', "", s)
    return tr_kucuk(s)

def iddia_kanit(d):
    """Karar modelinin girdisi: iddia + kanıt metni."""
    return d["claim"].astype(str) + " " + d["evidence"].astype(str)

# ---------------- 4) Veri okuma ----------------
def oku(ad):
    """
    Hazırlanmış veriler (veri.py üretir):
      egitim, test   : FCTR'nin %80/%20 bölmesi (tohum 42)
      fctr           : FCTR'nin tamamı (temizlenmiş, 3 sınıflı)
      bulten         : resmî dezenformasyon bültenleri (dış test; hepsi yanlış iddia)
      arsiv          : İzan'ın arşivi (FCTR + bültenlerden ayıklanan iddialar)
      teyit_ek, dogrulukpayi_ek : eğitime eklenebilecek ek veriler
    """
    import pandas as pd
    yol = {"egitim": "egitim.csv", "test": "test.csv", "fctr": "fctr_temiz.csv", "bulten": "bulten_test.csv",
           "arsiv": "arsiv.csv", "teyit_ek": "teyit_ek.csv.gz", "dogrulukpayi_ek": "dogrulukpayi_ek.csv"}[ad]
    if not os.path.exists(f"{VERI}/{yol}"):
        raise SystemExit(f"{yol} yok. Önce veri adımını çalıştırın: python kod/calistir.py veri")
    return pd.read_csv(f"{VERI}/{yol}")

def json_yaz(ad, veri):
    with open(f"{SONUC}/{ad}.json", "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2, default=float)
    print(f"Kaydedildi: cikti/sonuclar/{ad}.json")

def json_oku(ad, klasor=SONUC):
    with open(f"{klasor}/{ad}.json", encoding="utf-8") as f:
        return json.load(f)

def model_kaydet(ad, nesne):
    import joblib
    joblib.dump(nesne, f"{MODEL}/{ad}.joblib")

def model_yukle(ad):
    import joblib
    yol = f"{MODEL}/{ad}.joblib"
    if not os.path.exists(yol):
        raise SystemExit(f"{ad}.joblib yok. Önce modeller adımını çalıştırın: python kod/calistir.py modeller")
    return joblib.load(yol)

def ayarlar():
    """modeller.py'nin eğitim verisinde seçtiği eşikler ve arama ayarları."""
    return json_oku("ayarlar", MODEL)

_dil = None
def dil_modeli():
    """Çok dilli cümle modeli (MiniLM). Bir kez yüklenir, her yerde aynısı kullanılır."""
    global _dil
    if _dil is None:
        _dil = hf_model(DIL_MODELI)
    return _dil

def hf_model(ad):
    """Cümle modelini önce önbellekten açar; önbellekte yoksa bir kez indirir (sonra hep önbellekten açılır)."""
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(ad, local_files_only=True)
    except Exception:
        print("Model önbellekte yok, bir kez indiriliyor:", ad)
        return SentenceTransformer(ad)

def anlam_vektoru(metinler):
    return dil_modeli().encode(list(metinler), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

# ---------------- 5) Modeller ----------------
# Bütün metin modelleri aynı tarifle kurulur: TF-IDF (tek ve iki kelimelik kalıplar) + lojistik regresyon.
# class_weight="balanced": veri %86 "Yanlış"; bu ağırlık olmadan model her şeye "Yanlış" der.
def tfidf(n=20000, min_df=2):
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(max_features=n, ngram_range=(1, 2), min_df=min_df, sublinear_tf=True, preprocessor=tr_kucuk)

def lojistik(C=1.0):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=2000, class_weight="balanced", C=C, random_state=TOHUM)

def metin_modeli(metin, y, n=20000):
    """Metinden sınıf tahmin eden model. Kara kutu n=5000 (yalnızca iddia), karar modeli n=20000 (iddia + kanıt)."""
    v = tfidf(n); m = lojistik().fit(v.fit_transform(list(metin)), list(y))
    return {"model": m, "vek": v}

def kara_kutu(metin, y):
    return metin_modeli(metin, y, n=5000)

def olasilik(k, metin):
    """Modelin sınıf olasılıkları, SINIFLAR sırasında."""
    P = k["model"].predict_proba(k["vek"].transform(list(metin)))
    return P[:, [list(k["model"].classes_).index(s) for s in SINIFLAR]]

def tahmin(k, metin):
    return k["model"].predict(k["vek"].transform(list(metin)))

def esikli_karar(P, esik):
    """'Yanlış' olasılığı eşiği geçerse Yanlış; geçmezse diğer iki sınıftan olasılığı yüksek olan."""
    iY = SINIFLAR.index("Yanlış"); d = P.copy(); d[:, iY] = -1
    return np.where(P[:, iY] >= esik, "Yanlış", np.array(SINIFLAR)[d.argmax(1)])

def oof_olasilik(metin, y, katlar=5, n=20000):
    """
    Katlar dışı (out-of-fold) olasılıklar: eğitim verisindeki her kayıt, onu
    hiç görmemiş bir modelle puanlanır. Eşikler bu puanlarla seçilir; böylece
    test verisine hiç bakılmaz.
    """
    from sklearn.model_selection import StratifiedKFold
    metin, y = np.asarray(list(metin), dtype=object), np.asarray(list(y))
    P = np.zeros((len(y), len(SINIFLAR)))
    for tr, va in StratifiedKFold(katlar, shuffle=True, random_state=TOHUM).split(metin, y):
        P[va] = olasilik(metin_modeli(metin[tr], y[tr], n), metin[va])
    return P

def esik_sec(P, y, alarm_siniri=30):
    """Doğru iddialara yanlış alarm en fazla %30 olacak şekilde yanlış iddiaları en çok yakalayan eşik."""
    tablo = []
    for e in np.round(np.arange(0.30, 0.96, 0.01), 2):
        tablo.append({"esik": float(e), **olc(y, esikli_karar(P, e))})
    uygun = [r for r in tablo if r["yanlis_alarm"] <= alarm_siniri]
    secilen = max(uygun, key=lambda r: r["yanlis_yakalama"])["esik"] if uygun else 0.5
    return secilen, tablo

def olc(y, t):
    """Makro F1, yanlış iddiaları yakalama (%) ve doğru iddialara yanlış alarm (%)."""
    from sklearn.metrics import f1_score
    y, t = np.asarray(y), np.asarray(t)
    return {"macroF1": round(float(f1_score(y, t, average="macro")), 3),
            "yanlis_yakalama": round(100 * float(np.mean(t[y == "Yanlış"] == "Yanlış")), 1),
            "yanlis_alarm": round(100 * float(np.mean(t[y == "Doğru"] == "Yanlış")), 1) if (y == "Doğru").any() else None,
            "dogruluk": round(100 * float(np.mean(t == y)), 1)}

# ---------------- 6) Gerekçe seçici ----------------
# Kanıt metni cümlelere bölünür; her cümle için: kelimeleri, metindeki konumu, iddiaya
# benzerliği ve uzunluğu. Seçici, doğrulayıcının özetindeki "düzeltici bilgiye" en çok
# benzeyen cümleyi seçmeyi öğrenir.
OZELLIK_GRUPLARI = ["kelime", "konum", "iddia", "uzunluk"]

def cumle_tablosu(df):
    """Her kanıt metnini cümlelerine ayırır ve cümle başına puanları hesaplar (3'ten az cümleli metinler atlanır)."""
    import pandas as pd
    s = []
    for bi, r in df.reset_index(drop=True).iterrows():
        cs = cumlelere_bol(r["evidence"])
        if len(cs) < 3:
            continue
        ik = kelimeler(r["claim"]); ozet = kelimeler(r["summary"]); duz = ozet - ik   # özetteki yeni bilgi
        for j, c in enumerate(cs):
            ck = kelimeler(c)
            s.append({"belge": bi, "sira": j, "n": len(cs), "cumle": c, "iddia": r["claim"],
                      "iddia_benzerlik": f1(ck, ik), "skor_duzeltici": f1(ck, duz), "skor_ozet": f1(ck, ozet)})
    D = pd.DataFrame(s)
    D["etiket"] = (D.groupby("belge")["skor_duzeltici"].transform("max") == D["skor_duzeltici"]).astype(int)
    return D

def secici_ozellik(D, vek, fit=False, gruplar=OZELLIK_GRUPLARI):
    from scipy.sparse import hstack, csr_matrix
    parcalar, ek = [], []
    if "kelime" in gruplar:
        parcalar.append(vek.fit_transform(D["cumle"]) if fit else vek.transform(D["cumle"]))
    if "konum" in gruplar: ek += [D["sira"] / D["n"], (D["sira"] == 0).astype(float)]
    if "iddia" in gruplar: ek += [D["iddia_benzerlik"]]
    if "uzunluk" in gruplar: ek += [np.log1p(D["cumle"].str.len())]
    if ek: parcalar.append(csr_matrix(np.c_[tuple(ek)].astype(float)))
    return hstack(parcalar).tocsr()

def secici_egit(D, gruplar=OZELLIK_GRUPLARI):
    vek = tfidf(20000, min_df=3)
    m = lojistik(C=0.5).fit(secici_ozellik(D, vek, True, gruplar), D["etiket"])
    return {"secici": m, "vek": vek, "gruplar": gruplar}

def secici_puan(s, D):
    return s["secici"].predict_proba(secici_ozellik(D, s["vek"], gruplar=s.get("gruplar", OZELLIK_GRUPLARI)))[:, 1]

def gerekce_sec(s, iddia, kanit):
    """Bir iddia ve kanıt metni için: (cümleler, seçilen gerekçe cümlesinin sırası)."""
    import pandas as pd
    cs = cumlelere_bol(kanit)
    if not cs:
        return [], None
    ik = kelimeler(iddia)
    D = pd.DataFrame({"cumle": cs, "sira": range(len(cs))}); D["n"] = len(cs)
    D["iddia_benzerlik"] = [f1(kelimeler(c), ik) for c in cs]
    return cs, int(np.argmax(secici_puan(s, D)))

def gerekceli_metin(s, df):
    """Her kayıt için: iddia + seçicinin seçtiği gerekçe cümlesi (gerekçeli karar modelinin girdisi)."""
    out = []
    for _, r in df.iterrows():
        cs, g = gerekce_sec(s, r["claim"], r["evidence"]); out.append(r["claim"] + " " + (cs[g] if g is not None else ""))
    return out

def standart_xai_cumlesi(k, cumleler, karar):
    """Yaygın açıklama yöntemi: karar verilen sınıfa kelime ağırlıklarıyla en çok katkı yapan cümle."""
    c = list(k["model"].classes_).index(karar)
    return int(np.argmax(k["vek"].transform(cumleler) @ k["model"].coef_[c]))

# ---------------- 7) Kısayol (shortcut) testi ----------------
def sozluk_vek(vek):
    """Rastgele değişim için kelime havuzu: modelin bildiği, platform adı olmayan tek kelimeler."""
    return [k for k in vek.get_feature_names_out() if " " not in k and len(k) > 3 and not PLATFORM_DESEN.search(k)]

def platform_testi(tahmin_fonk, iddialar, sozluk, ekler=None):
    """
    Deney 1'in testi. Platform adı geçen her iddiada platform adı diğer 6 platformla
    değiştirilir; karşılaştırma için 6 kez de rastgele bir kelime değiştirilir.
    Her iddia için kararın değiştiği deneme oranı döner (platform, rastgele).
    Platform değişimi kararı rastgele değişimden çok daha sık değiştiriyorsa,
    model içeriğe değil platform adına bakıyordur.
    """
    pl, rs = [], []
    for i, metin in enumerate(iddialar):
        ek = (" " + str(ekler[i])) if ekler is not None else ""
        asil = tahmin_fonk([metin + ek])[0]
        bul = PLATFORM_DESEN.search(metin).group(0)
        yeni = [PLATFORM_DESEN.sub(p, metin) + ek for p in PLATFORMLAR if p.lower() != bul.lower()]
        pl.append(np.mean(tahmin_fonk(yeni) != asil))
        kel = [k for k in re.findall(r"\w+", metin) if len(k) > 3 and not PLATFORM_DESEN.search(k)]
        yeni = [re.sub(r"\b" + re.escape(random.choice(kel)) + r"\b", random.choice(sozluk), metin, count=1) + ek for _ in range(6)]
        rs.append(np.mean(tahmin_fonk(yeni) != asil))
    return np.array(pl), np.array(rs)

# ---------------- 8) Arşiv araması ----------------
def arama_puanlari(sorgular, arsiv_iddialari, arsiv_vek):
    """Anlam benzerliği (MiniLM) ve karakter parçası benzerliği; karma puan bu ikisinin ağırlıklı toplamıdır."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    normal = [arama_metni(s) for s in sorgular]
    B_anlam = anlam_vektoru(normal) @ arsiv_vek.T
    kv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
    A = kv.fit_transform([arama_metni(s) for s in arsiv_iddialari])
    B_kar = (kv.transform(normal) @ A.T).toarray()
    return B_anlam, B_kar

def arsiv_sorgulari(fctr):
    """
    Arşiv aramasını sınamak için sorgular: doğrulayıcı özetinin ilk cümlesi
    (iddiayla aynı kelimeleri taşımayanlar). Hedef, FCTR'nin arşivdeki aynı satırıdır.
    """
    sor, hed = [], []
    for i, r in fctr.reset_index(drop=True).iterrows():
        ilk = re.split(r"(?<=[.!?])\s*(?=[A-ZÇĞİÖŞÜ“\"])", str(r["summary"]))[0].strip()
        if len(ilk) < 25 or f1(kelimeler(ilk), kelimeler(r["claim"])) > 0.8:
            continue
        sor.append(ilk); hed.append(i)
    return sor, np.array(hed)

def arama_olc(B, kopya, maske, esik=None):
    """İlk sırada doğru iddia (%), ilk beşte (%) ve eşik verilirse doğru/yanlış kabul oranları."""
    Bm, km = B[maske], kopya[maske]
    en = Bm.argmax(1); dogru = km[np.arange(len(en)), en]
    sira = (Bm > np.where(km, Bm, -1).max(1, keepdims=True)).sum(1)
    B2 = Bm.copy(); B2[km] = -1; baska = B2.max(1); skor = Bm.max(1)
    s = {"ilk1": float(dogru.mean()), "ilk5": float((sira < 5).mean())}
    if esik is not None:
        s["dogru_kabul"] = float(np.mean(dogru & (skor >= esik))); s["yanlis_kabul"] = float(np.mean(baska >= esik))
    return s

# ---------------- 9) İstatistik ----------------
_rng = np.random.default_rng(TOHUM)

def guven_araligi(x, fonk=np.mean, n=2000, rng=None):
    """Önyükleme (bootstrap) ile %95 güven aralığı."""
    rng = rng or _rng; x = np.asarray(x)
    b = [fonk(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]

def eslestirilmis(a, b, rng=None):
    """Aynı kayıtlarda iki yöntemin farkı: ortalama fark, %95 GA, Cohen dz, sıra-çift-serili r, Wilcoxon p."""
    from scipy.stats import wilcoxon, rankdata
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[d != 0]; r_ = rankdata(np.abs(nz))
    return {"fark": round(float(d.mean()), 3), "fark_ga95": [round(x, 3) for x in guven_araligi(d, rng=rng)],
            "cohen_dz": round(float(d.mean() / d.std(ddof=1)), 2) if d.std(ddof=1) > 0 else 0.0,
            "r_rank_biserial": round(float((r_[nz > 0].sum() - r_[nz < 0].sum()) / r_.sum()), 2) if len(nz) else 0.0,
            "p_wilcoxon": float(wilcoxon(a, b).pvalue) if len(nz) else 1.0}

def cohen_h(p1, p2):
    return round(float(abs(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))), 2)

# ---------------- 10) Şekil biçimi ----------------
VURGU, GRI, KOYU, YAZI, TURUNCU = "#257de0", "#80868b", "#1f3a5f", "#333333", "#f47230"
SINIF_RENK = {"Yanlış": "#257de0", "Belirsiz/Karışık": "#f47230", "Doğru": "#00b894"}

def sekil_hazirla():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": YAZI, "xtick.color": YAZI, "ytick.color": YAZI,
                         "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.titlecolor": YAZI})
    return plt

def virgul(bicim="{:g}"):
    """Eksen sayılarında ondalık virgül (Türkçe yazım)."""
    import matplotlib.ticker as tk
    return tk.FuncFormatter(lambda x, _: bicim.format(x).replace(".", ","))

def cubuk_yazisi(ax, cubuklar, bicim="{:.1f}", ust=None):
    for i, r in enumerate(cubuklar):
        v = r.get_height(); y = v + (ust[i] if ust is not None else 0)
        ax.text(r.get_x() + r.get_width() / 2, y, bicim.format(v).replace(".", ","), ha="center", va="bottom", fontsize=8.5, color=YAZI)

def sekil_kaydet(fig, ad):
    import matplotlib.pyplot as plt
    fig.tight_layout(); fig.savefig(f"{SEKIL}/{ad}.png", dpi=300, facecolor="white", bbox_inches="tight"); plt.close(fig)
    print(f"Şekil: cikti/sekiller/{ad}.png")
