"""
16_saglamlik_kontrolleri.py  —  SAĞLAMLIK KONTROLLERİ
=====================================================

AMAÇ (bu dosya ne işe yarar?)
  (S1) Dış testte eğitimdekine benzeyen kayıtları çıkarır (sızıntı
  kontrolü); (S2) hüküm ifadelerini silip ezberi sınar; (S3) gerekçe cümlesi
  çıkarılınca modelin güveninin ne kadar düştüğünü ölçer.

BASİTÇE ANLATIRSAK
  Sonucumuz şans eseri ya da hileli olabilir mi? Bu dosya "Ya model cevabı
  önceden gördüyse?" ve "Ya sadece 'asılsız' kelimesini ezberlediyse?"
  sorularını tek tek sınar.

NE GİRER? (girdi)
  - veri/fctr.csv
  - veri/egitim.csv
  - veri/test.csv
  - cikti/karar_modeli.joblib
  - İnternet: resmî bültenler

NE ÇIKAR? (çıktı)
  - cikti/saglamlik_kontrolleri.json

NASIL ÇALIŞTIRILIR?
  python kod/16_saglamlik_kontrolleri.py   (Colab defteri, adım 9b)

AYRINTILAR
  S1) "%94 sonucunda veri sizintisi var mi?" Ayni iddia hem egitim verisinde
      (FCTR) hem de resmi bultenlerde bulunabilir. Bultenlerden, egitimdeki bir
      iddiaya anlamca cok benzeyen (kosinus >= 0,80) kayitlari cikarip dis testi
      yeniden yapariz.
  S2) "Model kaniti mi okuyor, yoksa 'dogru degildir' gibi hukum kaliplarini mi?"
      Kanit metinlerinden hukum ifadelerini silip (yanlis, dogru degil, asilsiz,
      gercegi yansitmamaktadir, manipulasyon...) modeli yeniden test ederiz.
  S3) "Gerekce cumlesi gercekten karari tasiyor mu?" (kapsayicilik testi, ERASER)
      Secilen gerekce cumlesini kanittan CIKARIRIZ ve modelin tahmin ettigi
      sinifa verdigi olasiligin ne kadar dustugune bakariz. Buyuk dusus = cumle
      karar icin onemli. Karsilastirma: standart XAI cumlesi, Izan cumlesi,
      rastgele cumle.
"""
import sys, os, re, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
from huggingface_hub import hf_hub_download
from ortak import tr_kucuk, cumlelere_bol, arama_metni

random.seed(42); C = f"{KOK}/cikti"; sonuc = {}
f = pd.read_csv(f"{KOK}/veri/fctr.csv", sep="\t")
harita = {"yanlış": "Yanlış", "çoğunlukla yanlış": "Yanlış", "doğru": "Doğru", "çoğunlukla doğru": "Doğru"}
f["kategori"] = f["label"].map(harita).fillna("Belirsiz/Karışık")
dmm = pd.read_parquet(hf_hub_download("iletisim/dezenformasyon-bultenleri", "data/train-00000-of-00001.parquet", repo_type="dataset"))
dmm = dmm[dmm["claim"].str.len().between(40, 800)].reset_index(drop=True)      # Deney 3 ile ayni dis test kumesi

# Aynı ayarlarda model kuran yardımcı.
def kur(metin, y):
    v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=tr_kucuk)
    return v, LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(v.fit_transform(metin), y)
v_k, m_k = kur(f["claim"] + " " + f["evidence"].astype(str), f["kategori"])     # Izan karar modeli (tum FCTR)
v_i, m_i = kur(f["claim"], f["kategori"])                                        # kara kutu (sadece iddia)
yakala = lambda v, m, X: round(100 * float(np.mean(m.predict(v.transform(X)) == "Yanlış")), 1)

# ---------------- S1: kopyalari cikar ----------------
dil = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
Vf = dil.encode(f["claim"].map(arama_metni).tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
Vd = dil.encode(dmm["claim"].map(arama_metni).tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
en_yakin = (Vd @ Vf.T).max(1)
temiz = en_yakin < 0.80
sonuc["S1_sizinti"] = {"dis_test_n": len(dmm), "egitimdekine_benzeyen_kayit": int((~temiz).sum()), "temiz_n": int(temiz.sum()),
    "izan_tum": yakala(v_k, m_k, dmm["claim"] + " " + dmm["fact_check"]), "izan_temiz": yakala(v_k, m_k, (dmm["claim"] + " " + dmm["fact_check"])[temiz]),
    "kara_kutu_tum": yakala(v_i, m_i, dmm["claim"]), "kara_kutu_temiz": yakala(v_i, m_i, dmm["claim"][temiz])}
print("S1", sonuc["S1_sizinti"])

# ---------------- S2: hukum kaliplarini sil ----------------
HUKUM = re.compile(r"\b(doğru değil\w*|doğruyu yansıtma\w*|gerçeği yansıtma\w*|gerçek dışı\w*|asılsız\w*|yalan\w*|yanlış\w*|"
                   r"manipülasyon\w*|dezenformasyon\w*|uydurma\w*|sahte\w*|çarpıtı\w*|aslı yok\w*|doğrudur|doğru\w*|"
                   r"iddia edildiği gibi değil\w*|bulunmamaktadır|söz konusu değil\w*|değildir)\b", re.IGNORECASE)
sil = lambda s: HUKUM.sub(" ", str(s))
test = pd.read_csv(f"{KOK}/veri/test.csv"); egitim = pd.read_csv(f"{KOK}/veri/egitim.csv")
v_t, m_t = kur(egitim["claim"] + " " + egitim["evidence"].astype(str), egitim["kategori"])
v_ts, m_ts = kur((egitim["claim"] + " " + egitim["evidence"].astype(str)).map(sil), egitim["kategori"])   # hukumsuz egitilen model
sonuc["S2_hukum_kaliplari"] = {
    "fctr_test_macroF1_normal": round(f1_score(test["kategori"], m_t.predict(v_t.transform(test["claim"] + " " + test["evidence"].astype(str))), average="macro"), 3),
    "fctr_test_macroF1_hukumsuz_egitim_ve_test": round(f1_score(test["kategori"], m_ts.predict(v_ts.transform((test["claim"] + " " + test["evidence"].astype(str)).map(sil))), average="macro"), 3),
    "bulten_yakalama_normal": sonuc["S1_sizinti"]["izan_tum"],
    "bulten_yakalama_hukumsuz": yakala(*kur((f["claim"] + " " + f["evidence"].astype(str)).map(sil), f["kategori"]), (dmm["claim"] + " " + dmm["fact_check"]).map(sil)),
    "kara_kutu_bulten": sonuc["S1_sizinti"]["kara_kutu_tum"]}
print("S2", sonuc["S2_hukum_kaliplari"])

# ---------------- S3: kapsayicilik (gerekce cumlesini cikar) ----------------
from izan_cekirdek import Izan
iz = Izan(C); k = joblib.load(f"{C}/karar_modeli.joblib"); km, kv = k["model"], k["vek"]
dus = {"izan": [], "standart_xai": [], "rastgele": []}
for _, r in test.iterrows():
    cs = cumlelere_bol(r["evidence"])
    if len(cs) < 3: continue
    tam = r["claim"] + " " + " ".join(cs)
    p_tam = km.predict_proba(kv.transform([tam]))[0]; c = int(np.argmax(p_tam))
    std = int(np.argmax(kv.transform(cs) @ km.coef_[c])); _, izn = iz.gerekce_sec(r["claim"], r["evidence"])
    rs = random.randrange(len(cs))
    for ad, j in [("izan", izn), ("standart_xai", std), ("rastgele", rs)]:
        eksik = r["claim"] + " " + " ".join(x for t, x in enumerate(cs) if t != j)
        dus[ad].append(p_tam[c] - km.predict_proba(kv.transform([eksik]))[0][c])
dus = {a: np.array(b) for a, b in dus.items()}
sonuc["S3_kapsayicilik"] = {"n": len(dus["izan"]), **{f"{a}_ortalama_olasilik_dususu": round(float(b.mean()), 4) for a, b in dus.items()},
    "p_izan_vs_rastgele": float(wilcoxon(dus["izan"], dus["rastgele"]).pvalue),
    "p_standart_vs_izan": float(wilcoxon(dus["standart_xai"], dus["izan"]).pvalue)}
print("S3", sonuc["S3_kapsayicilik"])
json.dump(sonuc, open(f"{C}/saglamlik_kontrolleri.json", "w"), ensure_ascii=False, indent=2)
