"""
izan_cekirdek.py  —  İZAN'IN BEYNİ
==================================

AMAÇ (bu dosya ne işe yarar?)
  İzan uygulamasının çekirdeği: arşivde arama, gerekçe cümlesi seçme, karar
  verme (eşikli), karar–gerekçe tutarlılık denetimi ve sonucu ekranda
  gösterecek HTML'i üretme. Görsel kontrol de buradadır.

BASİTÇE ANLATIRSAK
  Kullanıcı bir iddia yazınca İzan önce "Bunu daha önce doğrulayan biri var
  mı?" diye arşive bakar. Varsa doğrulayıcıların kararını ve nedenini
  gösterir. Yoksa ve kullanıcı bir haber metni verdiyse kendisi karar verir,
  gerekçesini işaretler ve gerekçesiyle çelişirse uyarır.

NE GİRER? (girdi)
  - cikti/arsiv.csv, arsiv_vektorleri.npy, karar_modeli.joblib, gerekce_secici.joblib, gerekceli_karar_modeli.joblib, esik_analizi.json
  - Kullanıcının iddiası ve isteğe bağlı haber metni

NE ÇIKAR? (çıktı)
  - Sonuç sözlüğü ve ekranda gösterilecek HTML (dosya üretmez)

NASIL ÇALIŞTIRILIR?
  Tek başına çalıştırılmaz; izan_uygulama.py ve analiz dosyaları kullanır.

AYRINTILAR
  Kullanici bir iddia yazar. Izan:
   1) Arsivde (daha once dogrulanmis iddialar) en benzer iddiayi bulur.
   2) Iddiayi o iddianin kanit metniyle birlikte okuyup karar verir
      (Dogru / Yanlis / Belirsiz-Karisik).
   3) Kanit metninden kararin gerekcesi olan cumleyi secer (uzmanlardan
      ogrenilmis gerekce secici) ve isaretler.
  Arsivde benzer iddia yoksa tahmin UYDURMAZ, bunu soyler.
  Kullanici kendi buldugu bir haber metnini de verebilir; o zaman arsiv
  yerine o metin kanit olarak kullanilir.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1, arama_metni
import re, html
import numpy as np, pandas as pd, joblib
from scipy.sparse import hstack, csr_matrix

# Karma arama ayarlari. Degerler 14_arsiv_degerlendirme.py ile sorgularin AYAR yarisinda
# secildi (sonuclar diger yarida raporlandi). Dosya varsa oradan okunur.
KARMA_AGIRLIK, BENZERLIK_ESIGI = 0.7, 0.5

# =====================================================================
# İZAN SINIFI: arşiv araması, gerekçe seçimi, karar ve tutarlılık denetimi
# =====================================================================
class Izan:
    def __init__(self, cikti_klasoru):
        from sentence_transformers import SentenceTransformer
        self.arsiv = pd.read_csv(f"{cikti_klasoru}/arsiv.csv")
        self.arsiv_vek = np.load(f"{cikti_klasoru}/arsiv_vektorleri.npy")
        self.dil_modeli = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        # Karakter parcasi aramasi: 3-5 harflik parcalar, Turkcenin ekli yapisina ve ozel isimlere uygun
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.karakter_vek = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        self.arsiv_kar = self.karakter_vek.fit_transform(self.arsiv["claim"].map(arama_metni))
        self.agirlik, self.esik = KARMA_AGIRLIK, BENZERLIK_ESIGI
        ayar = f"{cikti_klasoru}/arsiv_degerlendirme.json"
        if os.path.exists(ayar):
            import json
            a = json.load(open(ayar)); self.agirlik, self.esik = a["secilen_agirlik"], a["secilen_esik"]
        k = joblib.load(f"{cikti_klasoru}/karar_modeli.joblib"); self.karar, self.karar_vek = k["model"], k["vek"]
        # Yanlis alarmi azaltan karar esigi (24_esik_analizi.py) ve karar-gerekce tutarlilik denetimi icin
        # yalnizca gerekce cumlesine bakan ikinci model (17_once_gerekce_sonra_karar.py)
        self.karar_esigi, self.gerekce_modeli = None, None
        if os.path.exists(f"{cikti_klasoru}/esik_analizi.json"):
            self.karar_esigi = json.load(open(f"{cikti_klasoru}/esik_analizi.json"))["esik_alarm_en_fazla_30"]["esik"]
        self.guven_esigi = None   # 25_tutarlilik_denetimi.py eğitim verisinde seçer
        if os.path.exists(f"{cikti_klasoru}/tutarlilik_denetimi.json"):
            self.guven_esigi = json.load(open(f"{cikti_klasoru}/tutarlilik_denetimi.json")).get("guven_esigi")
        if os.path.exists(f"{cikti_klasoru}/gerekceli_karar_modeli.joblib"):
            self.gerekce_modeli = joblib.load(f"{cikti_klasoru}/gerekceli_karar_modeli.joblib")
        s = joblib.load(f"{cikti_klasoru}/gerekce_secici.joblib"); self.secici, self.secici_vek = s["secici"], s["vek"]

    # 1) ARŞİVDE ARA: iddiaya en çok benzeyen doğrulanmış iddiayı bul.
    def arsivde_ara(self, iddia):
        """
        Iddianin anlam vektorunu arsivdeki butun iddialarla karsilastirir (kosinus benzerligi).
        Sosyal medya gonderileri genelde birden fazla cumledir ("Hatay'da baraj patladi!
        Herkes yuksek yerlere ciksin. Lutfen paylasin."). Fazladan cumleler anlam
        vektorunu "sulandirir". Bu yuzden metnin tamamini VE her cumlesini ayri ayri
        arariz; en iyi eslesmeyi kullaniriz. Hangi cumlenin eslestigini de dondururuz.
        """
        adaylar = [iddia] + [c.strip() for c in re.split(r"(?<=[.!?])\s+", iddia) if len(c.strip()) >= 10]
        adaylar = list(dict.fromkeys(adaylar))          # tekrarlari at, sirayi koru
        normal = [arama_metni(a) for a in adaylar]
        B_anlam = self.dil_modeli.encode(normal, normalize_embeddings=True) @ self.arsiv_vek.T
        B_kar = (self.karakter_vek.transform(normal) @ self.arsiv_kar.T).toarray()
        B = (1 - self.agirlik) * B_anlam + self.agirlik * B_kar     # KARMA ARAMA
        en = B.max(0)                                     # her arsiv iddiasi icin en iyi cumlenin puani
        sirali = np.argsort(-en)[:4]
        self.son_alternatifler = [(int(j), float(en[j])) for j in sirali[1:]]   # "diger olasi eslesmeler"
        a, i = np.unravel_index(int(np.argmax(B)), B.shape)
        return int(i), float(B[a, i]), adaylar[a]

    # 2) GEREKÇE SEÇ: kanıt metnindeki cümlelerden doğrulayıcı tarzı gerekçeyi seç.
    def gerekce_sec(self, iddia, kanit):
        cs = cumlelere_bol(kanit)
        if not cs: return [], None
        ik = kelimeler(iddia)
        D = pd.DataFrame({"cumle": cs, "sira": range(len(cs))}); D["n"] = len(cs)
        D["iddia_benzerlik"] = [f1(kelimeler(c), ik) for c in cs]
        X = self.secici_vek.transform(D["cumle"])
        ek = np.c_[D["sira"] / D["n"], (D["sira"] == 0), D["iddia_benzerlik"], np.log1p(D["cumle"].str.len())]
        p = self.secici.predict_proba(hstack([X, csr_matrix(ek.astype(float))]).tocsr())[:, 1]
        return cs, int(np.argmax(p))

    # 3) KARAR VER: kullanıcı kendi metnini verdiyse kararı İzan modeli verir.
    def model_karari(self, iddia, kanit):
        """Karar modeli: 'Yanlis' demek icin esik kadar guven ister (yanlis alarmi azaltir)."""
        olas = self.karar.predict_proba(self.karar_vek.transform([iddia + " " + kanit]))[0]
        S = list(self.karar.classes_); iY = S.index("Yanlış")
        if self.karar_esigi is not None and olas[iY] < self.karar_esigi:
            d = olas.copy(); d[iY] = -1; k = S[int(np.argmax(d))]
        else:
            k = S[int(np.argmax(olas))] if self.karar_esigi is None else "Yanlış"
        return k, round(float(olas[S.index(k)]), 2)

    # 4) TUTARLILIK DENETİMİ: karar, gösterilen gerekçeyle uyuşuyor mu?
    def tutarlilik(self, iddia, gerekce, karar, guven=None):
        """
        İzan ne zaman uyarmalı? İki işaret birlikte kullanılır:
          (1) güven düşük mü? (eşik eğitim verisinde seçildi)
          (2) gösterilen gerekçe kararı destekliyor mu? (yalnızca iddia + gerekçe cümlesine bakan ikinci model)
        Biri bile olumsuzsa kullanıcı uyarılır ve nedeni söylenir.
        """
        if self.gerekce_modeli is None or not gerekce: return None
        g = self.gerekce_modeli["model"].predict(self.gerekce_modeli["vek"].transform([iddia + " " + gerekce]))[0]
        nedenler = []
        if guven is not None and self.guven_esigi is not None and guven < self.guven_esigi:
            nedenler.append("modelin bu karara güveni düşük")
        if g != karar:
            nedenler.append("işaretlediği gerekçe cümlesi bu kararı desteklemiyor")
        return {"tutarli": not nedenler, "gerekce_karari": g, "nedenler": nedenler}

    # 5) HEPSİNİ BİRLEŞTİR: kullanıcının iddiası için tam sonucu üret.
    def kontrol_et(self, iddia, kullanici_metni=None, web=False):
        """
        Iki calisma bicimi:
          - Arsiv modu: arsivde anlamca benzer dogrulanmis iddia bulunursa, karar
            DOGRULAYICILARIN kararidir; Izan gerekce cumlesini isaretler ve
            eslesen iddiayi gosterip kullaniciya "ayni iddia mi?" diye sordurur.
          - Metin modu: kullanici kendi haber metnini verirse, karari Izan'in
            karar modeli verir (guven yuzdesiyle).
        """
        sonuc = {"iddia": iddia}
        if kullanici_metni and len(kullanici_metni.strip()) > 50:
            kanit = kullanici_metni
            k_, gv = self.model_karari(iddia, kanit)
            sonuc.update(kaynak="kullanici_metni", karar=k_, guven=gv, karar_turu="model")
        else:
            i, b, eslesen_cumle = self.arsivde_ara(iddia)
            sonuc["benzerlik"], sonuc["eslesen_cumle"] = round(b, 2), eslesen_cumle
            if b < self.esik:
                if web:   # Arsivde yok: internette kanit ara (deneysel, internet gerekir)
                    from izan_web import web_kanit_ara
                    kaynaklar = web_kanit_ara(iddia)
                    if kaynaklar:
                        en = kaynaklar[0]
                        k_, gv = self.model_karari(iddia, en["metin"])
                        cs, g = self.gerekce_sec(iddia, en["metin"])
                        c_ = list(self.karar.classes_).index(k_); model_c = int(np.argmax(self.karar_vek.transform(cs) @ self.karar.coef_[c_])) if cs else None
                        sonuc["denetim"] = self.tutarlilik(iddia, cs[g] if g is not None else None, k_, gv)
                        sonuc.update(kaynak="web", karar=k_, guven=gv,
                                     karar_turu="model", web_url=en["url"], web_baslik=en["baslik"], web_tur=en["tur"],
                                     diger_kaynaklar=[(k["baslik"], k["url"], k["tur"]) for k in kaynaklar[1:]],
                                     cumleler=cs, gerekce_indeksi=g, gerekce=cs[g] if g is not None else None, model_cumlesi=model_c)
                        return sonuc
                sonuc["karar"] = None
                sonuc["mesaj"] = ("Arşivde bu iddiaya benzeyen doğrulanmış bir iddia bulunamadı"
                                  + (" ve internette uygun bir kaynak bulunamadı" if web else "")
                                  + ". Bir haber metni eklerseniz onu kanıt olarak kullanabilirim.")
                return sonuc
            r = self.arsiv.iloc[i]
            kanit = str(r["evidence"])
            sonuc["alternatifler"] = [(self.arsiv.iloc[j]["claim"], self.arsiv.iloc[j]["etiket"], round(p, 2))
                                      for j, p in self.son_alternatifler if p >= self.esik]
            sonuc.update(kaynak="arsiv", karar=r["etiket"], karar_turu="dogrulayici",
                         eslesen_iddia=r["claim"], eslesen_tarih=r["tarih"], arsiv_kaynagi=r["kaynak"])
        cs, g = self.gerekce_sec(iddia, kanit)
        sonuc["cumleler"], sonuc["gerekce_indeksi"] = cs, g
        if sonuc.get("karar_turu") == "model" and cs:
            # Modelin kararinda en etkili cumle (kelime agirliklarina gore). Sari gerekce "uzman gibi
            # gerekce"dir; mavi alt cizgi ise "modelin gercekten dayandigi cumle"dir. Ikisi farkli olabilir.
            c = list(self.karar.classes_).index(sonuc["karar"])
            sonuc["model_cumlesi"] = int(np.argmax(self.karar_vek.transform(cs) @ self.karar.coef_[c]))
            sonuc["denetim"] = self.tutarlilik(iddia, cs[g] if g is not None else None, sonuc["karar"], sonuc.get("guven"))
        sonuc["gerekce"] = cs[g] if g is not None else None
        return sonuc

# =====================================================================
# SONUCU EKRANDA GÖSTER: renkli etiket, sarı gerekçe, mavi alt çizgi, uyarılar
# =====================================================================
def html_olustur(s):
    """Sonucu ekranda gosterilecek HTML'e cevirir (gerekce cumlesi sari isaretli)."""
    e = html.escape
    if s.get("karar") is None:
        return f"<div style='font-family:sans-serif;padding:12px'><b>Sonuç yok.</b> {e(s.get('mesaj',''))}</div>"
    renk = {"Yanlış": ("#FCEBEB", "#791F1F"), "Doğru": ("#EAF3DE", "#27500A"), "Belirsiz/Karışık": ("#FAEEDA", "#633806")}[s["karar"]]
    if s["karar_turu"] == "dogrulayici":
        ust = (f"<p style='font-size:14px'>Arşivde benzer bir iddia bulundu: <b>“{e(s['eslesen_iddia'])}”</b> "
               f"<span style='color:#555;font-size:13px'>({e(str(s['arsiv_kaynagi']))}, {e(str(s['eslesen_tarih']))})</span></p>"
               f"<p style='font-size:13px;color:#555'>Lütfen kontrol edin: bu, sizin gördüğünüz iddiayla aynı mı? Değilse aşağıdaki karar sizin iddianız için geçerli değildir.</p>")
        etiket = {"Yanlış": "Doğrulayıcılar: YANLIŞ", "Doğru": "Doğrulayıcılar: DOĞRU", "Belirsiz/Karışık": "Doğrulayıcılar: KISMEN DOĞRU / BELİRSİZ"}[s["karar"]]
        guven = ""
        if s.get("alternatifler"):
            ust += ("<p style='font-size:13px;color:#555'>Aynı iddia değilse, diğer olası eşleşmeler: "
                    + "; ".join(f"“{e(a)}” ({e(k)})" for a, k, _ in s["alternatifler"]) + "</p>")
    elif s.get("kaynak") == "web":
        uyari = ("" if s["web_tur"] != "Doğrulanmamış kaynak" else
                 "<p style='font-size:13px;color:#791F1F'><b>Dikkat:</b> Bu kaynak güvenilir kaynak listemizde değil. Kararı başka bir kaynaktan da kontrol edin.</p>")
        diger = "".join(f"<li><a href='{e(u)}' target='_blank'>{e(b_)}</a> ({e(t)})</li>" for b_, u, t in s.get("diger_kaynaklar", []))
        ust = (f"<p style='font-size:13px;color:#555'>Arşivde yoktu; İzan internette kanıt aradı (deneysel). "
               f"Kaynak: <a href='{e(s['web_url'])}' target='_blank'>{e(s['web_baslik'])}</a> — <b>{e(s['web_tur'])}</b></p>{uyari}"
               + (f"<p style='font-size:13px;color:#555'>Diğer kaynaklar:</p><ul style='font-size:13px'>{diger}</ul>" if diger else ""))
        etiket = {"Yanlış": "İzan: büyük olasılıkla YANLIŞ", "Doğru": "İzan: büyük olasılıkla DOĞRU", "Belirsiz/Karışık": "İzan: BELİRSİZ / KARIŞIK"}[s["karar"]]
        guven = f"<span style='color:#555;font-size:13px;margin-left:8px'>model güveni: %{int(round(100*s['guven']))}</span>"
    else:
        ust = "<p style='font-size:13px;color:#555'>Kanıt: sizin verdiğiniz metin. Karar İzan'ın modeline aittir.</p>"
        etiket = {"Yanlış": "İzan: büyük olasılıkla YANLIŞ", "Doğru": "İzan: büyük olasılıkla DOĞRU", "Belirsiz/Karışık": "İzan: BELİRSİZ / KARIŞIK"}[s["karar"]]
        guven = f"<span style='color:#555;font-size:13px;margin-left:8px'>model güveni: %{int(round(100*s['guven']))}</span>"
    d = s.get("denetim")
    uyari = ("<p style='background:#FDECDF;border-left:4px solid #f47230;padding:8px 10px;font-size:13px'><b>İzan bu karardan emin değil:</b> "
             + e("; ".join(d.get("nedenler", []))) + ". Bu kararı kesin bilgi gibi paylaşmayın; iddiayı teyit.org, "
             "dogrulukpayi.com, malumatfurus.org gibi doğrulama sitelerinde ya da resmî kurumların açıklamalarında arayın.</p>"
             if d and not d["tutarli"] else
             ("<p style='font-size:13px;color:#1F5E2E'>✓ Model bu karardan yeterince emin ve işaretlediği gerekçe kararı destekliyor. "
              "Yine de bu bir doğrulayıcı kararı değil, bir tahmindir.</p>" if d else ""))
    parca = []
    for i, c in enumerate(s["cumleler"][:12]):
        t = e(c)
        if i == s.get("model_cumlesi"):
            t = f"<span style='border-bottom:3px solid #257de0'>{t}</span>"
        if i == s["gerekce_indeksi"]:
            t = f"<mark style='background:#FAC775;padding:1px 2px'>{t}</mark>"
        parca.append(t)
    return f"""<div style='font-family:sans-serif;max-width:720px;border:1px solid #ddd;border-radius:12px;padding:16px'>
<div><span style='background:{renk[0]};color:{renk[1]};padding:4px 10px;border-radius:8px;font-weight:600'>{etiket}</span>{guven}</div>
<p style='font-size:14px'><b>Sizin iddianız:</b> {e(s['iddia'])}</p>{ust}
{uyari}<p style='font-size:14px;line-height:1.7'><b>Kanıt:</b> {' '.join(parca)}</p>
<p style='color:#555;font-size:13px'><mark style='background:#FAC775'>Sarı</mark>: uzman doğrulayıcılardan öğrenilen gerekçe cümlesi.""" + (
    """ <span style='border-bottom:3px solid #257de0'>Mavi alt çizgi</span>: modelin kararında en etkili cümle (ikisi farklı olabilir)."""
    if s.get("model_cumlesi") is not None else "") + """ Kararı körü körüne kabul etmeyin; gerekçeyi okuyun.</p></div>"""


# =====================================================================
# GÖRSEL KONTROL: görsel daha önce çürütülmüş mü, iddiayla uyuşuyor mu?
# =====================================================================
class IzanGorsel:
    """
    IZAN'IN GORSEL KONTROLU (Deney 5 ve 6'nin urune donusmus hali)
      1) Daha once curutulmus mu? Gorselin CLIP parmak izi, dogrulayicilarin
         curuttugu gorsellerin arsiviyle karsilastirilir.
      2) Iddiayla uyusuyor mu? Cok dilli CLIP, Turkce iddiayi ve gorseli ayni
         anlam uzayina yerlestirir; uyum puani dusukse kullanici uyarilir.
    Esik degerleri 15_gorsel_arsiv.py'nin Colab'da gercek verilerle sectigi
    degerlerdir. Bu dosyalar yoksa gorsel kontrol yapilmaz (ayarlanmamis bir
    esikle kullaniciya yanlis bilgi vermemek icin).
    """
    def __init__(self, cikti_klasoru):
        import json
        self.hazir = all(os.path.exists(f"{cikti_klasoru}/{d}") for d in ["gorsel_arsiv.csv", "gorsel_vektorleri.npy", "deney5_gorsel_sonuc.json"])
        if not self.hazir:
            return
        from sentence_transformers import SentenceTransformer
        self.arsiv = pd.read_csv(f"{cikti_klasoru}/gorsel_arsiv.csv")
        self.V = np.load(f"{cikti_klasoru}/gorsel_vektorleri.npy")
        ayar = json.load(open(f"{cikti_klasoru}/deney5_gorsel_sonuc.json"))
        self.esik_eslesme = ayar["secilen_clip_esigi"]
        self.esik_uyum = ayar.get("deney6_uyum", {}).get("zor_benzer_konu", {}).get("esik")
        self.gorsel_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32")
        self.metin_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1")

    def kontrol(self, yol, iddia=None):
        if not self.hazir:
            return {"hazir": False}
        from PIL import Image
        v = self.gorsel_model.encode([Image.open(yol).convert("RGB")], normalize_embeddings=True)[0]
        b = self.V @ v; i = int(np.argmax(b))
        sonuc = {"hazir": True, "eslesme_puani": round(float(b[i]), 3)}
        if b[i] >= self.esik_eslesme:
            r = self.arsiv.iloc[i]
            sonuc.update(onceden_curutulmus=True, iddia=r["iddia"], etiket=r["etiket"], makale_url=r["makale_url"])
        if iddia and self.esik_uyum is not None:
            t = self.metin_model.encode([arama_metni(iddia)], normalize_embeddings=True)[0]
            u = float(v @ t)
            sonuc.update(uyum_puani=round(u, 3), uyumsuz=u < self.esik_uyum)
        return sonuc


# Görsel kontrol sonucunu ekranda gösterilecek metne çevirir.
def gorsel_html(s, ad="Görsel"):
    e = html.escape
    if not s.get("hazir"):
        return ""
    parca = []
    if s.get("onceden_curutulmus"):
        renk = "#791F1F" if s["etiket"] == "Yanlış" else "#633806"
        parca.append(f"<p style='font-size:14px;color:{renk}'><b>{e(ad)} daha önce doğrulayıcıların incelediği bir iddiada kullanılmış:</b> "
                     f"“{e(s['iddia'])}” — doğrulayıcılar: <b>{e(s['etiket'])}</b> "
                     f"(<a href='{e(s['makale_url'])}' target='_blank'>doğrulama makalesi</a>)</p>")
    if s.get("uyumsuz"):
        parca.append(f"<p style='font-size:14px;color:#633806'><b>{e(ad)} iddiada anlatılanla uyuşmuyor olabilir.</b> "
                     "Başka bir olaya ait olabilir; tersine görsel aramayla ilk yayımlandığı yeri kontrol edin.</p>")
    return "".join(parca)
