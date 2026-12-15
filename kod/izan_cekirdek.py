"""
izan_cekirdek.py — İZAN'IN BEYNİ
================================

AMAÇ
  Uygulamanın arkasındaki bütün işi yapar: iddiayı arşivde arar, kanıttan
  gerekçe cümlesini seçer, gerekirse karar verir, kararın güvenilir olup
  olmadığını denetler ve sonucu ekranda gösterilecek biçime çevirir.

BASİTÇE ANLATIRSAK
  Uygulamanın vitrini izan_uygulama.py'dir; bu dosya ise mutfağıdır.

NE GİRER?
  veri/arsiv.csv, veri/arsiv_vektorleri.npy, cikti/modeller/ (karar, gerekce_secici,
  gerekceli_karar, ayarlar.json); varsa görsel arşiv (veri/gorsel/)

NE ÇIKAR?
  Hiçbir dosya üretmez; Izan sınıfını ve ekran (HTML) fonksiyonlarını verir.

İKİ ÇALIŞMA BİÇİMİ
  - Arşiv modu: arşivde benzer doğrulanmış iddia bulunursa karar
    DOĞRULAYICILARINDIR; İzan gerekçe cümlesini işaretler ve "aynı iddia mı?" diye sorar.
  - Metin modu: kullanıcı kendi haber metnini verirse kararı İzan'ın karar
    modeli verir; güveni düşükse ya da gerekçe kararı desteklemiyorsa kullanıcıyı uyarır.
"""
import os, re, html, json
import numpy as np, pandas as pd
from ortak import (VERI, SONUC, SINIFLAR, model_yukle, ayarlar, dil_modeli, arama_metni, gerekce_sec,
                   standart_xai_cumlesi, esikli_karar, olasilik)

class Izan:
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.arsiv = pd.read_csv(f"{VERI}/arsiv.csv")
        self.arsiv_vek = np.load(f"{VERI}/arsiv_vektorleri.npy")
        # Karakter parçası araması: 3-5 harflik parçalar, Türkçenin ekli yapısına ve özel isimlere uygun
        self.karakter_vek = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        self.arsiv_kar = self.karakter_vek.fit_transform(self.arsiv["claim"].map(arama_metni))
        A = ayarlar()                                    # bütün ayarlar eğitim verisinde seçildi (modeller.py)
        self.agirlik, self.esik = A["arama_agirlik"], A["arama_esigi"]
        self.karar_esigi, self.guven_esigi = A["karar_esigi"], A["guven_esigi"]
        self.karar, self.secici, self.gerekce_modeli = model_yukle("karar"), model_yukle("gerekce_secici"), model_yukle("gerekceli_karar")

    # 1) ARŞİVDE ARA: iddiaya en çok benzeyen doğrulanmış iddiayı bul.
    def arsivde_ara(self, iddia):
        """
        Gönderinin tamamını VE her cümlesini ayrı ayrı arar (fazladan cümleler
        anlamı "sulandırır"); anlam ve karakter benzerliğinin karmasıyla en iyi
        eşleşmeyi ve eşleşen cümleyi döndürür.
        """
        adaylar = [iddia] + [c.strip() for c in re.split(r"(?<=[.!?])\s+", iddia) if len(c.strip()) >= 10]
        adaylar = list(dict.fromkeys(adaylar))
        normal = [arama_metni(a) for a in adaylar]
        B_anlam = dil_modeli().encode(normal, normalize_embeddings=True) @ self.arsiv_vek.T
        B_kar = (self.karakter_vek.transform(normal) @ self.arsiv_kar.T).toarray()
        B = (1 - self.agirlik) * B_anlam + self.agirlik * B_kar
        en = B.max(0); sirali = np.argsort(-en)[:4]
        self.son_alternatifler = [(int(j), float(en[j])) for j in sirali[1:]]
        a, i = np.unravel_index(int(np.argmax(B)), B.shape)
        return int(i), float(B[a, i]), adaylar[a]

    # 2) GEREKÇE SEÇ: kanıt metnindeki cümlelerden doğrulayıcı tarzı gerekçeyi seç.
    def gerekce_sec(self, iddia, kanit):
        return gerekce_sec(self.secici, iddia, kanit)

    # 3) KARAR VER: "Yanlış" demek için eşik kadar güven ister (yanlış alarmı azaltır).
    def model_karari(self, iddia, kanit):
        P = olasilik(self.karar, [iddia + " " + kanit])
        k = esikli_karar(P, self.karar_esigi)[0]
        return k, round(float(P[0][SINIFLAR.index(k)]), 2)

    # 4) TUTARLILIK DENETİMİ: karar güvenilir mi, gösterilen gerekçe kararı destekliyor mu?
    def tutarlilik(self, iddia, gerekce, karar, guven=None):
        """Güven düşükse ya da yalnızca gerekçeye bakan ikinci model başka karar veriyorsa kullanıcı nedeniyle uyarılır."""
        if not gerekce:
            return None
        g = self.gerekce_modeli["model"].predict(self.gerekce_modeli["vek"].transform([iddia + " " + gerekce]))[0]
        nedenler = []
        if guven is not None and guven < self.guven_esigi:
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
                        model_c = standart_xai_cumlesi(self.karar, cs, k_) if cs else None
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
            sonuc["model_cumlesi"] = standart_xai_cumlesi(self.karar, cs, sonuc["karar"])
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
# ÖNCE SEN KARAR VER (öğrenme modu): kararı gizle, yalnızca kanıtı göster
# =====================================================================
def kanit_html(s):
    """
    Ogrenme modu icin: Izan'in kararini GOSTERMEDEN yalnizca kanit metnini ve
    sari gerekce cumlesini gosterir. Kullanici once kendi kararini verir, sonra
    Izan'in kararini acar. Neden? Deneylerde, yapay zekanin kararini hazir goren
    kisiler o anda daha iyi karar verip hicbir sey ogrenmemis; yalnizca aciklamayi
    gorup kararini kendisi verenler ogrenmistir (Gajos ve Mamykina, 2022).
    """
    e = html.escape
    if s.get("karar") is None:
        return html_olustur(s)
    ust = (f"<p style='font-size:13px;color:#555'>Arşivde benzer bir iddia bulundu: <b>“{e(s['eslesen_iddia'])}”</b>. Bu, sizin gördüğünüz iddiayla aynı mı?</p>"
           if s.get("karar_turu") == "dogrulayici" else "")
    parca = []
    for i, c in enumerate(s["cumleler"][:12]):
        t = e(c)
        if i == s["gerekce_indeksi"]:
            t = f"<mark style='background:#FAC775;padding:1px 2px'>{t}</mark>"
        parca.append(t)
    return f"""<div style='font-family:sans-serif;max-width:720px;border:1px solid #ddd;border-radius:12px;padding:16px'>
<div><span style='background:#E8EEF8;color:#1F3B66;padding:4px 10px;border-radius:8px;font-weight:600'>Önce siz karar verin</span></div>
<p style='font-size:14px'><b>Sizin iddianız:</b> {e(s['iddia'])}</p>{ust}
<p style='font-size:14px;line-height:1.7'><b>Kanıt:</b> {' '.join(parca)}</p>
<p style='color:#555;font-size:13px'><mark style='background:#FAC775'>Sarı</mark> cümleyi dikkatle okuyun. Sizce iddia doğru mu, yanlış mı?
Kararınızı aşağıdan seçin; ardından İzan'ın ve doğrulayıcıların kararını görün.</p></div>"""


def karsilastirma_html(tahmin, s):
    """Kullanicinin tahminini Izan'in kararıyla karsilastirip kisa bir geri bildirim verir."""
    if s.get("karar") is None or not tahmin:
        return ""
    kim = "doğrulayıcıların" if s.get("karar_turu") == "dogrulayici" else "İzan'ın"
    if tahmin == "Emin değilim":
        msg, renk = f"Emin olmadığınızı söylediniz. Aşağıda {kim} kararını ve sarı gerekçeyi birlikte okuyun.", "#555"
    elif tahmin == s["karar"]:
        msg, renk = f"Kararınız {kim} kararıyla aynı. Gerekçeyi doğru okumuşsunuz.", "#1F5E2E"
    else:
        msg, renk = (f"Kararınız {kim} kararından farklı. Sarı cümleye bir daha bakın: sizi hangi ayrıntı farklı düşündürdü? "
                     "Yapay zekâ da yanılabilir; emin değilseniz doğrulama sitelerinden kontrol edin."), "#791F1F"
    return f"<p style='font-family:sans-serif;font-size:14px;color:{renk};max-width:720px'><b>Sizin kararınız: {html.escape(tahmin)}.</b> {html.escape(msg)}</p>"


# =====================================================================
# GÖRSEL KONTROL: görsel daha önce çürütülmüş mü, iddiayla uyuşuyor mu?
# =====================================================================
class IzanGorsel:
    """
    İZAN'IN GÖRSEL KONTROLÜ (Deney 5 ve 6'nın ürüne dönüşmüş hâli)
      1) Daha önce çürütülmüş mü? Görselin CLIP parmak izi, doğrulayıcıların
         çürüttüğü görsellerin arşiviyle karşılaştırılır.
      2) İddiayla uyuşuyor mu? Çok dilli CLIP, Türkçe iddiayı ve görseli aynı
         anlam uzayına yerleştirir; uyum puanı düşükse kullanıcı uyarılır.
    Eşikler gorsel.py'nin gerçek verilerle seçtiği değerlerdir. Bu dosyalar
    yoksa görsel kontrol yapılmaz (ayarlanmamış bir eşikle kullanıcıya yanlış
    bilgi vermemek için).
    """
    def __init__(self):
        G = f"{VERI}/gorsel"
        self.hazir = all(os.path.exists(y) for y in [f"{G}/gorsel_arsiv.csv", f"{G}/gorsel_vektorleri.npy", f"{SONUC}/gorsel.json"])
        if not self.hazir:
            return
        from ortak import hf_model
        self.arsiv = pd.read_csv(f"{G}/gorsel_arsiv.csv")
        self.V = np.load(f"{G}/gorsel_vektorleri.npy")
        ayar = json.load(open(f"{SONUC}/gorsel.json"))
        self.esik_eslesme = ayar["secilen_clip_esigi"]
        self.esik_uyum = ayar.get("uyum", {}).get("zor_benzer_konu", {}).get("esik")
        self.gorsel_model = hf_model("sentence-transformers/clip-ViT-B-32")
        self.metin_model = hf_model("sentence-transformers/clip-ViT-B-32-multilingual-v1")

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
