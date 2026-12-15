# İzan: Dezenformasyon Tespitinde Kanıta Dayalı Açıklanabilir Yapay Zekâ

İzan, Türkçe bir iddianın doğru mu yanlış mı olduğuna karar verirken kararını doğrulama metninden seçtiği tek bir cümleyle gerekçelendiren, emin olmadığında kullanıcıyı uyaran bir yapay zekâ aracıdır. Proje üç soruyu inceler:

1. **Kısayol öğrenme:** Yalnızca iddia metnine bakan "kara kutu" model doğru nedene mi bakıyor, yoksa "Twitter", "Facebook" gibi ilgisiz kelimelere mi? (Deney 1)
2. **Gerekçe:** İzan'ın gösterdiği gerekçe, uzmanların yazdığı gerekçeye standart açıklama yönteminden daha çok benziyor mu? (Deney 2) Karar ne kadar güvenilir, İzan ne zaman uyarmalı? (Deney 3)
3. **Medya okuryazarlığı:** Yapay zekânın kararını mı yoksa gerekçesini mi görmek, insanların yanlış haberi ayırt etme becerisini güçlendiriyor ve yardım bitince de kalıcı oluyor? (Deney 4, yetişkin anketi)

## Klasörler

| Klasör | İçerik |
|---|---|
| `kod/` | Bütün kod (aşağıdaki tablo) |
| `veri/` | İndirilen ve hazırlanan veri, dil modeli önbelleği, görsel parmak izleri (ilk çalıştırmada oluşur) |
| `cikti/modeller/` | Eğitilmiş modeller ve eşikler |
| `cikti/sonuclar/` | Her deneyin sonuçları (.json) |
| `cikti/sekiller/` | Rapordaki bütün şekiller (300 dpi) |
| `anket/` | Anket maddeleri, Google Form kodu, yanıtlar |
| `calismalar/` | Her çalıştırmanın kaydı: özet, sonuçlar, şekiller, ekran çıktıları |

## Kod

| Dosya | Ne yapar? |
|---|---|
| `ortak.py` | Bütün dosyaların kullandığı ortak araçlar: klasörler, metin işleme, modeller, gerekçe seçimi, istatistik, şekil biçimi |
| `veri.py` | Veriyi bir kez indirir, temizler, eğitim/test diye böler; resmî bültenlerden dış test ve arşiv çıkarır |
| `modeller.py` | Bütün modelleri bir kez eğitir; karar ve güven eşiklerini yalnızca eğitim verisinde seçer |
| `deney1_kisayol.py` | Deney 1: platform adı değişince karar değişiyor mu? Kısayolu kapatma yolları |
| `deney2_gerekce.py` | Deney 2: İzan gerekçesi ile standart açıklama yöntemlerinin uzman gerekçesiyle örtüşmesi |
| `deney3_karar.py` | Deney 3: test ve dış test başarısı, zaman kayması, eşik, tutarlılık ve düşük güven uyarısı |
| `saglamlik.py` | Veri sızıntısı, hüküm kalıbı ezberi, ablasyon, 5 farklı bölmede tekrar, ek veri etkisi |
| `urun.py` | İzan'ın arşiv araması ve akış şemaları |
| `anket.py` | Deney 4: anket ve uzman maddeleri, Google Form kodu (`hazirla`); yanıtların analizi (`analiz`) |
| `berturk.py` | Büyük Türkçe dil modeliyle (BERTurk) Deney 1'in tekrarı (GPU) |
| `gorsel.py` | Deney 5–6: bozulmuş görselleri tanıma, görsel–iddia uyumu |
| `izan_cekirdek.py`, `izan_uygulama.py`, `izan_web.py` | İzan uygulaması (arşiv araması, gerekçe, uyarı, öğrenme modu, internette kanıt arama) |
| `calistir.py` | Adımları sırayla çalıştırır ve her çalıştırmayı kaydeder |

Her kod dosyasının başında amacı, girdisi, çıktısı ve basit bir anlatımı vardır.

## Çalıştırma

Colab'da `Izan_Colab.ipynb` defterini açıp hücreleri sırayla çalıştırın. Bilgisayarda:

```
pip install -r requirements.txt
python kod/calistir.py --hizli      # BERTurk ve görseller hariç bütün adımlar
python kod/calistir.py              # bütün adımlar
```

Veri ve dil modelleri yalnızca ilk çalıştırmada indirilir. Bütün rastgele işlemler aynı tohumla (42) yapılır; aynı kod aynı sonuçları verir.

## Veri kaynakları

- FCTR: Türkçe doğrulanmış iddialar veri seti (3 238 iddia)
- Resmî dezenformasyon bültenleri (Hugging Face: `iletisim/dezenformasyon-bultenleri`)
- Ek veri: iki bağımsız doğrulama platformunun yazıları (yalnızca ek veri deneyinde)

Görsellerin kendisi saklanmaz; yalnızca sayısal parmak izleri tutulur. Anket yanıtlarında ad, e-posta ya da kimlik bilgisi yoktur.
