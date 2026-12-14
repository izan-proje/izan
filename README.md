# İzan

Türkçe yanlış bilgi tespitinde kanıta dayalı açıklanabilir yapay zekâ üzerine bir lise araştırma projesinin kodları (TÜBİTAK 2204-A, 2026–2027).

Projede üç soruya bakıyoruz:
1. Yalnızca iddia metnini okuyan bir model, iddianın içeriğine mi yoksa platform adı gibi ilgisiz ipuçlarına mı dayanıyor?
2. Doğrulayıcıların özetlerinden öğrenen bir gerekçe seçici, standart açıklama yönteminden daha iyi gerekçe seçebilir mi?
3. Model kendi kararını kendi gerekçesiyle karşılaştırıp tutarsız durumlarda kullanıcıyı uyarabilir mi?

## Çalıştırma

`Izan_Colab.ipynb` defterini Colab'da açıp hücreleri sırayla çalıştırın. BERTurk adımı için GPU gerekir. Sonuçlar ve şekiller `cikti/` klasörüne yazılır.

Her çalıştırma `5_Calisma_Sonuclari/` altında tarih-saat adlı ayrı bir klasöre kaydedilir (sonuçlar, şekiller, adım süreleri, ekran çıktıları, donanım bilgisi). Adımları tek tek çalıştırmak için: `python kod/calistir.py 04 05`.

Ablasyon ayrı defterdedir: `Izan_Ablasyon.ipynb`. Bu defter test verisini kullanmaz; yalnızca eğitim verisinde 5 katlı çapraz doğrulama yapar.

Yerelde çalıştırmak için:

```
pip install -r requirements.txt
python kod/00_veri_indir.py
python kod/01_veri_hazirlama.py
```

## Kodlar

| Dosya | Ne yapar |
|---|---|
| 00, 01 | Veriyi indirir, temizler, eğitim/test olarak böler |
| 02, 03 | Yalnızca iddiayı okuyan model ve SHAP açıklaması |
| 04 | Deney 1: platform adı değiştirme testi |
| 05, 06 | Deney 2: gerekçe seçimi |
| 07 | Deney 3: zaman, resmî bültenler, afet iddiaları |
| 08, 14 | İddia arşivi ve arşiv aramasının değerlendirilmesi |
| 10, 13 | Şekiller |
| 11, 16, 17 | Ek kontroller |
| 12 | BERTurk |
| 15 | Görsel parmak izi (Deney 5 ve 6) |
| 21 | Basit yöntemlerle karşılaştırma |
| 24 | Karar eşiği |
| 25 | Karar–gerekçe tutarlılık denetimi |
| 26 | Ablasyon |
| 27 | 5 farklı bölmede tekrar ve hata analizi |
| 28 | Eğitime ek veri ekleme deneyi |
| calistir.py | Adımları çalıştırır, her koşuyu tarih-saatli klasöre kaydeder |
| izan_*.py | İzan uygulaması |

Test verisine bakılarak hiçbir ayar yapılmamıştır; eşik ve ablasyon yalnızca eğitim verisinde seçilmiştir.

## Veri

Veri setleri depoda yoktur; kodlar kaynağından indirir:
- FCTR (Cekinel, Karagoz ve Çöltekin, 2024)
- Resmî dezenformasyon bültenleri (Hugging Face, CC BY 4.0)

Anket ve uzman değerlendirmesi araçları katılımcı gizliliği nedeniyle depoya konmamıştır.

## Lisans

MIT
