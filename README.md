# İzan
**İzan: Dezenformasyon Tespitinde Kanıta Dayalı Açıklanabilir Yapay Zekâ: Shortcut Learning ve Overreliance**
TÜBİTAK 2204-A — Ana alan: Yazılım · Tematik alan: Medya Okuryazarlığı

## Nasıl çalıştırılır
1. `Izan_Colab.ipynb` dosyasını Colab'da açın; **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
2. Hücreleri yukarıdan aşağı sırayla çalıştırın. Bütün sonuçlar ve şekiller bu klasördeki `cikti/` klasörüne yazılır.
3. Son hücre İzan'ı `...gradio.live` ile biten bir web adresiyle başlatır (72 saat geçerli).

## Klasörler
- `kod/` — Türkçe açıklamalı bütün kodlar (00–20 ve izan_*.py)
- `1_TUBITAK_Basvuru/` — Sisteme yüklenecek PDF'ler: proje raporu, Ek Belgeler, Etik Kurul
- `2_Anket_Uygulama/` — Basılacak anket ve formlar, zarf kartları, karekod, Google Form kurulum rehberi, form kodu (Izan_Google_Form.gs.txt — silmeyin)
- `3_Word_Duzenlenebilir/` — Aynı belgelerin düzenlenebilir Word sürümleri (sarı alanlar burada doldurulur, sonra PDF alınır)
- `4_Anket_Verisi/` — Kâğıt anket ve uzman verisi şablonları; Google Form yanıtları da buraya konur
- `Sosyal Medyadaki İddialar Anketi` — Google Form (bağlantı: https://forms.gle/EKS54FAbSz4eVGcf6)
- `cikti/` — Colab çalıştırıldığında oluşur (modeller, sonuç dosyaları, şekiller)

## Kod dosyaları
| Dosya | Görevi |
|---|---|
| 00, 01 | FCTR verisini indirir, üç sınıfa indirger, eğitim/test olarak böler |
| 02, 03 | Kara kutu model ve SHAP açıklaması |
| 04 | Deney 1: platform adı değişince karar değişiyor mu? |
| 05, 06 | Deney 2: standart XAI gerekçesi ve İzan'ın gerekçe seçicisi |
| 07 | Deney 3: zaman kayması, resmî bültenler, afet iddiaları |
| 08, 14 | 4362 iddialık arşiv ve arşiv aramasının değerlendirmesi |
| 09, 18 | Anket ve kör uzman değerlendirmesi maddeleri (`uzman_anahtar_GIZLI.csv` uzmanlara gösterilmez) |
| 10, 13 | Bütün şekiller |
| 11 | Kısayolu kapatma, anlam ölçütü, güven aralıkları |
| 12 | BERTurk (GPU gerekir) |
| 15 | Görsel parmak izi arşivi, Deney 5 ve 6 (internet gerekir) |
| 16, 17 | Sağlamlık kontrolleri, önce gerekçe sonra karar, yanlış alarm |
| 19, 20 | Anket ve uzman verisi geldikten sonra analiz |
| 22, 23 | Anketin Google Form sürümünü üreten Apps Script; Google Form ve kâğıt yanıtlarını birleştirme |
| 21 | Basit yöntemlerle karşılaştırma, ablasyon, etki büyüklükleri, dengeli ölçütler |
| 24, 25 | Yanlış alarmı azaltan karar eşiği; karar–gerekçe tutarlılık denetimi |
| izan_cekirdek, izan_web, izan_uygulama | İzan uygulaması |

## Önemli
- Rapordaki sarı `[...]` alanlar Colab sonuçları, anket ve uzman verisi geldikten sonra doldurulacaktır.
- `4_Anket_Verisi/*_veri_sablonu.csv` dosyalarındaki örnek satırı gerçek veriyi girmeden önce silin.

## Veri ve lisans
- Kod MIT lisansıyla paylaşılmıştır.
- Veri setleri bu depoda **bulunmaz**; kodlar onları kaynağından indirir: FCTR (Cekinel, Karagoz ve Çöltekin, 2024) ve resmî dezenformasyon bültenleri (Hugging Face, CC BY 4.0). Kullanırken bu kaynakları belirtin.
- Anket yanıtları ve kişisel veriler depoya konmaz.

## Kurulum (yerel)
```
pip install -r requirements.txt
python kod/00_veri_indir.py
```
Ardından `Izan_Colab.ipynb` defterindeki sırayı izleyin.
