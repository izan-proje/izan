# İzan
**İzan: Dezenformasyon Tespitinde Kanıta Dayalı Açıklanabilir Yapay Zekâ: Shortcut Learning ve Overreliance**
TÜBİTAK 2204-A — Ana alan: Yazılım · Tematik alan: Medya Okuryazarlığı

İzan, bir iddianın yanlış olup olmadığını söylerken **nedenini de gösteren**, kararı kendi gerekçesiyle çelişirse kullanıcıyı **uyaran** bir Türkçe yanlış bilgi aracıdır. Bu depo, rapordaki bütün sayıları ve şekilleri üreten kodları içerir.

## Nasıl çalıştırılır
1. `Izan_Colab.ipynb` dosyasını Colab'da açın; **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
2. Hücreleri yukarıdan aşağı sırayla çalıştırın. Bütün sonuçlar ve **şekiller** `cikti/` ve `cikti/sekiller/` klasörlerine yazılır.
3. Ablasyon çalışması **ayrı defterdedir:** `Izan_Ablasyon.ipynb` (kod: `kod/26_ablasyon.py`).
4. Son hücre İzan'ı `...gradio.live` ile biten bir web adresiyle başlatır (72 saat geçerli).

## Test verisi kilidi (veri sızıntısı önlemi)
- FCTR verisi bir kez, sınıf oranları korunarak %80 eğitim / %20 test olarak bölünür (rastgelelik tohumu 42).
- **Tasarım kararları test verisine bakılarak verilmemiştir:** ablasyon (`26`) ve karar eşiği (`24`) yalnızca eğitim verisinde 5 katlı çapraz doğrulamayla; arşiv aramasının ağırlık ve eşiği ayrı bir ayar kümesinde seçilmiştir (`14`).
- Test seti yalnızca son değerlendirmede kullanılır. Ayrıca modeller, eğitimde hiç görmedikleri ikinci bir kaynakta (resmî dezenformasyon bültenleri, 2510 kayıt) sınanır; eğitimdeki iddialara benzeyen bülten kayıtları çıkarılınca sonuç değişmez (`16`).

## Kod dosyaları ve ürettikleri şekiller
| Dosya | Görevi | Ürettiği şekil (`cikti/sekiller/`) |
|---|---|---|
| 00, 01 | FCTR verisini indirir, üç sınıfa indirger, eğitim/test olarak böler | — |
| 02, 03 | Kara kutu model ve SHAP açıklaması | — |
| 04 | Deney 1: platform adı değişince karar değişiyor mu? | — |
| 05, 06 | Deney 2: standart XAI gerekçesi ve İzan'ın gerekçe seçicisi | — |
| 07 | Deney 3: zaman kayması, resmî bültenler, afet iddiaları | — |
| 08, 14 | 4362 iddialık arşiv ve arşiv aramasının değerlendirmesi | ek_arsiv_arama |
| 09, 18 | Anket ve kör uzman değerlendirmesi maddeleri | — |
| 10 | Ana şekiller | sekil1_kisayol, sekil2_gerekce, sekil3_dis_test |
| 11 | Shortcut'ı kapatma denemeleri, anlam ölçütü, güven aralıkları | — |
| 12 | BERTurk (GPU gerekir) | — |
| 13 | Ek şekiller ve diyagramlar | diyagram_*, ek_karmasiklik, ek_platform_matrisi, ek_kisayol_kapatma, ek_gerekce_dagilim, ek_saglamlik, ek_yanlis_alarm, ek_sinif_yil, ek_kelimeler, ek_zaman |
| 15 | Görsel parmak izi arşivi, Deney 5 ve 6 (internet gerekir) | — |
| 16, 17 | Sağlamlık kontrolleri, önce gerekçe sonra karar, yanlış alarm | — |
| 19, 20 | Anket ve uzman verisi geldikten sonra analiz | anket ve uzman şekilleri |
| 21 | Basit yöntemlerle karşılaştırma, etki büyüklükleri, dengeli ölçütler (test setinde son değerlendirme) | ek_baseline |
| 22, 23 | Anketin Google Form sürümü; Google Form ve kâğıt yanıtlarını birleştirme | — |
| 24 | Yanlış alarmı azaltan karar eşiği (eğitim verisinde çapraz doğrulama) | ek_esik |
| 25 | Karar–gerekçe tutarlılık denetimi | — |
| **26** | **Ablasyon — ayrı defter `Izan_Ablasyon.ipynb`; yalnızca eğitim verisi, 5 katlı çapraz doğrulama** | **ek_ablasyon** |
| izan_cekirdek, izan_web, izan_uygulama | İzan uygulaması | (rapordaki ekran görüntüleri bu uygulamadan alınmıştır) |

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
