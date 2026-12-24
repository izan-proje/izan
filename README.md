# İzan: Sosyal Medyadaki Dezenformasyonu Gerekçesiyle Gösteren Medya Okuryazarlığı Aracı

TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması, 2026-2027

İzan, sosyal medyada görülen bir iddiayı 8118 doğrulanmış iddialık arşivde arar. Benzer bir iddia bulursa doğrulayıcının kararını, kararın **gerekçesini** ve kaynağını gösterir. Bulamazsa karar uydurmaz.

## Araştırma soruları

1. **Model doğru nedene mi bakıyor?** İddiadaki "Twitter" kelimesi "Instagram" olunca karar değişiyor mu? (Deney 1 ve 3)
2. **Gösterilen gerekçe, doğrulayıcının gerekçesine benziyor mu?** (Deney 2)
3. **Gerekçe insanlara yardım ediyor mu?** (Deney 4)

## Klasörler

| Klasör | İçinde ne var? |
|---|---|
| `kod/` | Deneylerin Python kodları |
| `eklenti/` | Tarayıcı eklentisi (JavaScript); arşiv dosyası `kod/eklenti_dizini.py` ile oluşturulur |
| `telefon/` | Telefon sayfası (JavaScript) |
| `android/` | Mesaj bildirimlerini okuyup uyaran Android uygulaması (Java) |

## Kodlar (çalışma sırasıyla)

| Dosya | Ne yapar? |
|---|---|
| `araclar.py` | Diğer dosyaların ortak kullandığı fonksiyonlar |
| `veri_hazirla.py` | Ham veriyi temizler; eğitim, test ve arşiv tablolarını oluşturur |
| `modelleri_egit.py` | Karar modellerini ve gerekçe seçiciyi eğitir |
| `deney1_kisayol.py` | Platform adı değişince karar değişiyor mu? |
| `deney2_gerekce.py` | Gerekçe seçme yöntemlerini karşılaştırır |
| `deney3_karar.py` | Modeli hiç görmediği resmî bültenlerde sınar |
| `dil_araclari.py` | Türkçe dil modelini (BERTurk) eğiten ve kullanan fonksiyonlar |
| `dil_modeli.py` | Dil modelinin ilk sürümünü eğitir ve ölçer |
| `ozet_deneyi.py` | Dil modelinin son sürümü: beş model, eğitimde özetlerin yarısı gizli; emin değilse karar vermez |
| `saglamlik.py` | Sonuçların tesadüf olup olmadığını kontrol eder |
| `ablasyon.py` | Yöntemin parçalarını tek tek çıkarıp katkılarını ölçer |
| `arama_ve_uyari.py` | Arşiv aramasını, taktik ve dolandırıcılık uyarılarını ölçer |
| `deney4_anket.py` | Anket ve uzman yanıtlarını analiz eder |
| `eklenti_dizini.py` | Arşivi eklentinin kullandığı tek dosyaya çevirir |
| `sunucu.py`, `uygulama.py` | Görsel ve video okuyan isteğe bağlı sunucu; öğrenme modu sayfası |

Deneyler, 1'den 7'ye numaralanmış defterlerle sırayla çalıştırılır. Uzun eğitimler iki deftere bölünmüştür. Eğitilen modellerin tahminleri saklanır; kayıtlı olan yeniden eğitilmez.

`pip install -r requirements.txt` ile kütüphaneler kurulur. Rastgelelik sabitlendiği için kod her çalıştırmada aynı sonucu verir; farklı bilgisayar ya da kütüphane sürümünde son basamak değişebilir. Dil modeli için ekran kartı (GPU) gerekir; ekran kartında yeniden eğitilen dil modelinin sonucu birkaç puan değişebilir.

## Yapay zeka kullanımı

Kodların yazılmasında, açıklanmasında ve sadeleştirilmesinde yapay zeka aracından (Claude) yararlanılmıştır. Kullanılan araçlar ve kapsamı proje raporundaki "Yapay Zeka Araçları Kullanım Beyanı" bölümünde yazılıdır.

## Gizlilik

Anket katılımcılarına yanıtlarının yalnızca toplu olarak kullanılacağı söylenmiştir. Bu nedenle tek tek yanıtlar, imzalı formlar ve katılımcı bilgileri burada paylaşılmaz.

## Veri kaynakları

FCTR (Cekinel vd., 2024), resmî dezenformasyon bültenleri (`iletisim/dezenformasyon-bultenleri`), teyit.org (`HuntNes/teyit-analizleri`), Doğruluk Payı, Doğrula, MiDe22 (Toraman vd., 2024), TurkishFakeNewsDataset, Kaggle "Sahte Haber Analizi" ve Türkçe SMS veri seti (Karasoy ve Ballı, 2021).
