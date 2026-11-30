# PersonaFit — PMData yorgunluk tahmini

Bu klasör PMData veri setiyle kişiselleştirilmiş yorgunluk puanı ve yüksek yorgunluk riski tahminini kapsar. Egzersiz önerisi, RL ajanı ve klinik güvenlik doğrulaması bu çalışmanın kapsamında değildir.

## Veri ve hedef

- 16 katılımcı: 14 geliştirme (1.512 etiketli gün, 506 yüksek yorgunluk günü), p05 ve p12 kapalı test (217 gün, 62 yüksek yorgunluk günü).
- PMData ölçeği: 1 en yorgun, 5 en dinç. Yüksek yorgunluk `fatigue <= 2`; diğer günler `fatigue > 2`. Kesirli etiketler korunur.
- Geçmiş öznel bildirimler kullanılabilir; bu, tamamen yeni kullanıcı senaryosu değildir.
- Veri ayrımı: `outputs/split.json`; SHA-256 `d095f235f8797d8f14e9ff4bf77422fbb6aaf682e08523e4480d77b75ff98e10`. Dosyayı yeniden oluşturmayın.

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `01_veri_hazirlama/` | Ham veri denetimleri, zamansal uygunluk, özellik üretimi |
| `02_yorgunluk_tahmini/` | Ortak özellik/model fonksiyonları, ön CV ve özellik araştırması |
| `06_deneyler/` | Özellik grupları, uyku gecikmesi, zaman pencereleri, ablasyon, model karşılaştırması, optimizasyon, eşik analizi, asimetrik regresyon, nested CV ve nihai eğitim/test |
| `outputs/` | Yerel deney çıktıları, modeller ve kapalı test kayıtları |
| `results/` | Paylaşımı uygun toplu sonuçlar |
| `docs/` | Veri dokümantasyonu; eski raporlar tarihsel olabilir |

`experiment_protocol_v2.json` düzeltilmiş geliştirme planıdır; `experiment_protocol_v3.json` sonradan hazırlanmış tamamlanan çalışma kaydıdır, ön kayıt değildir.

## Kurulum

Python 3.12 kullanılmıştır. Repo kökünden:

```powershell
py -3.12 -m pip install -r PersonaFit/Damla/requirements_exploratory.txt
```

Temel bağımlılıklar `requirements.txt`, araştırma modelleri `requirements_exploratory.txt` içindedir. Nihai manifestte kayıtlı sürümler sabitlenmiştir. ijson, openpyxl ve threadpoolctl için tam sürüm kaydı bulunmadığından alt sınır verilmiştir. Mevcut çalışan ortamı yeniden kurmak zorunlu değildir.

## Araştırma yöntemi

299 temel özellik, 336 zenginleştirilmiş özellik ve 2.806 genişletilmiş aday özellik incelenmiştir. 304 özellik vakası, 12 model ailesinin sınıflandırma/regresyon karşılıkları, hiperparametre ve ağırlık araştırması, karar eşikleri ve asimetrik kayıplar karşılaştırılmıştır. Dış 7 sabit kişi bazlı fold ve iç GroupKFold(4) ile nested doğrulama yapılmıştır. Önceki keşifler aday kütüphanesini etkilediği için nested sonuçlar tüm araştırma sürecinden bağımsız değildir. Sabah uyku verileri 0/15/30/60 dakikalık varsayımsal erişim senaryolarıdır; gerçek senkronizasyon doğrulanmamıştır.

Nihai sınıflandırıcı seçimi, sınırlı doğrusal/elastic aday kütüphanesinde kalibre edilmiş geliştirme OOF Recall >= %80 koşulunda en yüksek specificity, eşitlikte AP ölçütüyle yapılmıştır. Eşik ve kalibrasyon aynı geliştirme OOF kayıtlarıyla belirlenmiştir; bu geliştirme ölçümleri bağımsız test değildir.

## Nihai modeller ve kapalı test

| Yöntem | Kullanım | AP | ROC-AUC | Recall | Specificity | MAE |
|---|---|---:|---:|---:|---:|---:|
| Elastic Net Logistic Regression (history) | Ana risk modeli, 36 özellik | 0,5213 | 0,7114 | %83,87 | %46,45 | — |
| Personal high-rate | Risk referansı | 0,3837 | 0,5978 | %91,94 | %11,61 | — |
| Personal Median | Puan tahmini | — | — | — | — | 0,4078 |

Ana modelin kalibre skor eşiği 0,2591943861880098; TP=52, FN=10, TN=72, FP=83. Brier=0,1827, F1=0,5279. Personal Median yüksek yorgunluk MAE=0,8065. Dört sabah modeli koşullu alternatif olarak saklanır; ana modelin yerine test performansına göre seçilmez.

Modeller `outputs/final_models/` altında; nihai test `outputs/sealed_test/` altında tamamlanmıştır. Testte yeni eğitim veya eşik değişikliği yapılmamıştır. **Kapalı testi tekrar çalıştırmayın ve sonuçlarına göre model/karar eşiği değiştirmeyin.** Eğitim ve test betikleri araştırmanın tekrarlanabilirlik kaydı olarak tutulur.

Toplu test tablosu: [results/sealed_test_metrics.csv](results/sealed_test_metrics.csv). Çıktı rehberi: [outputs/README_RESULTS.md](outputs/README_RESULTS.md).

## Sınırlılıklar ve veri paylaşımı

İki test katılımcısı, yüksek yanlış alarm oranı, geçmiş öznel bildirimlere bağımlılık ve varsayımsal sabah veri erişimi önemli sınırlılıklardır. Model klinik güvenliği veya egzersizin nedensel etkisini kanıtlamaz. Ham PMData, günlük özellikler, kişi/gün bazlı tahminler ve checkpoint'ler GitHub'a yüklenmez. Nihai model dosyaları da paylaşım izni ve gizlilik incelemesi yapılana kadar yerelde tutulur. Yalnızca güvenilen joblib dosyalarını yükleyin.

Veri kaynağı: Thambawita ve diğerleri, *PMData: A Sports Logging Dataset*, DOI: 10.1145/3339825.3394926.
