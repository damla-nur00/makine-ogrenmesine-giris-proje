# PersonaFit 10.5 Egzersiz Öneri Algoritmaları

Q-Learning ve DQN, 10.4’teki ExerciseEnv ortamında dinlenme, yürüyüş, bisiklet ve koşu arasından bir günlük aksiyon seçer. Ortam seçimi uygular, ertesi günün durumunu üretir ve kondisyon kazanımı, egzersiz tamamlama, yorgunluk artışı ve riskli aksiyon bileşenlerinden ödül hesaplar. Ortamın katsayıları ve PMData kalibrasyonu README.md dosyasında açıklanmıştır.

## VS Code’da çalıştırma

ZIP’i çıkar ve klasörü VS Code’da aç. Windows PowerShell terminalinde çalıştır:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
.\.venv\Scripts\python.exe egit_ve_karsilastir.py
```

Bu klasörde çalışan bir .venv varsa ilk komutu atlayabilirsin. Pakette kalibrasyon hazırdır. Hızlı deneme için eğitim komutuna `--bolum 12 --cikti hizli_deneme` ekleyebilirsin. Kendi kalibrasyon dosyan için `--kalibrasyon kalibrasyonum.json` kullan.

## Öğrenme yöntemleri

- Q-Learning kondisyon, yorgunluk, motivasyon, toparlanma, yük, kalan gün ve profil bilgilerini aralıklara ayırıp bir Q tablosu kullanır. Risk eşiği etrafındaki farkları korumak için yorgunluk ve toparlanma eşiklerini ayrıca kodlar.
- DQN, ortamın 0–1 ölçekli 10 gözlemini 48 ReLU birimli gizli katmana verir. Çıkışta dört aksiyon için dört Q değeri üretir. Deneyim belleği, ayrı hedef ağ, Huber kaybı ve Adam güncellemesi NumPy ile uygulanır.
- İki ajan üç eğitim tohumu için ayrı eğitilir. Her eğitimde varsayılan 360 bölüm vardır. Her bölüm 60 gündür. Üç profil sırayla kullanılır ve keşif olasılığı 1’den 0,05’e iner. Test sırasında tablolar ve ağ ağırlıkları sabittir.

## Karşılaştırma

Ajanlar, rastgele ve kural tabanlı seçimle birlikte her eğitim tekrarı için aynı 30 test senaryosunda değerlendirilir. Her profil başına 10 test tohumu vardır ve eğitim tohumlarıyla çakışmaz. Kural tabanlı yöntem simülasyonda yüksek yorgunluk veya düşük toparlanmada dinlenme, orta yorgunlukta yürüyüş, diğer durumlarda bisiklet seçer. Bu kural deneyde karşılaştırma amacıyla kullanılır.

- `sonuclar_10_5/karsilastirma.csv` yöntem başına ortalama ve ajanların üç eğitim tohumu arasındaki örnek standart sapmayı içerir. Sabit politikalar için aynı senaryoların tekrarları ortalamada bir kez sayılır.
- `sonuclar_10_5/test_bolumleri.csv` her profil ve tohum için bölüm bazında sonuçları verir. Tamamlama yüzdesinin paydası egzersiz seçilen günlerdir. Tamamlanan aktivite dakikaları yalnızca tamamlanmış egzersizlerden gelir.
- `q-learning_*.npz` öğrenilen Q tablolarını, `dqn_*.npz` öğrenilen ağ ağırlıklarını içerir.
- `ornek_sonuclar` paketi hazırlarken yapılan varsayılan çalıştırmanın çıktılarıdır.

Bu deneyde gözlem yorgunluğu 10.4 simülasyonundan gelir. 10.3 Random Forest tahminini ayrıca bağlamak için aynı girdi şemasında simülasyon gözlemleri hazırlamak gerekir. Riskli aksiyon sayısı ortamın simülasyon kuralına dayanır. Aksiyonu değiştiren güvenlik filtresi 10.6 kapsamındadır. Sonuçlar simülasyon içindeki politikaları karşılaştırır.

## Eğitilmiş ajanı dene

```powershell
.\.venv\Scripts\python.exe ajan_dene.py --ajan dqn --profil yeni
.\.venv\Scripts\python.exe ajan_dene.py --ajan q-learning --profil aktif
```

Bu komutlar paketteki örnek ağırlıkları yükler ve 60 günün önerilerini, karar öncesi yorgunluğunu ve günlük ödülünü yazdırır. Kendi eğitiminden bir model için `--model sonuclar_10_5/dqn_11.npz` gibi bir yol ver. Farklı kalibrasyonla eğittiysen aynı kalibrasyonu burada da `--kalibrasyon` ile belirt.
