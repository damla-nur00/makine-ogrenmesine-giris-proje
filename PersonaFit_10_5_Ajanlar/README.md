# PersonaFit 10.4 — Takviyeli öğrenme ortamı

`ExerciseEnv` bir Gymnasium ortamıdır. Her `step()` çağrısı bir günü simüle eder. Üç profil vardır. Her bölüm 60 simülasyon günü sürer. 60. gün, tanımlanan görevin son günüdür. Bu nedenle ortam o adımda `terminated=True` döndürür.

## VS Code’da çalıştırma

ZIP’i aç ve VS Code’da bu klasörü aç. Windows PowerShell terminalinde aşağıdaki komutları sırayla çalıştır:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
.\.venv\Scripts\python.exe demo.py
```

Bu klasörde Python 3.14 kullanan bir `.venv` zaten varsa ilk komutu atla. Demo her profilde aynı tohumla 60 gün çalıştırır. Rastgele aksiyonların günlük kayıtları `simulasyon_ornegi.csv` dosyasına yazılır. Her satırda aksiyon ve ödül o güne, kondisyon/yorgunluk ve yeni gözlemler ise adım sonrasına aittir.

## PMData ile kalibrasyon

Paketteki `kalibrasyon.json`, yüklediğin wellness ve Fitbit arşivlerinden daha önce hazırlanmış günlük tablonun eğitim bölümüyle oluşturuldu. `PersonaFit_Kendi_Verim.zip` iş akışındaki `gunluk_veri.csv` ve ona ait `sonuclar/metrikler.json` dosyalarıyla yeniden hesaplayabilirsin:

```powershell
.\.venv\Scripts\python.exe kalibre_et.py --csv "C:\Veri\gunluk_veri.csv" --metrikler "C:\Veri\metrikler.json" --cikti kalibrasyonum.json
.\.venv\Scripts\python.exe demo.py --kalibrasyon kalibrasyonum.json
```

Yolları kendi dosyalarına göre değiştir. Rapor ve CSV aynı veri ayrımına ait olmalı. Kalibrasyon, doğrulama ve test katılımcılarını dışarıda bırakır. Her ölçüm için eksik kayıtlar atlanır. Gözlemler mevcut günlük satırlar üzerinden ağırlıklandırılır.

| Kalibre edilen değişken | Günlük kayıt | Eğitim katılımcısı |
| --- | ---: | ---: |
| Gece uykusu (dakika) | 216 | 6 |
| Dinlenik nabız | 572 | 4 |
| Günlük adım | 791 | 6 |
| Yorgunluk bildirimi | 726 | 12 |

Her değişkenin yüzde 5, 25, 50, 75 ve 95 noktaları hesaplanır. Ortam bu noktalardan yaklaşık örnek üretir. Uç değerler yüzde 5 ve 95 noktalarında sınırlandırılır. Uyku, dinlenik nabız ve adım bağımsız çekilir. Gerçek kişilerin ölçüm korelasyonları ve ardışık gün ilişkileri bu çekilişlerde korunmaz. Yorgunluk bildirimi dağılımı bölüm başındaki yorgunluğu başlatır. Sonraki yorgunluk değerleri simülasyon kurallarıyla hesaplanır.

## Durum, aksiyon ve ödül

Gözlem sırası `OBSERVATION_NAMES` sabitindedir. Ajan 0–1 aralığında kondisyon, yorgunluk, motivasyon, toparlanma, uyku, dinlenik nabız, dünkü adım, birikmiş egzersiz yükü, kalan gün oranı ve profilin toparlanma hızını görür. `info` sözlüğü yorgunluğu ayrıca 1–5 ölçeğinde gösterir. 1 en düşük, 5 en yüksek yorgunluktur.

| Aksiyon | Süre | Yoğunluk katsayısı |
| --- | ---: | ---: |
| 0 Dinlenme | 0 dk | 0,00 |
| 1 Yürüyüş | 20 dk | 0,35 |
| 2 Bisiklet | 25 dk | 0,60 |
| 3 Koşu | 20 dk | 0,90 |

- Egzersiz yükü, yoğunluk × dakika / 30 olarak hesaplanır. Tamamlanamayan egzersiz yükün %30’unu uygular. Tamamlama olasılığı motivasyon ve kondisyonla artar, yorgunluğa ve yoğunluğa bağlı olarak azalır.
- Yük kondisyon gelişimi sağlar ve yorgunluğu artırır. Toparlanma, uyku ve profilin toparlanma hızına bağlıdır. Birikmiş egzersiz yükü her gün azalır ve yeni yükle artar.
- Simülasyon kuralında yorgunluk en az 4/5 veya toparlanma 0,30’un altındaysa orta ve yüksek yoğunluklu aksiyonlar riskli olarak işaretlenir.
- Ödül 8 × kondisyon değişimi + 0,08 × tamamlama − 1,2 × aşırı yorgunluk artışı − 0,75 × riskli aksiyon olarak hesaplanır. Aşırı artış, sonraki yorgunluğun önceki yorgunlukla 0,60’ın büyük olanını aşan kısmıdır.

Katsayılar, profiller ve risk eşiği simülasyon varsayımlarıdır. Kondisyon ve toparlanma etkileri PMData’dan nedensel olarak çıkarılmamıştır. Dinlenik nabız ve adım günlük bağlam örnekleridir. Egzersiz, bu ölçümlere doğrudan yazılmak yerine ayrı yük değişkenini günceller.

## 10.5 için kod bağlantısı

```python
from exercise_env import ExerciseEnv

env = ExerciseEnv()
durum, bilgi = env.reset(seed=42, options={"profil": "yeni"})
sonraki_durum, odul, bitti, kesildi, bilgi = env.step(1)
```

10.5’te Q-Learning ve DQN bu arayüzü kullanır. Bu sürümde `yorgunluk`, simülasyonun ürettiği durum değeridir. 10.3’teki modelin tahmini ileride ayrı bir gözlem girdisi olarak bağlanabilir. Risk kaydı şimdiden üretilir. Aksiyonu değiştiren güvenlik filtresi 10.6’nın parçasıdır.
