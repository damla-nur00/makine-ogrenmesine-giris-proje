# PersonaFit · Nabız modeli, simülatör ve güvenlik filtresi

PersonaFit, kişiye güvenli egzersiz öneren pekiştirmeli öğrenme (RL) tabanlı bir sistem. Veri olarak PMData kullanılıyor: 16 kişinin 5 aylık Fitbit (nabız, adım, uyku, egzersiz) ve anket (yorgunluk, kas ağrısı, uyku…) kayıtları.

Bu klasör projenin **güncellenmiş planını** ve **RL aşamasına kadar** tamamlanan adımları içerir: veri analizi, nabızdan yorgunluk hesabı, nabız modeli, simülatör ve güvenlik filtresi. **RL ajanları (Q-Learning, DQN) ve Streamlit arayüzü** Hasren'in bölümü; `Hasren_PersonaFit` dalında, `Hasren_PersonaFit_Proje_Devamı/` klasöründe. Simülatörün nasıl kullanılacağı [Bölüm 5](#5-rl-aşaması-için-devir-notları)'te anlatılıyor.

Önceki yaklaşım (anketteki yorgunluk puanını doğrudan tahmin etmek) `PersonaFit/Damla/` klasöründe değiştirilmeden duruyor.

---

## 1. Plan neden değişti?

İlk planda denetimli model, anketteki **yorgunluk puanını** tahmin edecekti. Bu üç nedenle bırakıldı:
- **Veri az:** 16 kişide toplam ~1.750 günlük anket var. Bazı kişiler neredeyse her gün aynı puanı ("3") vermiş.
- **Öznel:** Bir kişinin "3"ü başka birinin "3"üyle aynı değil.
- **Simülatörde kullanılamaz:** Simülatörün sorusu *"Bugün 45 dakika koşu önerirsek yarın ne kadar yorgun olur?"* Anket yalnızca geçmişte ne hissedildiğini söyler; yapılmamış bir egzersizin etkisini söyleyemez.

**Yeni yaklaşım:** Yorgunluğu, spor biliminde yerleşik bir formülle (**Banister modeli**) nabızdan hesaplamak. Denetimli model ise bir hareketin nabzı ne kadar yükselteceğini öğreniyor. Anket atılmadı; hesaplanan yorgunluğun gerçekten hissedilenle uyuşup uyuşmadığını **doğrulamak** için kullanılıyor.

## 2. Sistem nasıl çalışıyor?

```
RL ajanı öneri yapar ("30 dk hafif koşu")
        │
        ▼
güvenlik filtresi (notebook 05) ── riskliyse daha hafif, güvenli bir öneriyle değiştirir
        │
        ▼
adım profili ──► [NABIZ MODELİ] ──► dakikalık nabız ──► yük (TRIMP) ──► yorgunluk (ATL), kondisyon (CTL), form (TSB)
                  (notebook 03)                          (notebook 02)
        │
        ▼
simülatör kullanıcının ertesi sabahını hesaplar (notebook 04) ──► ajan ödül alır ve öğrenir
```

| Kavram | Anlamı |
|---|---|
| **TRIMP** | Bir günün antrenman yükü. Nabız ne kadar yüksekse ve ne kadar uzun sürdüyse o kadar büyük. |
| **ATL** | Yorgunluk: son ~7 günün yükü. Hızlı gelir, hızlı gider. |
| **CTL** | Kondisyon: son ~42 günün yükü. Yavaş gelir, yavaş gider. |
| **TSB** | Form = CTL − ATL. Çok negatifse kişi aşırı yorgun (simülatörde TSB < −20 "aşırı yorgun gün"). |

RL ajanının öğreneceği denge: **kondisyonu (CTL) artırmak, ama formu (TSB) çok negatife düşürmemek.**

## 3. Bu klasörde ne var?

### Notebook'lar (bu sırayla okuyun)

Notebook'lar `notebook/` klasöründe. Her birinin aynı adlı `.py` hâli bu klasörde duruyor (örneğin `notebook/04_simulator.ipynb` ve `04_simulator.py`): kod aynı, açıklamalar yorum satırı olarak yazılı. Tabloları ve grafikleri çalıştırmadan görmek için notebook'ları açın.

| Notebook | İçerik |
|---|---|
| `01_kesifsel_veri_analizi.ipynb` | Veriyi tanıma: katılımcılar, dosyalar, saatin ne kadar takıldığı, eksik ve tekrarlanan kayıtlar, nabız, adım, uyku, anket yapısı. Sonunda **bulgu → karar** tablosu. |
| `02_nabizdan_yorgunluk.ipynb` | Banister modeli: TRIMP, ATL / CTL / TSB nasıl hesaplanıyor ve anketle nasıl doğrulanıyor |
| `03_nabiz_modeli.ipynb` | Nabız modeli: girdiler, kişi bazlı ayrım ve doğrulama düzeni, 7 modelin karşılaştırması, hiperparametre seçimi, test sonuçları, hangi bilginin işe yaradığı |
| `03b_nabiz_modeli_denemeleri.ipynb` | Nabız modeli için ek denemeler: hedefin seçimi, bütün veri, LightGBM, ek girdiler, kişiye uyarlama |
| `04_simulator.ipynb` | **Simülatör (`ExerciseEnv`)**: aksiyonlar ve nabız eğrileri, bisiklet kalibrasyonu, seans bazında model hatası, üç profil, günlük yaşam yükü / uyku / dinlenik nabız, varsayımlar (motivasyon, tamamlama), bir gün adım adım, sabit stratejilerle kontrol, ödül katsayılarının seçimi |
| `04b_deneme_kisiye_ozel_dinlenik_nabiz.ipynb` | Deneme: her sanal kullanıcıya kendi dinlenik nabız–form eğimini vermek. Sonuçları değiştirmedi; ana simülatörde ortak eğim kaldı. |
| `05_guvenlik_filtresi.ipynb` | **Güvenlik filtresi**: kurallar, filtrenin nasıl karar verdiği, filtreli / filtresiz karşılaştırma, maks. nabzı formülle tahmin edilen kişiler, **riskli öneri cezasının neden ajanın önerisine baktığı** (Bölüm 6) |

### Kod

| Dosya | Ne yapar | Ürettiği / kullandığı dosyalar |
|---|---|---|
| `yuk_analizi.py` | Her kişinin dinlenik / maks. nabzı, günlük TRIMP, ATL / CTL / TSB, anketle korelasyon | `analiz/gunluk_yuk.csv`, `katilimci_parametreleri.csv`, `korelasyon_sonuclari.csv` |
| `nabiz_modeli.py` | `tablo`: dakikalık eğitim tablosu · `egit`: ayar seçimi (7 katlı CV), son model, test, ablation | `modeller/*.joblib`, `analiz/nabiz_*.csv` |
| `dogrulama_duzeni.py` | 12-2-2, 7 katlı ve 14 katlı doğrulama düzenlerinin karşılaştırması (~1,5 saat) | `analiz/nabiz_dogrulama_duzeni.csv` |
| `simulator.py` | **Kalibrasyon** fonksiyonları (notebook 04 bunları adım adım çağırır) + **`ExerciseEnv`** (Gymnasium ortamı) + **`guvenlik_filtresi`** + yardımcılar (`bolum_oynat`, `bolum_ozeti`) | okur: `modeller/simulator_kalibrasyon.json`, `analiz/katilimci_parametreleri.csv` |

`analiz/` ve `modeller/` içindeki sonuçlar depoda hazır; notebook'lar hiçbir şey yeniden hesaplamadan okunabilir.

> **Önemli:** `ExerciseEnv` çalışmak için **ham veriye ihtiyaç duymaz**. Yalnızca `modeller/simulator_kalibrasyon.json` ve `analiz/katilimci_parametreleri.csv` dosyalarını okur, ikisi de depoda. Yani RL aşamasında PMData'yı indirmeden çalışılabilir. (Ham veri yalnızca kalibrasyonu ya da notebook 01–04'ü baştan hesaplamak için gerekir.)

## 4. Durum

| # | Adım | Durum |
|---|---|---|
| 1 | Veri analizi (EDA) | ✅ notebook 01 |
| 2 | Nabızdan yorgunluk hesabı (Banister) ve anketle doğrulama | ✅ notebook 02 |
| 3 | Nabız modeli (Random Forest + Ridge) | ✅ notebook 03, 03b |
| 4 | Simülatör (Gymnasium `ExerciseEnv`) | ✅ notebook 04, 04b, `simulator.py` |
| 5 | Güvenlik filtresi | ✅ notebook 05, `simulator.guvenlik_filtresi` |
| 6 | **RL ajanları (Q-Learning, DQN)** | `Hasren_PersonaFit` dalında |
| 7 | Streamlit arayüzü | `Hasren_PersonaFit` dalında |
| 8 | Rapor ve sunum | ⬜ |

**Şu ana kadarki ana sonuçlar:**
- **Yorgunluk hesabı anketle tutarlı:** Dünkü yük arttığında ertesi sabah kas ağrısı artıyor (**16 kişinin 16'sında** aynı yönde), yorgunluk da artıyor (16 kişinin 13'ünde).
- **Nabız modeli (Random Forest):** Hiç görmediği iki test kişisinde nabzı dakika başına ortalama **6,9 atım** hatayla tahmin ediyor (R² ≈ 0,69). Tahminlerin %79'u gerçeğe ±10 atım yakın. 14 kişide 7 katlı çapraz doğrulamada kişi başına 7,3 ± 1,2.
- **7 model karşılaştırıldı:** Ridge, Random Forest, Extra Trees, HistGradientBoosting, LightGBM, yapay sinir ağı, KNN. İlk beşi neredeyse aynı (~7,2–7,3). Random Forest, simülatör için en önemli olan **egzersiz sırasındaki** hatada en iyisi.
- **Simülatör sağduyuya uygun davranıyor:** Hep dinlenmek kondisyonu eritiyor. Hep yoğun çalışmak aşırı yorgunluk ve risk üretiyor. Dengeli basit bir kural en iyi sonucu veriyor (notebook 04, Bölüm 9).
- **Güvenlik filtresi kullanıcıya ulaşan riskli öneriyi her profilde ve her stratejide %0'a indiriyor.** Filtresizken en zorlayıcı stratejilerde önerilerin %40–47'si riskliydi. Güvenli stratejilere (basit kural) neredeyse hiç dokunmuyor.

## 5. RL aşaması için devir notları

Bu bölüm RL aşamasını devralan kişi için yazıldı: simülatörün nasıl kullanılacağı, yapılacaklar ve dikkat edilecekler.

### 5.1 Simülatörü kullanmak

```python
import simulator as sim

# RL'de kullanılacak ortam: güvenlik filtresi AÇIK, riskli ceza ajanın ÖNERİSİNE bakıyor (varsayılan)
env = sim.ExerciseEnv(profil="Orta", guvenlik_filtresi=sim.guvenlik_filtresi)

gozlem, bilgi = env.reset(seed=0)          # profil=None ise profil rastgele seçilir
bitti = False
while not bitti:
    aksiyon = env.action_space.sample()     # buraya ajanın kararı gelecek (0..7)
    gozlem, odul, _, bitti, kayit = env.step(aksiyon)
# kayit: o günün ayrıntıları (onerilen, uygulanan, filtrelendi, yapildi, ATL, CTL, TSB, odul parçaları…)

df = sim.bolum_oynat(env, lambda gozlem, env: 1, seed=0)   # bir stratejiyi 60 gün oynatır
print(sim.bolum_ozeti(df))                                  # künye 7.2 metrikleri
```

Ortam Gymnasium'un `check_env` kontrolünden geçiyor. `step` 5 değer döndürür; 4. değer (`bitti`) 60. günde `True` olur. `terminated` hep `False`'tur (bölüm yalnızca süre dolunca biter).

| | Ayrıntı |
|---|---|
| **Bir adım / bölüm** | 1 gün / 60 gün |
| **Gözlem (8 sayı)** | `sim.ExerciseEnv.GOZLEM_ADLARI`: ATL, CTL, TSB, dinlenik nabız sapması, dünkü yük, son gece uyku (saat), motivasyon (0–1), üst üste orta/yüksek gün sayısı |
| **Aksiyon (8)** | `sim.AKSIYON_ADLARI`: Dinlenme, Hafif yürüyüş, Tempolu yürüyüş, Hafif bisiklet, Orta bisiklet, Hafif koşu, Yoğun koşu, Uzun koşu |
| **Profiller** | Az aktif (CTL < 50), Orta (50–80), Sporcu (> 80). 14 geliştirme kişisinden türetildi. |
| **Ödül (her gün)** | `kondisyon × ΔCTL + tamamlama × (yapıldı mı) − asiri_yorgunluk × max(0, −20 − TSB) − riskli × (ajanın önerisi riskli mi)` |
| **Varsayılan katsayılar** | `sim.ODUL = {"kondisyon": 2.0, "tamamlama": 0.3, "asiri_yorgunluk": 0.15, "riskli": 1.0}`. Değiştirmek için: `ExerciseEnv(odul={"asiri_yorgunluk": 2.0})` |

**Filtre ve ceza (notebook 05, Bölüm 6):**
- Filtre, riskli öneriyi kullanıcıya ulaşmadan önce düzeltiyor.
- Ama ajan riskli bir şey **önerdiyse**, filtre düzeltse bile **ceza alıyor** (`riskli_ceza="onerilen"`, varsayılan).
- Bunun nedeni: ceza filtreden sonra uygulanan aksiyona baktığında, "hep yoğun koşu" en yüksek ödülü alıyordu. Ajan "nasılsa filtre düzeltir" diye filtreye yaslanmayı öğrenebilirdi.
- **Bunu değiştirmeyin.**

**Maks. nabzı formülle tahmin edilen kişiler (p12, p15):**
- Filtre bu kişilerde maks. nabzı 9 atım düşük varsayıyor (temkinli pay).
- `ExerciseEnv(tanaka_belirsizlik=True)` ile simülatör bu kişilerin gerçek maks. nabzını ±9 atım belirsiz yapar. Filtre bu belirsizliğe karşı notebook 05'te sınandı.

### 5.2 Karşılaştırma stratejileri (baseline)

RL ajanları en az şu stratejilerle **aynı sanal kullanıcılarda** karşılaştırılmalı (künye 5.2):
- **Rastgele:** eğitilmemiş ajan.
- **Basit kural (notebook 04):** TSB < −10 ise dinlen, TSB > 5 ise hafif koşu, arada tempolu yürüyüş.
- **Hep dinlen** ve **hep hafif yürüyüş:** alt sınırlar.

Basit kural güçlü bir rakip: simülatörde en iyi sabit strateji o. RL ajanının onu geçmesi kolay olmayabilir. Geçemezse bu da raporlanabilir bir sonuç.

### 5.3 Yapılacaklar

1. **Q-Learning (tablo):** Gözlem sürekli olduğu için kutulara bölünmeli. Örneğin TSB, CTL, dinlenik sapma, uyku, motivasyon ve üst üste zor gün için birkaç sınır. Durum sayısı çok büyürse tablo dolmaz.
2. **DQN (sinir ağı):** Gözlemi kutulara bölmeden kullanır. PyTorch gerekir. Gözlemi kabaca 0–1 aralığına ölçekleyin (örneğin ATL/CTL ÷ 100, TSB ÷ 30). Deneyim belleği (replay) ve hedef ağ kullanın.
3. **Değerlendirme:**
   - Her profil için aynı 30 sanal kullanıcı (aynı seed'ler) kullanılmalı.
   - **Eğitim, ayar seçimi ve son test için ayrı seed aralıkları** kullanın; örneğin eğitim 0…, doğrulama 100000…, test 200000…
   - Ayarlar doğrulama seed'lerinde seçilsin; test seed'leri en sonda bir kez kullanılsın. Nabız modelindeki p07/p16 kuralıyla aynı mantık.
4. **Metrikler (künye 7.2):** `sim.bolum_ozeti` hepsini veriyor: toplam ödül, kondisyon kazanımı (ΔCTL), aşırı yorgun gün sayısı, ajanın riskli öneri oranı (`onerilen_riskli_orani`), kullanıcıya ulaşan riskli öneri oranı (`riskli_oneri_orani`), tamamlama oranı.
5. **Önce / sonra gösterimi:** Aynı kullanıcıda eğitilmemiş ajan ve eğitilmiş ajanın 60 günü yan yana (öneriler, ATL/CTL, TSB). Sunumda çok anlaşılır oluyor.
6. **Deney kaydı (hocanın tavsiyesi):** *"RL aşamasında parametreleri not alarak takip edin."* Her eğitim koşusu tek bir CSV'ye bir satır olarak yazılsın: deney adı, ajan türü, bütün hiperparametreler (α, γ, ε, bölüm sayısı, lr…), ödül katsayıları, seed, sonuç metrikleri, eğitim süresi. Notebook'ta bu tablo gösterilsin.

### 5.4 Ön denemelerden notlar (Damla'nın bilgisayarında, depoda değil)

Damla RL'yi yerelde kısaca denedi. Kod depoda yok ama bulgular yol gösterici olabilir:

- **Aşırı yorgunluk cezası 0,15 RL için düşük kaldı.** Bu katsayıyla eğitilen Q-Learning ajanı kondisyonu artırmak için kullanıcıyı sürekli zorladı; 60 günün 8–10'unda aşırı yorgunluk. Ceza **2,0** yapılınca aşırı yorgun gün ~2'ye indi. (`sim.ODUL` değiştirilmedi; RL'de `ExerciseEnv(odul={"asiri_yorgunluk": 2.0})` kullanıldı. Notebook 04'teki karşılaştırmalar varsayılan 0,15 ile.)
- **Sonuç eğitim seed'ine çok bağlı.**
  - Aynı Q-Learning ayarı, yalnızca seed değişince doğrulamada −11 ile −29 arasında puan aldı.
  - Ayarlar (α, γ, bölüm sayısı) arasındaki farklar bu dalgalanmanın içinde kaldı.
  - **Karşılaştırmaları tek eğitimle değil, en az 5 farklı seed'in ortalamasıyla yapın.**
- **DQN'de ödül ölçeği kritik.**
  - Ödül olduğu gibi verilip SmoothL1 (Huber) kayıp fonksiyonu kullanılınca, DQN aşırı yorgunluk cezasını öğrenemedi (aşırı yorgun gün ~5). SmoothL1 büyük hataları kırpıyor; seyrek ama büyük cezalar (bir günde −10, −20) ağa yeterince yansımıyor.
  - **Ödül eğitimde 10'a bölünüp MSE kaybı kullanılınca** DQN, Q-Learning düzeyine çıktı.
  - Daha uzun eğitim (8000 bölüm) tek başına işe yaramadı. Double DQN biraz yardım etti, tek başına yetmedi.
- **Bu ön denemelerde** iki ajan da ortalamada basit kuralın biraz gerisinde kaldı. Sporcu profilinde basit kuraldan iyiydiler.
- Yukarıdaki ayarlar yalnızca **çıkış noktası**; farklı ödül, durum tasarımı ya da algoritma denemek serbest.

### 5.5 Sonra: Streamlit arayüzü ve rapor
- **Streamlit:** Kullanıcı profil seçer, isterse kendi başlangıç değerlerini girer (CTL / ATL / dinlenik ve maks. nabız). Arayüz:
  - günlük öneriyi,
  - yorgunluk / kondisyon / form kartlarını,
  - güvenlik filtresi bir öneriyi değiştirdiyse nedenini

  gösterir.
- **Rapor:** Notebook'lar sunum için yazıldı. Her bölümün sonunda "ne görüyoruz" açıklamaları var; sınırlılıklar notebook'ların sonunda listelendi.

## 6. Nabız modelini kendi kodunda kullanmak

```python
import joblib, pandas as pd
import nabiz_modeli as nm

model = joblib.load("modeller/nabiz_rf.joblib")
# Her satır bir dakika. Gerekli sütunlar:
# adim, adim_5dk, adim_15dk, adim_30dk, adim_60dk   (bu dakikanın ve son 5/15/30/60 dakikanın toplam adımı)
# egzersiz_turu  ("yok", "yuruyus", "kosu", "bisiklet", "diger")
# egzersiz_dakikasi (egzersizin kaçıncı dakikası, yoksa 0), uykuda (0/1), saat (0–23), hafta_sonu (0/1)
# dinlenik_nabiz (kişinin dinlenik nabzı)
nabiz = nm.tahmin_et(model, dakikalar)   # dakika dakika tahmin edilen nabız
```

Model nabzın **dinlenik nabzın ne kadar üstüne çıktığını** tahmin ediyor; `tahmin_et` buna dinlenik nabzı geri ekliyor. Dakikalık nabızdan yükü hesaplamak için `yuk_analizi.trimp_dakika(nabiz, dinlenik, maks, kadin)`.

Simülatör nabız modelini her adımda çağırmıyor. Her aksiyonun nabız eğrisi kalibrasyonda bir kez hesaplanıp `simulator_kalibrasyon.json`'a yazıldı; bu yüzden simülatör hızlı.

## 7. Kendi bilgisayarında çalıştırmak

1. **Paketler:** `pip install -r requirements.txt`. DQN için ayrıca PyTorch: `pip install torch`.
2. **Yalnızca RL üzerinde çalışacaksan veri gerekmez:** `simulator.py` depodaki kalibrasyon dosyasıyla çalışır (Bölüm 5.1).
3. **Hesapları baştan yapmak istersen veri gerekir:**
   - PMData veri setini indir: https://datasets.simula.no/pmdata/
   - `p01` … `p16` klasörlerini ve `participant-overview.xlsx` dosyasını **bu klasörün içine** koy. Ham veri ~3,4 GB olduğu için depoda yok (`.gitignore` dışarıda tutuyor).
   - Komutları şu sırayla çalıştır:
     ```
     python yuk_analizi.py
     python nabiz_modeli.py tablo
     python nabiz_modeli.py egit      (çapraz doğrulama dahil uzun sürer)
     python dogrulama_duzeni.py       (isteğe bağlı, ~1,5 saat)
     ```
   - Notebook'lar ve `.py` dosyaları verileri **bu klasörden** okur. VS Code'da bu klasörü açın; `.vscode/settings.json` notebook'ların çalışma klasörünü buna göre ayarlıyor. `.py` dosyalarını da bu klasörde çalıştırın: `python 05_guvenlik_filtresi.py`
   - Simülatörün kalibrasyonu notebook 04'ü baştan çalıştırınca yeniden üretilir (`modeller/simulator_kalibrasyon.json`). Bunun için `nabiz_modeli.py tablo`'nun ürettiği dakikalık tablo gerekir.
   - Notebook 03 ve 03b'deki uzun denemelerin sonuçları `analiz/` içinde hazır; dosya silinirse notebook hesabı kendisi yapar.

## 8. Uyulan kurallar ve önemli kararlar

- **Kişi bazlı ayrım:**
  - Test kişileri **p07 ve p16**; kalan 14 kişi geliştirme kişisi.
  - Model, ayar ve girdi seçimi bu 14 kişide **7 katlı çapraz doğrulamayla** yapılıyor (her katta 12 kişiyle eğitim, 2 kişide ölçüm); son model bu 14 kişiyle eğitiliyor.
  - **Test kişileri hiçbir eğitimde, ayarda, seçimde ya da simülatör parametresinde kullanılmaz;** yeni bir şey denerken buna dikkat edin.
- **Modelin girdileri yalnızca öneri anında bilinen bilgiler:** adım, egzersiz türü, saat, uyku. Kalori ve önceki dakikanın nabzı kullanılmadı, çünkü simülatörde bunlar henüz bilinmiyor.
- **Maks. nabız:** Ölçülmemiş 3 kişide (p07, p12, p15) Tanaka formülü, 208 − 0,7 × yaş.
- **Dinlenik nabız:**
  - Fitbit'in günlük değerlerinin ortancası; ancak dosya, kişinin nabız verisi olan günlerin en az yarısını kapsıyorsa.
  - Kapsamıyorsa (p04: yalnızca son 35 gün) ya da dosya yoksa (p13): Fitbit uyku skoru dosyası.
  - p12: gündüz uyanık nabzın %5'lik değeri (notebook 01).
- **Modelde kişi bilgisi yok:** Yaş, cinsiyet ve maks. nabız eklemek yeni kişilerde yalnızca küçük ve tutarsız bir iyileşme getirdi; eklenmedi (notebook 03, Bölüm 7).
- **Saatin az takıldığı günler:** Saat günün yarısından azında takılıysa gün "geçersiz" sayılıyor; yükü kişinin ortanca yüküyle dolduruluyor.
- **p12'nin uykusu:** Saati gece takmadığı için Fitbit'te uyku kaydı yok denecek kadar az; simülatörde anketteki uyku süresi kullanılıyor.
- **Bisiklet:** Bisiklette adım olmadığı için nabız modeli zayıf. Simülatördeki bisiklet yükleri gerçek bisiklet seanslarına göre ayarlandı (notebook 04, Bölüm 2).
- **Simülatörün varsayımları:** Motivasyon, tamamlama olasılığı ve risk eşiklerinin bir kısmı veride yok; açıkça tanımlı varsayımlar (`sim.VARSAYIMLAR`, `sim.RISK`, notebook 04 Bölüm 7). Raporda belirtilmeli.

Veri: Thambawita ve ark., *PMData: A sports logging dataset*, ACM MMSys 2020.
