# PersonaFit · Nabız modeli ve yük analizi

PersonaFit, kişiye güvenli egzersiz öneren pekiştirmeli öğrenme (RL) tabanlı bir sistem. Veri olarak PMData kullanılıyor: 16 kişinin 5 aylık Fitbit (nabız, adım, uyku, egzersiz) ve anket (yorgunluk, kas ağrısı, uyku…) kayıtları.

Bu klasör projenin **güncellenmiş planını** ve şu ana kadar tamamlanan adımları içerir. Önceki yaklaşım (anketteki yorgunluk puanını doğrudan tahmin etmek) `PersonaFit/Damla/` klasöründe değiştirilmeden duruyor.

---

## 1. Plan neden değişti?

İlk planda denetimli model, anketteki **yorgunluk puanını** tahmin edecekti. Bu üç nedenle bırakıldı:
- **Veri az:** 16 kişide toplam ~1.500 günlük anket var. Bazı kişiler neredeyse her gün aynı puanı ("3") vermiş.
- **Öznel:** Bir kişinin "3"ü başka birinin "3"üyle aynı değil.
- **Simülatörde kullanılamaz:** Simülatörün sorusu *"Bugün 45 dakika koşu önerirsek yarın ne kadar yorgun olur?"* Anket yalnızca geçmişte ne hissedildiğini söyler; yapılmamış bir egzersizin etkisini söyleyemez.

**Yeni yaklaşım:** Yorgunluğu, spor biliminde yerleşik bir formülle (**Banister modeli**) nabızdan hesaplamak. Denetimli model ise bir hareketin nabzı ne kadar yükselteceğini öğreniyor. Anket atılmadı; hesaplanan yorgunluğun gerçekten hissedilenle uyuşup uyuşmadığını **doğrulamak** için kullanılıyor.

## 2. Sistem nasıl çalışıyor?

```
RL ajanı öneri yapar ("30 dk hafif koşu")
        │
        ▼
adım profili ──► [NABIZ MODELİ] ──► dakikalık nabız ──► yük (TRIMP) ──► yorgunluk (ATL), kondisyon (CTL), form (TSB)
                  (notebook 03)                          (notebook 02)
        │
        ▼
güvenlik filtresi ──► simülatör kullanıcının ertesi gününü hesaplar ──► ajan ödül alır ve öğrenir
```

| Kavram | Anlamı |
|---|---|
| **TRIMP** | Bir günün antrenman yükü. Nabız ne kadar yüksekse ve ne kadar uzun sürdüyse o kadar büyük. |
| **ATL** | Yorgunluk: son ~7 günün yükü. Hızlı gelir, hızlı gider. |
| **CTL** | Kondisyon: son ~42 günün yükü. Yavaş gelir, yavaş gider. |
| **TSB** | Form = CTL − ATL. Çok negatifse kişi aşırı yorgun. |

RL ajanının öğreneceği denge: **kondisyonu (CTL) artırmak, ama formu (TSB) çok negatife düşürmemek.**

## 3. Bu klasörde ne var?

### Notebook'lar (bu sırayla okuyun)

| Notebook | İçerik |
|---|---|
| `00_kesifsel_veri_analizi.ipynb` | Veriyi tanıma: katılımcılar, dosyalar, saatin ne kadar takıldığı, eksik ve tekrarlanan kayıtlar, nabız, adım, uyku, anket yapısı. Sonunda **bulgu → karar** tablosu. |
| `01_veri_ve_etiket_sorunu.ipynb` | Anketteki yorgunluk etiketinin neden yetersiz olduğu |
| `02_nabizdan_yorgunluk.ipynb` | Banister modeli: TRIMP, ATL / CTL / TSB nasıl hesaplanıyor ve anketle nasıl doğrulanıyor |
| `02b_dinlenik_nabiz_denemeleri.ipynb` | Dinlenik nabız dosyası olmayan iki kişi (p12, p13) için denenen yöntemler ve son karar |
| `03_nabiz_modeli.ipynb` | Nabız modeli: girdiler, kişi bazlı ayrım ve doğrulama düzeni (12-2-2 mi, 7 katlı mı?), 7 modelin karşılaştırması, hiperparametre seçimi, test sonuçları, çapraz doğrulama, hangi bilginin işe yaradığı |
| `03b_nabiz_modeli_denemeleri.ipynb` | Nabız modeli için yapılan ek denemeler: hedefin seçimi (ezber testi), bütün veri, LightGBM, ek girdiler, kişiye uyarlama |

### Kod

| Dosya | Ne yapar | Ürettiği dosyalar |
|---|---|---|
| `yuk_analizi.py` | Her kişinin dinlenik / maks. nabzı, günlük TRIMP, ATL / CTL / TSB, anketle korelasyon | `analiz/gunluk_yuk.csv`, `katilimci_parametreleri.csv`, `korelasyon_sonuclari.csv` |
| `analiz_grafikleri.py` | Özet grafikler | `analiz/grafik_*.png` |
| `nabiz_modeli.py` | `tablo`: dakikalık eğitim tablosu · `egit`: ayar seçimi (7 katlı CV), son model, test, ablation | `modeller/*.joblib`, `analiz/nabiz_*.csv` |
| `dogrulama_duzeni.py` | 12-2-2, 7 katlı ve 14 katlı doğrulama düzenlerinin karşılaştırması (~1,5 saat) | `analiz/nabiz_dogrulama_duzeni.csv` |

`analiz/` ve `modeller/` içindeki sonuçlar depoda hazır; notebook'lar hiçbir şey yeniden hesaplamadan okunabilir.

## 4. Durum

| # | Adım | Durum |
|---|---|---|
| 1 | Veri analizi (EDA) | ✅ notebook 00 |
| 2 | Nabızdan yorgunluk hesabı (Banister) ve anketle doğrulama | ✅ notebook 01, 02, 02b |
| 3 | Nabız modeli (Random Forest + Ridge) | ✅ notebook 03 |
| 4 | Simülatör (Gymnasium) | 🟡 hazır, bu klasöre henüz eklenmedi |
| 5 | Güvenlik filtresi | ⬜ sırada |
| 6 | RL ajanları (Q-Learning, DQN) | ⬜ |
| 7 | Streamlit arayüzü | ⬜ |
| 8 | Rapor ve sunum | ⬜ |

**Şu ana kadarki ana sonuçlar:**
- Nabızdan hesaplanan yorgunluk anketle tutarlı: dünkü yük arttığında ertesi sabah kas ağrısı artıyor (**16 kişinin 16'sında** aynı yönde), yorgunluk da artıyor (16 kişinin 13'ünde).
- Nabız modeli (Random Forest), **hiç görmediği iki test kişisinde** nabzı dakika başına ortalama **6,9 atım** hatayla tahmin ediyor (R² ≈ 0,69). Tahminlerin %79'u gerçeğe ±10 atım yakın. 14 kişide 7 katlı çapraz doğrulamada kişi başına 7,3 ± 1,2.
- 7 model karşılaştırıldı (Ridge, Random Forest, Extra Trees, HistGradientBoosting, LightGBM, yapay sinir ağı, KNN). İlk beşi neredeyse aynı (~7,2–7,3); Random Forest, simülatör için en önemli olan **egzersiz sırasındaki** hatada en iyisi.

## 5. Sonraki adımlar

### Adım 4 · Simülatör (`ExerciseEnv`)
Damla'nın bilgisayarında hazır (notebook 04 ve `simulator.py`); kontrol edildikten sonra bu klasöre eklenecek. Kısaca:
- Gymnasium uyumlu, 60 günlük sanal kullanıcı. Her gün ajan bir öneri yapıyor, simülatör ertesi sabahı hesaplıyor.
- **8 aksiyon:** dinlen, hafif / tempolu yürüyüş, hafif / orta bisiklet, hafif / yoğun koşu, uzun koşu.
- **3 profil:** az aktif, orta, sporcu. Gerçek kişilerin kondisyonuna (CTL) göre oluşturuldu.
- **Ödül:** kondisyon artışı (katsayı 2,0) + egzersizi tamamlama (0,3) − aşırı yorgunluk ve riskli öneri cezaları.
- Bisiklette model zayıf (adım yok); bu yüzden bisiklet tahminleri gerçek bisiklet seanslarına göre ayarlandı.

### Adım 5 · Güvenlik filtresi (künye 9.6)
Ajanın önerisi kullanıcıya gitmeden önce kurallarla kontrol edilecek. Tehlikeli öneriler engellenip daha hafif bir öneriyle değiştirilecek. Planlanan kurallar:
- Tahmin edilen tepe nabız, kişinin maks. nabzının **%90'ını** aşıyorsa öneri riskli.
- Form (TSB) çok negatifse yoğun öneri engellenir.
- Maks. nabzı ölçülmemiş, formülle tahmin edilmiş kişilerde (p07, p12, p15) formülün hata payı var. Simülatörde bu kişilerin maks. nabzına **±9 atımlık belirsizlik** eklenecek, böylece filtre bu belirsizliğe karşı da sınanmış olacak.
- **Değerlendirme:** Aynı ajan filtreli ve filtresiz çalıştırılıp karşılaştırılacak (riskli öneri oranı, toplam ödül).

### Adım 6 · RL ajanları
- **Q-Learning:** Durum (ATL, CTL, TSB, uyku…) birkaç aralığa bölünerek tablo halinde öğrenilir.
- **DQN:** Sinir ağıyla öğrenir. PyTorch kurulması gerekiyor.
- **Karşılaştırma ölçütleri (baseline):** rastgele öneri ve basit kural ("yorgunsa dinlen, dinçse koş").
- **Ölçütler (künye 7.2):** toplam ödül, kondisyon kazanımı, aşırı yorgun gün sayısı, riskli öneri oranı, tamamlama oranı. Her profil için aynı 30 sanal kullanıcı (aynı seed'ler) kullanılmalı ki karşılaştırma adil olsun.

### Adım 7 · Streamlit arayüzü
Kullanıcı profil seçer; arayüz günlük öneriyi, yorgunluk / kondisyon / form kartlarını ve güvenlik filtresi bir öneriyi değiştirdiyse nedenini gösterir.

### Adım 8 · Rapor ve sunum
Notebook'lar sunum için yazıldı; her bölümün sonunda "ne görüyoruz" açıklamaları ve olası sorulara cevaplar var. Rapora girecek sınırlılıklar notebook'ların sonunda listelendi.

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

## 7. Kendi bilgisayarında çalıştırmak

1. **Veri:** PMData veri setini indir: https://datasets.simula.no/pmdata/. `p01` … `p16` klasörlerini ve `participant-overview.xlsx` dosyasını **bu klasörün içine** koy. Ham veri ~3,4 GB olduğu için depoda yok (`.gitignore` dışarıda tutuyor).
2. **Paketler:** `pip install -r requirements.txt`
3. **Notebook'ları açmak için** bir şey çalıştırmak gerekmez. Hesapları baştan yapmak istersen, sırasıyla:
   ```
   python yuk_analizi.py
   python analiz_grafikleri.py
   python nabiz_modeli.py tablo
   python nabiz_modeli.py egit      (çapraz doğrulama dahil uzun sürer)
   python dogrulama_duzeni.py       (isteğe bağlı, ~1,5 saat)
   ```
   Notebook 03 ve 03b'deki uzun denemelerin sonuçları `analiz/` içinde hazır; dosya silinirse notebook hesabı kendisi yapar.

## 8. Uyulan kurallar ve önemli kararlar

- **Kişi bazlı ayrım:** Test **p07 ve p16**; kalan 14 kişi geliştirme kişisi. Model, ayar ve girdi seçimi bu 14 kişide **7 katlı çapraz doğrulamayla** yapılıyor (her katta 12 kişiyle eğitim, 2 kişide ölçüm); son model bu 14 kişiyle eğitiliyor. 2 kişilik tek doğrulama kümesi (12-2-2) seçimi tek bir kişiye (p12) bağlı bıraktığı için kullanılmadı (notebook 03, Bölüm 3). **Test kişileri hiçbir eğitimde, ayarda ya da seçimde kullanılmaz;** yeni bir şey denerken buna dikkat edin.
- **Modelin girdileri yalnızca öneri anında bilinen bilgiler:** adım, egzersiz türü, saat, uyku. Kalori ve önceki dakikanın nabzı kullanılmadı, çünkü simülatörde bunlar henüz bilinmiyor.
- **Maks. nabız:** Ölçülmemiş 3 kişide (p07, p12, p15) Tanaka formülü, 208 − 0,7 × yaş.
- **Dinlenik nabız:** Fitbit'in günlük değerlerinin ortancası; ancak dosya, kişinin nabız verisi olan günlerin en az yarısını kapsıyorsa. Kapsamıyorsa (p04: yalnızca son 35 gün) ya da dosya yoksa (p13) Fitbit uyku skoru dosyası; p12 için gündüz uyanık nabzın %5'lik değeri (notebook 00 ve 02b).
- **Modelde kişi bilgisi yok:** Yaş, cinsiyet ve maks. nabız eklemek yeni kişilerde yalnızca küçük ve tutarsız bir iyileşme getirdi; eklenmedi (notebook 03, Bölüm 7).
- **Saatin az takıldığı günler:** Saat günün yarısından azında takılıysa gün "geçersiz" sayılıyor; yükü kişinin ortanca yüküyle dolduruluyor.
- **p12'nin uykusu:** Saati gece takmadığı için Fitbit'te uyku kaydı yok denecek kadar az; simülatörde anketteki uyku süresi kullanılıyor.

Veri: Thambawita ve ark., *PMData: A sports logging dataset*, ACM MMSys 2020.
