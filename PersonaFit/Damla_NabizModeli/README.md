# PersonaFit · Nabız modeli, simülatör ve güvenlik filtresi

PersonaFit, kişiye güvenli egzersiz öneren, pekiştirmeli öğrenme (RL) tabanlı bir prototip. Veri olarak PMData kullanılıyor: 16 kişinin yaklaşık 5 aylık Fitbit (nabız, adım, uyku, egzersiz) ve anket kayıtları.

Bu klasörde veri analizi, nabızdan yorgunluk hesabı, nabız modeli, simülatör ve güvenlik filtresi var. RL ajanları (Q-Learning, DQN) bu simülatörde eğitiliyor.

## Sistem nasıl çalışıyor?

```
ajan bir egzersiz önerir
        │
        ▼
güvenlik filtresi ── riskliyse daha hafif, güvenli bir öneriyle değiştirir
        │
        ▼
nabız modeli ──► dakikalık nabız ──► yük (TRIMP) ──► yorgunluk (ATL), kondisyon (CTL), form (TSB)
        │
        ▼
simülatör ertesi sabahı hesaplar ──► ajan ödül alır ve öğrenir
```

| Kavram | Anlamı |
|---|---|
| **TRIMP** | Bir günün yükü: nabız ne kadar yüksek ve uzunsa o kadar büyük |
| **ATL** | Yorgunluk: son ~7 günün yükü |
| **CTL** | Kondisyon: son ~42 günün yükü |
| **TSB** | Form = CTL − ATL; çok negatifse kişi aşırı yorgun |

## Dosyalar

Anlatım dosyaları iki biçimde var: `notebook/` içindeki `.ipynb` hâllerinde tablolar ve grafikler görünür; aynı adlı `.py` hâllerinde kod aynıdır, açıklamalar yorum satırıdır.

| Dosya | İçerik |
|---|---|
| `01_kesifsel_veri_analizi` | Veriyi tanıma: katılımcılar, eksik kayıtlar, nabız, adım, uyku, anket |
| `02_nabizdan_yorgunluk` | Banister modeli: TRIMP, ATL, CTL, TSB ve anketle doğrulama |
| `03_nabiz_modeli` | Nabız modeli: girdiler, doğrulama, 7 modelin karşılaştırması, test sonuçları |
| `03b_nabiz_modeli_denemeleri` | Nabız modeli için ek denemeler |
| `04_simulator` | 60 günlük simülatör (`ExerciseEnv`): aksiyonlar, profiller, kalibrasyon, ödül |
| `04b_deneme_kisiye_ozel_dinlenik_nabiz` | Ek deneme: kişiye özel dinlenik nabız eğimi |
| `05_guvenlik_filtresi` | Güvenlik filtresi: kurallar, filtreli ve filtresiz karşılaştırma |

| Ortak kod | Ne yapar? |
|---|---|
| `yuk_analizi.py` | Dinlenik ve maks. nabız, günlük yük, ATL / CTL / TSB, anketle ilişki |
| `nabiz_modeli.py` | Nabız modelinin eğitimi ve değerlendirmesi |
| `dogrulama_duzeni.py` | Doğrulama düzenlerinin karşılaştırması |
| `simulator.py` | Simülatör ve güvenlik filtresi |

`analiz/` hesaplanan sonuç tablolarını, `modeller/` eğitilmiş modelleri ve simülatör ayarlarını içerir.

## Ana sonuçlar

- **Yorgunluk hesabı anketle tutarlı:** Önceki günün yükü arttığında sabah bildirilen kas ağrısı 16 kişinin 16'sında, yorgunluk 13'ünde beklenen yönde değişiyor. İlişki küçük ama yönü tutarlı.
- **Nabız modeli (Random Forest):** Eğitimde hiç kullanılmayan iki test kişisinde ortalama hata dakika başına 6,9 atım (R² ≈ 0,69).
- **Güvenlik filtresi:** Kullanıcıya ulaşan riskli öneri oranını denenen her profil ve stratejide %0'a indiriyor.

## Önemli kurallar ve sınırlılıklar

- Test kişileri (p07, p16) hiçbir eğitimde, ayar seçiminde ya da simülatörde kullanılmadı; kalan 14 kişide 7 katlı çapraz doğrulama yapıldı.
- Maks. nabzı ölçülmemiş 3 kişide (p07, p12, p15) Tanaka formülü kullanıldı: 208 − 0,7 × yaş.
- Bisiklette adım olmadığı için bisiklet yükleri gerçek bisiklet seanslarına göre ayarlandı.
- Motivasyon, tamamlama olasılığı ve bazı risk eşikleri veride yok; açıkça tanımlanmış varsayımlardır (notebook 04).
- Sonuçlar simülasyona dayanır; tıbbi öneri değildir.

## Çalıştırma

1. Python 3.12 ile: `pip install -r requirements.txt`
2. **05 ham veri olmadan çalışır:** `python 05_guvenlik_filtresi.py`
3. **Diğerleri için PMData gerekir** (~3,4 GB, depoda yok): https://datasets.simula.no/pmdata/ adresinden indirip `p01`–`p16` klasörlerini ve `participant-overview.xlsx` dosyasını bu klasöre koyun, sonra sırayla:
   ```
   python yuk_analizi.py
   python nabiz_modeli.py tablo
   python nabiz_modeli.py egit
   ```
4. Notebook'lar verileri bu klasörden okur; VS Code'da bu klasörü açın.

Veri: Thambawita ve ark., *PMData: A sports logging dataset*, ACM MMSys 2020.
