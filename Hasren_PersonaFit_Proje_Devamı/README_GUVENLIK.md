# 10.6 Güvenlik deneyleri
Hasren_RL içine iki dosyayı kopyalayın. Önceki modelleri koruyun.
PowerShell: `.\.venv\Scripts\python.exe guvenlik_deneyleri.py --repeats 2`
Tam deney: `.\.venv\Scripts\python.exe guvenlik_deneyleri.py`
Model yolları farklıysa --q ve --dqn ile belirtin. Eğitim yapılmaz.
30 seed x 3 profil x 4 ajan x 2 filtre = 720 bölüm. Seed 100000–100029 doğrulama içindir, nihai test değildir. Aynı seed başlangıç koşullarını eşler; farklı aksiyonlar sonraki durumları değiştirebilir. Rule-Based kendi risk kontrolünü korur; yalnızca ortak dış filtre kapatılır. Farklar filtreli eksi filtresiz olarak hesaplanır. Risk oranları 0–1 aralığındadır. Klinik güvenlik kanıtı değildir.
