# PersonaFit – Random ve Rule-Based
Dosyaları mevcut Hasren_RL klasörüne ekleyin. q_learning.py ve Damla_NabizModeli korunmalıdır. Yeni kütüphane gerekmez.
PowerShell: `.\.venv\Scripts\python.exe baseline.py`
Her yöntem üç profil ve 30 doğrulama seed'i (100000–100029) ile değerlendirilir. Q-Learning ve DQN ile aynı environment() kullanılır. Nihai test seed'leri kullanılmaz.
Rule-Based eşikleri yeni deneysel varsayımlardır: TSB < -20, uyku < 5 veya motivasyon < .25 ise dinlenme; düşük toparlanma, uyku < 6, nabız sapması > 5 veya iki zor gün varsa hafif egzersiz; iyi toparlanma ve yüksek CTL durumunda yüksek yoğunluk da aday olabilir. Riskli adaylar elenir; kalanlar arasından beklenen yükü CTL hedefine en yakın olan seçilir. Her iki politika da mevcut güvenlik filtresinden geçer. Tıbbi öneri değildir.
Çıktılar sonuclar/baseline_validation altında tutulur. Aynı komut yeniden çalıştırılırsa yalnızca bu klasördeki aynı adlı çıktılar yenilenir.
