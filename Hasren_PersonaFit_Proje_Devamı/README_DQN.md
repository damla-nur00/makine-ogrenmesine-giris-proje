# PersonaFit DQN
Bu üç dosyayı mevcut Hasren_RL klasörüne ekleyin. q_learning.py ve mevcut .venv korunmalıdır. Damla dosyaları değiştirilmez.
PowerShell (Hasren_RL içinde):

    .\.venv\Scripts\python.exe -m pip install -r requirements_dqn.txt
    .\.venv\Scripts\python.exe dqn.py --episodes 10
    .\.venv\Scripts\python.exe dqn.py --episodes 1000

Her komut sıfırdan eğitim başlatır. Sonuçlar bölüm sayısına göre ayrı dizinlere kaydedilir. CPU kullanılır. Q-Learning ile aynı ortam ve doğrulama seed'leri kullanılır. Eğitilmemiş DQN rastgele ağı temsil eder, Random baseline değildir. Nihai test daha sonra yapılmalıdır. Gözlemler ortamın sabit sınırlarıyla ölçeklenir; gerçek tıbbi güvenlik iddiası yoktur.
