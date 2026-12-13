# 10.7 Optimizasyon
Hasren_RL klasorune optimize.py dosyasini ekleyin. Mevcut q_learning.py ve dqn.py kullanilir. Yeni kutuphane gerekmez.

Kisa test: `.\.venv\Scripts\python.exe optimize.py --agent q --episodes 10 --seeds 43`

Arama: `.\.venv\Scripts\python.exe optimize.py --agent both --episodes 500`

Her ajan icin 5 kombinasyon, 2 egitim tohumu. Mevcut seed 42 modelleri varsayilan komutla degismez. Ayni arama tekrar edilirse kendi ciktilari yeniden yazilir. Secim sadece dogrulama ortalama odulune gore yapilir, esitlikte risk orani kullanilir. Nihai test degildir. Epsilon ve odul katsayilari sabittir. 500 bolumluk secim daha uzun egitimde tekrar dogrulanmalidir.
