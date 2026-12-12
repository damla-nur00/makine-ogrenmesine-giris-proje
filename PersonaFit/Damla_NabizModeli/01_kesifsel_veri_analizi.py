# 01 · Keşifsel veri analizi (EDA)
# ================================
#
# Veri seti: PMData
# -----------------
# PMData (Simula Research Laboratory), 16 katılımcının yaklaşık 5 aylık (Kasım 2019 – Mart 2020)
# kaydını içerir. Üç kaynaktan gelir:
#
# | Kaynak | Ne içerir | Sıklık |
# |---|---|---|
# | Fitbit Versa 2 (akıllı saat) | Nabız, adım, mesafe, kalori, uyku, egzersiz | Nabız 5–15 saniyede bir, adım/kalori dakikada bir |
# | PMSys (telefon uygulaması) | Sabah wellness anketi (yorgunluk, hazır olma, uyku kalitesi, kas ağrısı, stres, ruh hali), antrenman zorluğu (sRPE), sakatlık | Günde en fazla 1 |
# | Google Forms | Öğün, kilo, sıvı, alkol | Günde en fazla 1 |
#
# Bu notebook'ta
# --------------
#
#
# | Bölüm | Soru |
# |---|---|
# | 1 | Katılımcılar kim? |
# | 2 | Hangi dosyalar var, ne kadar kayıt var? |
# | 3 | Saat ne kadar takılmış? (zaman kapsamı) |
# | 4 | Eksik veri: neden bazı satırlarda yalnızca kalori var? |
# | 5 | Tekrarlanan kayıtlar |
# | 6 | Nabız |
# | 7 | Adım |
# | 8 | Adım ile nabız ilişkisi |
# | 9 | Egzersizler |
# | 10 | Uyku |
# | 11 | Öz bildirim (anket) kapsamı |
# | 12 | Özet: bulgular → kararlar |


# %%
import sys
sys.stdout.reconfigure(encoding="utf-8")   # Türkçe karakterler için


def goster(tablo):
    """Tabloyu (ya da değeri) ekrana yazdırır."""
    if tablo is None:
        return
    print(tablo.to_string() if hasattr(tablo, "to_string") else tablo)
    print()


import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

MAVI, TURUNCU, GRI, GRI_BAR, YESIL = "#257de0", "#f47230", "#666666", "#c9d6e3", "#00b894"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.edgecolor": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "xtick.color": GRI, "ytick.color": GRI, "axes.labelcolor": GRI,
})
KISILER = [f"p{i:02d}" for i in range(1, 17)]

def oku(pid, ad):
    yol = Path(pid) / "fitbit" / ad
    if not yol.exists():
        return None
    with open(yol, encoding="utf-8-sig") as h:
        return json.load(h)


# 1. Katılımcılar
# ---------------
#
# Profil bilgileri `participant-overview.xlsx` dosyasından geliyor. A/B sütunu bir kişilik tipi
# (veri setinin makalesi, Bölüm 2.3): A tipi erken kalkan (muhtemelen erken de yatan), B tipi geç
# kalkan kişi. Aktivite ya da antrenman düzeyiyle ilgisi olmadığından projede kullanmadık.


# %%
ov = pd.read_excel("participant-overview.xlsx", header=1).iloc[:, :6]
ov.columns = ["kişi", "yaş", "boy (cm)", "cinsiyet", "A/B", "maks. nabız (ölçülen)"]
ov = ov[ov["kişi"].isin(KISILER)].set_index("kişi")
# Excel hucrelerinde gorunmez bosluklar var (ör. p06 "male\xa0", p12'nin maks. nabzi bosluk): temizleniyor
ov["cinsiyet"] = ov["cinsiyet"].astype(str).str.replace("\xa0", "").str.strip().str.lower().map({"male": "erkek", "female": "kadın"})
ov["maks. nabız (ölçülen)"] = pd.to_numeric(ov["maks. nabız (ölçülen)"], errors="coerce")
goster(ov)


# %%
print(f"{len(ov)} katılımcı · {(ov['cinsiyet'] == 'erkek').sum()} erkek, {(ov['cinsiyet'] == 'kadın').sum()} kadın")
print(f"Yaş: {ov['yaş'].min()}–{ov['yaş'].max()} (ortanca {ov['yaş'].median():.0f})")
print(f"Maks. nabız ölçülmemiş kişi: {ov['maks. nabız (ölçülen)'].isna().sum()} → {', '.join(ov.index[ov['maks. nabız (ölçülen)'].isna()])}")


# - Küçük ve çeşitli bir grup: 16 kişi (13 erkek, 3 kadın), yaş 23–60. Kişiler arası fark büyük
#   olacak. Bu yüzden veriyi kişi bazında ayırdık (14 geliştirme + 2 test; seçimler 7 katlı çapraz
#   doğrulamayla).
# - Maks. nabız 3 kişide ölçülmemiş (p07, p12, p15). `participant-overview.xlsx` dosyasında bu üç
#   kişinin hücresi boş.
#   - Neden gerekli? Maks. nabız, TRIMP hesabındaki nabız rezervi oranının (HRr) paydasında var: HRr
#     = (nabız − dinlenik) / (maks − dinlenik). Maks. nabız bilinmeden bir dakikanın ne kadar yorucu
#     olduğu hesaplanamıyor (notebook 02, Bölüm 2.1).
#   - Ne yapıldı? Yaşa dayalı Tanaka formülü kullanıldı: maks. nabız = 208 − 0,7 × yaş (Tanaka ve
#     ark., 2001).
#
#   | Kişi | Yaş | Tanaka ile maks. nabız |
#   |---|---|---|
#   | p07 | 26 | 208 − 0,7 × 26 = 189,8 |
#   | p12 | 27 | 208 − 0,7 × 27 = 189,1 |
#   | p15 | 54 | 208 − 0,7 × 54 = 170,2 |


# Tanaka formülü diğer kişilerde ne kadar tutuyor?
# ------------------------------------------------
# Maks. nabzı bilinen 13 kişide formülün sonucunu dosyadaki değerle karşılaştırıyoruz. Formül bu
# kişilerde de iyi sonuç veriyorsa, eksik üç kişi için de güvenilir demektir.


# %%
param = pd.read_csv("analiz/katilimci_parametreleri.csv").set_index("participant_id")
bilinen = param[param["maks_nabiz_kaynak"] == "beyan"]
tk = pd.DataFrame({"yaş": bilinen["yas"], "dosyadaki maks. nabız": bilinen["maks_nabiz"],
                   "Tanaka (208 − 0,7 × yaş)": 208 - 0.7 * bilinen["yas"]})
tk["fark (Tanaka − dosya)"] = tk["Tanaka (208 − 0,7 × yaş)"] - tk["dosyadaki maks. nabız"]
tk = tk.reindex(tk["fark (Tanaka − dosya)"].abs().sort_values().index)
fark = tk["fark (Tanaka − dosya)"]
print(f"Ortalama mutlak fark: {fark.abs().mean():.1f} atım")
print(f"Ortalama sapma (Tanaka − dosya): {fark.mean():+.1f} atım  ")
goster(tk.round(1))


# - Bu sonuç literatürle uyumlu: yaş formülleri grup ortalamasında iyi çalışır, ama aynı yaştaki
#   kişiler arasında ±10 atım civarında fark olabilir.
#
# Formül 10 atım yanılırsa ne olur? (duyarlılık analizi)
# ------------------------------------------------------
# Formülün p07, p12 ve p15'te de ~10 atım yanılmış olabileceğini kabul edip, bu üç kişinin toplam
# yükünün (TRIMP) ne kadar değişeceğini hesaplıyoruz.


# %%
import yuk_analizi as ya
dk = pd.read_pickle("analiz/dakikalik_tablo.pkl")[["participant_id", "nabiz"]]
satir = []
for p in ["p07", "p12", "p15"]:
    n, r = dk.loc[dk["participant_id"] == p, "nabiz"].to_numpy(), param.loc[p]
    kadin = r["cinsiyet"] == "kadin"
    yuk = lambda maks: ya.trimp_dakika(n, r["dinlenik_nabiz"], maks, kadin).sum()
    taban = yuk(r["maks_nabiz"])
    satir.append({"kişi": p, "Tanaka maks. nabız": r["maks_nabiz"],
                  "10 atım düşük olsaydı: TRIMP değişimi": f"{100 * (yuk(r['maks_nabiz'] - 10) / taban - 1):+.0f}%",
                  "10 atım yüksek olsaydı: TRIMP değişimi": f"{100 * (yuk(r['maks_nabiz'] + 10) / taban - 1):+.0f}%"})
del dk
goster(pd.DataFrame(satir).set_index("kişi"))


# - Etki küçük değil: maks. nabızdaki 10 atımlık hata, toplam yükü %20–35 değiştirebiliyor.
# - Etkilemedikleri: Hata kişinin bütün günlerini aynı oranda büyütüp küçültüyor. Kişinin kendi
#   içindeki "hangi gün daha yorgun" sıralaması değişmiyor. Notebook 02'deki kişi içi doğrulama bu
#   yüzden etkilenmiyor.
# - Etkileyebilecekleri: Kişinin mutlak kondisyon seviyesi (CTL) ve simülatördeki profili:
#   - p12 (CTL ≈ 67, "orta"): −%25 ile +%35 arası değişimle CTL ~50–90 arasına kayabilir. "Az aktif"
#     ve "sporcu" sınırlarına yakın; profili belirsiz.
#   - p15 (CTL ≈ 119): her durumda "sporcu" kalıyor.
#
# Bu durum notebook 04'te sınırlılık olarak not edildi.


# 2. Dosyalar ve kayıt sayıları
# -----------------------------
#
# Her katılımcının `fitbit/` klasöründeki dosya bilgileri


# %%
DOSYALAR = ["steps.json", "calories.json", "distance.json", "exercise.json", "sleep.json", "resting_heart_rate.json",
            "lightly_active_minutes.json", "time_in_heart_rate_zones.json"]
satir = []
for p in KISILER:
    r = {"kişi": p}
    hr = Path(p) / "fitbit" / "heart_rate.json"
    r["heart_rate.json (MB)"] = round(hr.stat().st_size / 1e6) if hr.exists() else "YOK"
    for d in DOSYALAR:
        v = oku(p, d)
        r[d.replace(".json", "")] = len(v) if v is not None else "YOK"
    for d in ("wellness.csv", "srpe.csv", "injury.csv"):
        yol = Path(p) / "pmsys" / d
        r[d.replace(".csv", "")] = len(pd.read_csv(yol)) if yol.exists() else "YOK"
    satir.append(r)
dosya = pd.DataFrame(satir).set_index("kişi")
goster(dosya)


# Bulgu → karar:
# - p12'de `resting_heart_rate` ve `lightly_active_minutes`, p13'te `resting_heart_rate` dosyası
#   yok; p08'de sakatlık dosyası yok. p12 ve p13'ün dinlenik nabzı bu yüzden başka kaynaklardan
#   bulundu:
#   - p13: Fitbit'in uyku skoru dosyası (`sleep_score.csv`) her gece için Fitbit'in dinlenik nabız
#     değerini de içeriyor. p13'ün 47 gecesinin ortancası: 57,0 atım/dk.
#   - p12: Bu dosyada yalnızca 1 gecesi var. Bu yüzden her gün için 07:00–23:00 arası, uyku
#     dışındaki dakikaların %5'lik değeri bulundu ve günlerin ortancası alındı: 64,8 atım/dk. Bu
#     yöntem, Fitbit değeri bilinen 12 kişide Fitbit'e ortalama ~1,4 atım yakın çıktı.
#
#   *Hangi adımda?* Notebook 02'nin Bölüm 2.2 sonundaki notta özetleniyor; yöntemin nasıl seçildiği
#    ve önce denediğimiz yöntem (günün tüm dakikalarının %5'i) aşağıdaki "Dinlenik nabız: p12 ve p13
#    için denediğimiz yöntemler" bölümünde. Hesabı yapan kod `yuk_analizi.py` içindeki `resting_hr`
#    fonksiyonu; sonuç `analiz/katilimci_parametreleri.csv` dosyasında `dinlenik_nabiz_kaynak`
#    sütununda işaretli. Diğer 14 kişinin 13'ünde Fitbit'in kendi günlük dinlenik nabız değerlerinin
#    ortancası kullanıldı. p04'te Fitbit dosyası verinin yalnızca son ayını kapsadığı için uyku
#    skoru dosyası kullanıldı (aşağıdaki inceleme).
# - p08'in sakatlık dosyasının olmaması bir şeyi etkilemiyor; sakatlık raporları modellerde
#   kullanılmadı.
# - Adım ve kalori dosyaları dakikalık. Ama kalori kayıt sayısı adım kayıt sayısından fazla; bir
#   sonraki bölümde nedenine bakılıyor.
# - p14'ün kalori dosyası daha kısa (129.600 dakika = 90 gün), diğerlerininki ~152 gün.
# - p12'nin yalnızca 8 uyku kaydı var (diğerlerinde 57–188). Bölüm 10'da bunun sonucuna bakılıyor.
# - Egzersiz, uyku ve anket kayıt sayıları kişiden kişiye çok değişiyor.


# Veri eksiksiz okundu mu?
# ------------------------
# Saatten gelen ham nabız ölçümlerini (5–15 saniyede bir) sayıp PMData makalesindeki sayıyla
# karşılaştırıyoruz. Aynı tabloda, ilk planda yorgunluk modelinin eğitileceği wellness anketi
# satırları da var.


# %%
satirlar = []
for p in sorted(Path(".").glob("p[0-9][0-9]")):
    nabiz = len(json.load(open(p / "fitbit/heart_rate.json")))
    adim_dk = len(json.load(open(p / "fitbit/steps.json")))
    wellness = len(pd.read_csv(p / "pmsys/wellness.csv"))
    satirlar.append({"katılımcı": p.name, "nabız ölçümü (5 sn)": nabiz,
                     "adım (dakika)": adim_dk, "wellness anketi (gün)": wellness})
ozet = pd.DataFrame(satirlar).set_index("katılımcı")
ozet.loc["TOPLAM"] = ozet.sum()
goster(ozet)


# Okuma: Saatten gelen veri milyonlarca satır. Toplam nabız ölçümü 20.991.392; bu sayı PMData
# makalesinde verilen sayıyla birebir aynı, yani veriyi eksiksiz okuduğumuzu gösteriyor. Öz
# bildirimli wellness anketi ise toplamda yalnızca ~1750 gün. Künyedeki ilk plan, yorgunluk tahmin
# modelini bu ~1750 satırlık anket verisiyle eğitmekti (Bölüm 11).


# Dinlenik nabız: p12 ve p13 için denediğimiz yöntemler
# -----------------------------------------------------
#
# Sorun: TRIMP hesabı ve nabız modeli için her kişinin dinlenik nabzı gerekiyor. 14 kişide Fitbit'in
# günlük dinlenik nabız dosyası (`resting_heart_rate.json`) var. p12 ve p13'te bu dosya yok.
#
#
#
# | | İlk yöntem (deneme) | Son karar |
# |---|---|---|
# | p13 | Tüm gün %5 → 52,8 | Fitbit uyku skoru dosyası → 57,0 |
# | p12 | Tüm gün %5 → 65,0 | Gündüz uyanık %5 → 64,8 |
#
# > Kural: Yöntem seçimi için Fitbit değeri bilinen kişiler kullanıldı. Test kişileri (p07, p16)
#   seçimlerde kullanılmadı; geriye 12 kişi kalıyor.


# %%
import yuk_analizi as ya
tablo = pd.read_pickle("analiz/dakikalik_tablo.pkl")[["participant_id", "zaman", "nabiz", "saat", "uykuda", "adim_15dk"]]
tablo["gun"] = tablo["zaman"].dt.normalize()

def fitbit_dinlenik(p):
    v = [r["value"]["value"] for r in json.load(open(f"{p}/fitbit/resting_heart_rate.json")) if r["value"]["value"] > 0]
    return float(np.median(v))

TEST = json.load(open("modeller/nabiz_modeli_bilgi.json"))["ayrim"]["test"]
SECIM = [p for p in KISILER if Path(f"{p}/fitbit/resting_heart_rate.json").exists() and p not in TEST]
fitbit = pd.Series({p: fitbit_dinlenik(p) for p in SECIM})
print("Yöntem seçiminde kullanılan kişiler:", ", ".join(SECIM))


# 1. İlk yöntem: günün tüm dakikalarının %5'i
# -------------------------------------------
#
# Fikir: Günün en sakin anlarındaki nabız, dinlenik nabza yakındır.
# 1. Her gün için, o günün dakikalık nabızları küçükten büyüğe sıralanıyor.
# 2. %5'lik değer bulunuyor: nabızların yalnızca %5'inin altında kaldığı değer.
# 3. Bütün günlerin bu değerlerinin ortancası alınıyor.
#
# Örnek: p13, 17 Kasım 2019
# -------------------------


# %%
d = tablo[(tablo["participant_id"] == "p13") & (tablo["gun"] == "2019-11-17")]
s = np.sort(d["nabiz"].to_numpy())
p5 = np.quantile(s, 0.05)
print(f"O gün {len(s)} dakika kayıt var.")
print("En düşük 10 dakika:", ", ".join(f"{x:.1f}" for x in s[:10]))
print(f"%5'lik değer ({int(len(s) * 0.05)}. sıradaki dakika civarı): {p5:.1f}   |   günün ortalaması: {s.mean():.1f}   |   en düşük: {s.min():.1f}")
saatler = d.loc[d["nabiz"] <= p5, "saat"].value_counts().sort_index()
print("Bu en düşük %5'lik dakikaların saatleri:", ", ".join(f"{h:02d}:00 ({n} dk)" for h, n in saatler.items()))


# Günün en düşük %5'lik dakikaları gece 3 ile sabah 7 arasında ve hepsi uyku kaydının içinde. Tek
# bir en düşük dakika yerine %5'lik değerin alınmasının nedeni, tek bir ölçüm hatasından ya da çok
# kısa bir andan etkilenmemek.


# 2. Kontrol: ilk yöntem Fitbit'in değerine yakın mı?
# ---------------------------------------------------
#
# Fitbit dosyası olan 12 kişide (test kişileri hariç) ilk yöntemi uyguluyoruz:


# %%
def tum_gun(sec, q, min_dk=300):
    g = sec.groupby(["participant_id", "gun"])["nabiz"]
    v = g.quantile(q)[g.size() >= min_dk]
    return v.groupby(level=0).median()

t12 = tablo[tablo["participant_id"].isin(SECIM)]
eski = tum_gun(t12, 0.05).reindex(SECIM)
k = pd.DataFrame({"Fitbit": fitbit, "ilk yöntem (tüm gün %5)": eski})
k["fark"] = k.iloc[:, 1] - k["Fitbit"]
print(f"12 kişinin {(k['fark'] < 0).sum()}'sinde ilk yöntem Fitbit'ten DÜŞÜK. Ortalama fark: {k['fark'].mean():+.1f} atım")

fig, ax = plt.subplots(figsize=(9, 3.6))
sira = k.sort_values("Fitbit").index
y = np.arange(len(sira))
for yi, p in zip(y, sira):
    ax.plot([k.loc[p, "ilk yöntem (tüm gün %5)"], k.loc[p, "Fitbit"]], [yi, yi], color=GRI_BAR, lw=3, zorder=1)
ax.scatter(k.loc[sira, "Fitbit"], y, color=MAVI, s=45, zorder=2, label="Fitbit'in değeri")
ax.scatter(k.loc[sira, "ilk yöntem (tüm gün %5)"], y, color=TURUNCU, s=45, zorder=2, label="ilk yöntem")
ax.set_yticks(y, sira); ax.grid(axis="y", visible=False); ax.set_xlabel("dinlenik nabız (atım/dk)")
ax.legend(frameon=False, loc="lower right"); ax.set_title("İlk yöntem her kişide Fitbit'ten düşük çıkıyor")
plt.tight_layout(); plt.show()


# %%
k.columns = ["Fitbit'in değeri (resting_heart_rate.json ortancası)", "ilk yöntem (tüm gün %5)", "fark (ilk yöntem − Fitbit)"]
goster(k.sort_values(k.columns[0]).round(1))


# İlk yöntem 12 kişinin hepsinde Fitbit'in değerinden düşük, ortalama ~6 atım.
#
# Fitbit dinlenik nabzı nasıl hesapladığını tam olarak yayımlamıyor. Ama bizim verimiz nedeni
# gösteriyor: İlk yöntem günün en düşük %5'ini aldığı için neredeyse yalnızca uyku sırasındaki
# nabızları yakalıyor (yukarıdaki p13 örneğinde hepsi uykudaydı). Uykuda nabız daha düşük olduğu
# için sonuç da düşük çıkıyor. Dinlenik nabız ise genellikle *uyanıkken, dinlenme hâlinde* ölçülen
# nabız olarak tanımlanır. Nitekim gece verisi kullanmayan gündüz uyanık yöntem, Fitbit'e çok daha
# yakın çıkıyor (aşağıda).
#
#
# 3. Alternatif yöntemler
# -----------------------
# Aynı 12 kişide farklı yöntemleri deniyoruz:
# - Tüm gün, farklı yüzdelikler: %5 yerine %10, %20, %25…
# - Sabah saatleri: Sabah uyanıkken (ya da uyanık ve hareketsizken) nabzın ortancası.
# - Gündüz uyanık: Yalnızca 07:00–23:00 arası, uyku kaydı dışındaki dakikalar.


# %%
def gunduz(sec, q, min_dk=300):
    s = sec[(sec["saat"] >= 7) & (sec["saat"] < 23) & (sec["uykuda"] == 0)]
    return tum_gun(s, q, min_dk)

def sabah(sec, a, b, hareketsiz):
    s = sec[(sec["saat"] >= a) & (sec["saat"] < b) & (sec["uykuda"] == 0)]
    if hareketsiz:
        s = s[s["adim_15dk"] == 0]
    g = s.groupby(["participant_id", "gun"])["nabiz"]
    v = g.median()[g.size() >= (10 if hareketsiz else 30)]
    return v.groupby(level=0).median()

YONTEMLER = {
    **{f"tüm gün %{q}": (lambda s, q=q: tum_gun(s, q / 100)) for q in (5, 10, 15, 20, 25, 30)},
    "sabah 06–09 uyanık, ortanca": lambda s: sabah(s, 6, 9, False),
    "sabah 06–09 uyanık + hareketsiz, ortanca": lambda s: sabah(s, 6, 9, True),
    **{f"gündüz (07–23) uyanık %{q}": (lambda s, q=q: gunduz(s, q / 100)) for q in (2, 5, 10, 25)},
}
satir = []
for ad, f in YONTEMLER.items():
    fark = f(t12).reindex(SECIM) - fitbit
    satir.append({"yöntem": ad, "Fitbit'ten ortalama uzaklık": fark.abs().mean(), "sapma (ortalama fark)": fark.mean(),
                  "en büyük uzaklık": fark.abs().max()})
yontem = pd.DataFrame(satir).set_index("yöntem").sort_values("Fitbit'ten ortalama uzaklık")
goster(yontem.round(2))


# - Tüm gün %25 ve gündüz uyanık %5 Fitbit'e en yakın yöntemler (~1,4 atım).
# - İlk yöntem (tüm gün %5) sıralamanın altlarında; hep düşük.
# - Sabah saatleri işe yaramıyor: Sabah insanlar kalkıyor, hazırlanıyor; hareketsiz anlarda bile
#   nabız dinlenik seviyenin üstünde.
#
# 4. Önemli ayrıntı: saat gece takılmış mı?
# -----------------------------------------
# "Tüm gün" yöntemleri günün bütün dakikalarını kullanıyor. Saat gece takılıysa en düşük dakikalar
# uykudan, takılı değilse gündüzden geliyor. Yani aynı yöntem, kişiye göre farklı bir şey ölçüyor.
# p12 ve p13'e bakalım:


# %%
gece = tablo.assign(gece=(tablo["saat"] >= 1) & (tablo["saat"] < 5)).groupby("participant_id")[["gece", "uykuda"]].mean()
gece.columns = ["gece 01–05 arası ölçülen dakika oranı", "uyku kaydı içindeki dakika oranı"]
goster(gece.loc[["p01", "p06", "p09", "p12", "p13"]].round(3))


# - p13 saati gece takıyor (diğer kişilerle aynı oranlar).
# - p12 saati gece neredeyse hiç takmıyor. p12'nin yalnızca 8 uyku kaydı var ve bunların 7'si gündüz
#   kestirmesi (notebook 01, Bölüm 10).
#
# Bu yüzden p12'nin koşulunu taklit eden bir test gerekiyor: 12 kişide gece verisini hiç kullanmadan
# hangi yöntem Fitbit'e yakın?


# %%
gunduz_tablo = yontem.loc[[i for i in yontem.index if i.startswith("gündüz")]]
print("Gece verisi kullanmayan yöntemlerin 12 kişideki başarısı:")
print(gunduz_tablo.round(2).to_string())

# Kişi bazında: Fitbit'in değeri ve gündüz yöntemlerinin sonucu
kisi_bazli = pd.DataFrame({"Fitbit'in değeri": fitbit})
for q in (2, 5, 10, 25):
    kisi_bazli[f"gündüz %{q}"] = YONTEMLER[f"gündüz (07–23) uyanık %{q}"](t12).reindex(SECIM)
kisi_bazli["fark (gündüz %5 − Fitbit)"] = kisi_bazli["gündüz %5"] - kisi_bazli["Fitbit'in değeri"]
print("\nKişi bazında (atım/dk):")
print(kisi_bazli.sort_values("Fitbit'in değeri").round(1).to_string())


# %%
p12_p13 = tablo[tablo["participant_id"].isin(["p12", "p13"])]
karsi = pd.DataFrame({ad: YONTEMLER[ad](p12_p13) for ad in ["tüm gün %5", "tüm gün %25", "gündüz (07–23) uyanık %5"]}).T
# Fitbit'in bu iki kişi için elindeki tek değer: uyku skoru dosyasındaki gecelik dinlenik nabız (Bölüm 5)
uyku_skoru = {}
for p in ["p12", "p13"]:
    v = pd.read_csv(f"{p}/fitbit/sleep_score.csv")["resting_heart_rate"]
    v = v[v > 0]
    uyku_skoru[p] = f"{v.median():.1f} ({len(v)} gece)"
karsi = karsi.round(1).astype(str)
karsi.loc["Fitbit uyku skoru dosyası (karşılaştırma için)"] = [uyku_skoru["p12"], uyku_skoru["p13"]]
karsi.columns = [f"{c} sonucu" for c in karsi.columns]
print("p12 ve p13 için farklı yöntemlerin sonucu:")
goster(karsi)


# - Gündüz uyanık %5, gece verisini hiç kullanmadan Fitbit'e ortalama ~1,4 atım yaklaşıyor ve
#   neredeyse sapmasız. Saatin gece takılıp takılmamasından etkilenmiyor.
# - Kişi bazında: 12 kişinin 11'inde gündüz %5 ile Fitbit arasındaki fark 2 atımdan az. En büyük
#   fark p04'te (−4,8). Ama p04'te karşılaştırılan Fitbit değeri de şüpheli: dosyası yalnızca son 35
#   günü kapsıyor. Uyku kayıtlarına bakılacak.
# - p13'te gündüz %5 (58,6), Fitbit'in uyku skoru dosyasındaki değerine (57,0) yakın. p12'nin uyku
#   skoru dosyasında yalnızca 1 gece (61) olduğu için karşılaştırma yapılamıyor.
# - Tüm gün %25 p13'te iyi (58,5), ama p12'de gece verisi olmadığı için çok yüksek (~71) çıkıyor. Bu
#   yöntem p12 için yanlış olurdu.
# - *(Bu karşılaştırmada yalnızca en az 300 dakika kaydı olan günler kullanıldı; bu yüzden ilk
#   yöntemin sonucu Bölüm 1'dekinden (p12 65,0, p13 52,8) birkaç onda bir farklı.)*
# - p12'de ilk yöntem (~65) ile gündüz %5 (64,8) neredeyse aynı. Gece verisi olmadığı için ilk
#   yöntem farkında olmadan zaten gündüz değerlerini kullanıyormuş.
# - p13'te ilk yöntem ~53, gündüz %5 ise 58,6: ~6 atımlık fark burada.
#
# 5. Daha iyi bir kaynak: Fitbit'in uyku skoru dosyası
# ----------------------------------------------------
# Veri setinin makalesine göre `sleep_score.csv` dosyası her gece için Fitbit'in dinlenik nabız
# değerini de içeriyor. p12 ve p13'ün `resting_heart_rate.json` dosyası yok, ama uyku skoru dosyası
# var.
#
# Önce bu sütunun güvenilir olup olmadığını, iki dosyası da olan kişilerde kontrol ediyoruz:


# %%
satir = []
for p in SECIM:
    s = pd.read_csv(f"{p}/fitbit/sleep_score.csv")["resting_heart_rate"]
    s = s[s > 0]
    satir.append({"kişi": p, "uyku skoru gecesi": len(s), "uyku skoru dosyası (ortanca)": s.median(),
                  "resting_heart_rate.json (ortanca)": fitbit[p]})
uk = pd.DataFrame(satir).set_index("kişi")
uk["fark"] = uk["uyku skoru dosyası (ortanca)"] - uk["resting_heart_rate.json (ortanca)"]
print(f"İki kaynak arasındaki ortalama uzaklık: {uk['fark'].abs().mean():.1f} atım")
for p in ["p12", "p13"]:
    s = pd.read_csv(f"{p}/fitbit/sleep_score.csv")["resting_heart_rate"]
    s = s[s > 0]
    print(f"{p}: uyku skoru dosyasında {len(s)} gece, ortanca {s.median():.1f}")
del tablo, t12, p12_p13   # büyük dakikalık tabloyu bellekten çıkar
goster(uk.round(1))


# - İki Fitbit kaynağı birbirine çok yakın. Uyku skoru dosyasındaki dinlenik nabız, Fitbit'in günlük
#   dinlenik nabzıyla aynı ölçekte.
# - p13: 47 gece → 57,0. Fitbit'in kendi değeri; gündüz %5 yöntemiyle de (58,6) uyumlu.
# - p12: yalnızca 1 gece (61). Tek bir geceye güvenilmez; bu yüzden p12 için gündüz %5 yöntemi
#   kullanıldı. En az 14 gece şartı kondu.
#
# 6. Son karar
# ------------
# `yuk_analizi.py` içindeki `resting_hr` fonksiyonu dinlenik nabzı şu öncelik sırasıyla buluyor:
#
# | Sıra | Kaynak | Kimde kullanıldı |
# |---|---|---|
# | 1 | Fitbit günlük dinlenik nabız (`resting_heart_rate.json`), ortanca; dosya, nabız verisi olan günlerin en az yarısını kapsamalı | 13 kişi |
# | 2 | Fitbit uyku skoru dosyası (`sleep_score.csv`), en az 14 gece, ortanca | p13 → 57,0, p04 → 67,0 (dosyası yalnızca son 35 günü kapsıyor; bir sonraki bölümde) |
# | 3 | Gündüz (07–23) uyanık dakikaların %5'i, günlerin ortancası | p12 → 64,8 |
#
# İlk yöntem kodda `dinlenik_eski_gunluk_p5` adıyla deneme olarak duruyor, artık kullanılmıyor.


# Dinlenik nabız dosyaları ne kadar güvenilir?
# --------------------------------------------
#
# Dinlenik nabız projede iki yerde kullanılıyor:
# - Yük (TRIMP): Nabız rezervi oranının (HRr) hesabında (notebook 02).
# - Nabız modeli: Model nabzın dinlenik nabzın ne kadar üstüne çıktığını tahmin ediyor; tahmine
#   sonra kişinin dinlenik nabzı ekleniyor (notebook 03).
#
# Bu yüzden bir kişinin dinlenik nabzı yanlışsa, o kişinin bütün tahminleri ve yükü aynı yönde
# kayar. Her kişi için üç kaynağı karşılaştırdık:
#
# | Kaynak | Ne? |
# |---|---|
# | Fitbit dinlenik nabız dosyası (`resting_heart_rate.json`) | Fitbit'in her gün için hesapladığı dinlenik nabız; günlerin ortancası |
# | Uyku skoru dosyası (`sleep_score.csv`) | Fitbit her gecenin raporuna da dinlenik nabzı yazıyor; gecelerin ortancası (tam sayı olarak kaydediliyor) |
# | Gündüz %5 | Bizim tahminimiz: 07–23 arası uyanık dakikaların %5'lik nabzı, günlerin ortancası (nasıl seçildiği yukarıda) |
#
# Kapsam: Fitbit dosyasının, kişinin nabız verisi olan günlerin yüzde kaçını kapsadığı.


# %%
import yuk_analizi as ya
param = pd.read_csv("analiz/katilimci_parametreleri.csv").set_index("participant_id")
dk_nabiz = pd.read_pickle("analiz/dakikalik_tablo.pkl")[["participant_id", "zaman", "nabiz"]]
KAYNAK_ADI = {"fitbit_dinlenik_medyan": "Fitbit dinlenik dosyası",
              "fitbit_uyku_skoru_medyan": "uyku skoru (dinlenik dosyası yok)",
              "fitbit_uyku_skoru_medyan_dinlenik_dosyasi_kisa": "uyku skoru (dinlenik dosyası kısa)",
              "gunduz_uyanik_p5_medyan": "gündüz %5"}
satir = []
for p in KISILER:
    hr_min = dk_nabiz.loc[dk_nabiz["participant_id"] == p].set_index("zaman")["nabiz"]
    veri_gunu = hr_min.index.normalize().nunique()
    r = {"kişi": p}
    rh = oku(p, "resting_heart_rate.json")
    fit = pd.Series(dtype=float)
    if rh:
        fit = pd.Series([(x.get("value") or {}).get("value", 0) for x in rh],
                        index=pd.to_datetime([x["dateTime"] for x in rh]).normalize())
        fit = fit[~fit.index.duplicated()]
        fit = fit[fit > 0]
    r["Fitbit dosyası: dönem"] = f"{fit.index.min():%d.%m}–{fit.index.max():%d.%m}" if len(fit) else "dosya yok"
    # yuzde, parantez icinde: dosyadaki gun / nabiz verisi olan gun
    r["kapsam %"] = f"{round(len(fit) / veri_gunu * 100)} ({len(fit)}/{veri_gunu} gün)" if len(fit) else "–"
    r["Fitbit dosyası"] = fit.median() if len(fit) else np.nan
    sk = Path(p) / "fitbit" / "sleep_score.csv"
    us = pd.Series(dtype=float)
    if sk.exists():
        s = pd.read_csv(sk)
        s = s[s["resting_heart_rate"] > 0]
        s["gün"] = pd.to_datetime(s["timestamp"]).dt.tz_convert("Europe/Oslo").dt.tz_localize(None).dt.normalize()
        us = s.groupby("gün")["resting_heart_rate"].median()
    r["uyku skoru: gece"] = len(us)
    r["uyku skoru"] = us.median() if len(us) else np.nan
    ortak = pd.concat([fit.rename("f"), us.rename("u")], axis=1, sort=True).dropna()
    r["aynı günlerde fark (dosya − uyku skoru)"] = (ortak["f"] - ortak["u"]).median() if len(ortak) else np.nan
    r["gündüz %5"] = ya.dinlenik_gunduz_p5(Path(p) / "fitbit", hr_min)
    r["KULLANILAN"] = param.loc[p, "dinlenik_nabiz"]
    r["KULLANILAN: nereden?"] = KAYNAK_ADI[param.loc[p, "dinlenik_nabiz_kaynak"]]
    satir.append(r)
del dk_nabiz
dinlenik = pd.DataFrame(satir).set_index("kişi")
goster(dinlenik.round(1))


# - Aynı günlerde karşılaştırınca fark her kişide 1 atımın altında. Dosya hep biraz (~0,4) yukarıda,
#   çünkü uyku skoru tam sayıya yuvarlanarak kaydediliyor. Yani uyku skoru dosyası, dinlenik nabız
#   dosyasıyla aynı ölçüm.
# - Hatalı değer, aykırı değer ya da tekrarlanan gün yok. 0 değerli günler var (örneğin p03'te 51
#   gün); bunlar hesapta atılıyor.
# - p04'te sorun var: Fitbit dosyası yalnızca son 35 günü (26 Şubat – 31 Mart; verinin %24'ü)
#   kapsıyor ve o ay p04'ün nabzı yüksekmiş. Dosyanın ortancası 70,4; bütün dönemde uyku skoru 67,0
#   (139 gece), gündüz %5 65,7. Aynı 35 günde iki Fitbit kaynağı uyuşuyor; yani dosya hatalı değil,
#   yalnızca kısa.
# - p12: Uyku skorunda tek gece var. Tek geceye dayanılamayacağı için p12'de gündüz %5 kullanılıyor.
#
# Karar: kapsam kuralı. Dinlenik nabız şu sırayla seçiliyor (`yuk_analizi.py`, `resting_hr`):
#
# | Sıra | Kaynak | Koşul | Kimde? |
# |---|---|---|---|
# | 1 | Fitbit dinlenik nabız dosyası | Dosya var ve nabız verisi olan günlerin en az %50'sini kapsıyor | 13 kişi |
# | 2 | Uyku skoru dosyası | 1 kullanılamıyorsa ve en az 14 gece varsa | p04 (dosya kısa), p13 (dosya yok) |
# | 3 | Gündüz %5 | 1 ve 2 kullanılamıyorsa | p12 |


# 3. Saat ne kadar takılmış? (zaman kapsamı)
# ------------------------------------------
#
# Bir dakikada nabız ölçümü varsa saat takılı demektir. Aşağıda her kişinin her günü için saatin
# takılı olduğu dakikaların oranı gösteriliyor. Açık renk: az takılmış; koyu: tüm gün takılmış;
# beyaz: hiç veri yok.


# %%
gunluk = pd.read_csv("analiz/gunluk_yuk.csv", parse_dates=["tarih"])
kap = gunluk.pivot(index="participant_id", columns="tarih", values="kapsam").reindex(KISILER)
fig, ax = plt.subplots(figsize=(13, 4.6))
im = ax.imshow(kap.to_numpy(dtype=float), aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(kap)), kap.index); ax.grid(False)
ay = [i for i, t in enumerate(kap.columns) if t.day == 1]
ax.set_xticks(ay, [kap.columns[i].strftime("%Y-%m") for i in ay])
fig.colorbar(im, ax=ax, label="saatin takılı olduğu oran", fraction=0.025)
ax.set_title("Her gün saatin takılı olduğu dakikaların oranı")
plt.tight_layout(); plt.show()


# %%
ozet = gunluk.groupby("participant_id").agg(
    gun=("tarih", "size"), ilk=("tarih", "min"), son=("tarih", "max"),
    ort_kapsam=("kapsam", "mean"), gecerli_gun=("gun_gecerli", "sum"))
ozet["geçerli oran"] = ozet["gecerli_gun"] / ozet["gun"]
ozet["ilk"], ozet["son"] = ozet["ilk"].dt.strftime("%Y-%m-%d"), ozet["son"].dt.strftime("%Y-%m-%d")
ozet.columns = ["gün", "ilk gün", "son gün", "ort. takılı oran", "geçerli gün (≥%50)", "geçerli gün oranı"]
print(f"Toplam {ozet['gün'].sum()} kişi-gün, bunların {ozet['geçerli gün (≥%50)'].sum()}'i geçerli")
goster(ozet.round(2))


# Bulgu → karar:
# - Çoğu kişi saati günün %80–97'sinde takmış, ama boşluklar var: bazı günler hiç veri yok, bazı
#   günler saat birkaç saat takılmış.
# - p03, p12 ve p13 saati günün ancak yarısında takmış; geçerli günlerinin oranı da düşük (%46–64).
# - Saatin az takıldığı bir günde hesaplanan yük (TRIMP) gerçek yükün çok altında kalır. Bu yüzden
#   saatin %50'den az takılı olduğu günler "geçersiz" sayıldı. Bu günlerin yükü, kişinin geçerli
#   günlerdeki ortanca yüküyle dolduruldu (örneğin p13'te 63 geçerli günün ortancası 40,6 TRIMP).
#   Doğrulama analizlerinde yalnızca son 7 günün en az 5'i geçerli olan günler kullanıldı (notebook
#   02).
# - p10 ve p11'in verisi diğerlerinden daha erken bitiyor (Şubat sonu / Mart ortası).
#
# 4. Eksik veri: neden bazı satırlarda yalnızca kalori var?
# ---------------------------------------------------------
#
# Excel dosyalarının `3_Dakikalik` sayfasında bazı satırlarda yalnızca kalori dolu; adım ve nabız
# boş. Örneğin p07'nin 6 Kasım 2019 sabahı. Bunun nedeni Fitbit'in kayıt mantığı:
#
# | Değişken | Fitbit ne zaman kaydediyor? |
# |---|---|
# | Kalori | Her dakika, saat takılı olmasa bile. Takılı değilken kişinin yaş/boy/kilosundan bazal metabolizmayı (ör. 1,15 kcal/dk) tahmin ediyor. |
# | Nabız | Yalnızca saat bileğe takılıyken |
# | Adım | Saat takılıyken; ama bazı kişilerde sıfır adımlı dakikalar dışa aktarılmamış |
#
# Yani yalnızca kalorinin dolu olduğu satırlar hata değil: saat o dakikada takılı değil. Bunu her
# kişi için sayalım:


# %%
tablo = pd.read_pickle("analiz/dakikalik_tablo.pkl")
satir = []
for p in KISILER:
    kal = pd.DatetimeIndex(pd.to_datetime([r["dateTime"] for r in oku(p, "calories.json")])).unique()
    adm = oku(p, "steps.json")
    adm = pd.Series([float(r["value"]) for r in adm], index=pd.to_datetime([r["dateTime"] for r in adm]))
    adm = adm[~adm.index.duplicated()]
    nab = pd.DatetimeIndex(tablo.loc[tablo["participant_id"] == p, "zaman"])
    yalniz_kal = kal.difference(adm.index).difference(nab)
    satir.append({"kişi": p, "kalori dakikası": len(kal), "nabız dakikası": len(nab), "adım dakikası": len(adm),
                  "yalnızca kalori (saat takılı değil)": len(yalniz_kal),
                  "nabız var, adım kaydı yok": len(nab.difference(adm.index)),
                  "adım kayıtlarında 0 oranı": (adm == 0).mean()})
eksik = pd.DataFrame(satir).set_index("kişi")
eksik["nabız kapsamı"] = eksik["nabız dakikası"] / (ozet["gün"] * 1440)   # veri donemindeki toplam dakikaya gore
goster(eksik.round(2))


# - Kalori dakikası ≈ toplam dakika: Kalori her dakika var (p14 hariç; onun kalori dosyası 90 gün).
#   Saat takılı değilken kaydedilen kaloriler sabit bazal değerler (ör. p07'de çoğunlukla 1,15
#   kcal/dk).
# - Nabız kapsamı: Veri dönemindeki dakikaların ne kadarında nabız ölçülmüş.
# - "Nabız var, adım kaydı yok": Saat takılı ama o dakika için adım kaydı yok. p01 hariç herkeste bu
#   sayı çok büyük: nabzın ölçüldüğü dakikaların kabaca yarısı. Fitbit adımı her dakika için dışa
#   aktarmamış; adım dosyasındaki kayıtların da %50–80'i zaten 0 adım.
#
#
# - Analizlerde yalnızca nabzın ölçüldüğü dakikalar kullanıldı (2,7 milyon dakika). Kalori-yalnız
#   dakikalar atıldı.
# - Nabız ölçülüp adım kaydı olmayan dakikalarda adım = 0 kabul edildi. Bu dakikalarda nabız, 0
#   adımlı dakikalardan bile düşük ve çoğu gece; yani kişi hareketsiz (aşağıda).
# - Kalori modelde girdi olarak kullanılmadı: Simülatörde bir öneri yapılırken o seansın kalorisi
#   henüz bilinmiyor (seans yapılmadı). Model yalnızca karar anında bilinen bilgileri girdi olarak
#   alabilir.


# Adım kaydı olmayan dakikalar
# ----------------------------
# Yukarıdaki tabloda p01 dışında herkeste nabzın ölçüldüğü ama adım kaydının olmadığı çok sayıda
# dakika var. Bu dakikalarda kişi ne yapıyor? Her kişi için nabzı üç grupta karşılaştırıyoruz: adım
# kaydı yok, adım = 0, adım > 0. Ayrıca kaydı olmayan dakikaların ne kadarının gece (22–06) olduğuna
# bakıyoruz.


# %%
import yuk_analizi as ya
satir = []
for pid in [f"p{i:02d}" for i in range(1, 17)]:          # bütün katılımcılar
    s = pd.DataFrame(json.load(open(f"{pid}/fitbit/steps.json"))).drop_duplicates("dateTime")
    adim = pd.Series(pd.to_numeric(s["value"]).values, index=pd.to_datetime(s["dateTime"]))
    nabiz = ya.minute_hr(Path(pid) / "fitbit")
    kayit_yok = nabiz[~nabiz.index.isin(adim.index)]
    satir.append({"katılımcı": pid,
                  "adım kaydı YOK dakika oranı %": round(len(kayit_yok) / len(nabiz) * 100),
                  "nabız ort. – adım kaydı YOK": round(kayit_yok.mean(), 1),
                  "nabız ort. – adım = 0": round(nabiz[nabiz.index.isin(adim[adim == 0].index)].mean(), 1),
                  "nabız ort. – adım > 0": round(nabiz[nabiz.index.isin(adim[adim > 0].index)].mean(), 1),
                  "kayıt yok dakikaların gece (22–06) oranı %": round(((kayit_yok.index.hour >= 22) | (kayit_yok.index.hour < 6)).mean() * 100)})
goster(pd.DataFrame(satir))


# Yorum: Adım kaydı olmayan dakikalarda nabız, adımın 0 olduğu dakikalardan bile daha düşük ve bu
# dakikaların çoğu gece. Saat takılı ama kişi hareketsiz (çoğunlukla uyuyor). Fitbit bu
# katılımcılarda sıfır adımlı dakikaları dışa aktarmamış.
#
# Karar: Bu dakikalarda adım 0 kabul edildi. Bu dakikaları atsaydık nabız modeli uyku ve dinlenmeyi
# neredeyse hiç görmeyecekti.
#
# Bütün katılımcılarda kontrol (tablo):
# - p01 neredeyse hiç kayıtsız dakika yok (~260 dakika, %0); onun Fitbit'i sıfır adımlı dakikaları
#   da dışa aktarmış.
# - Diğer 15 kişide dakikaların %25–60'ında adım kaydı yok.
# - p12 dışındaki herkeste kayıtsız dakikalarda nabız, adım = 0 dakikalarından daha düşük (p01'de
#   ~3, diğerlerinde ~12–18 atım).
# - Gece (22–06) günün üçte biri (%33). Kayıtsız dakikaların gece oranı çoğu kişide %56–68, yani
#   belirgin şekilde geceye yığılmış. p04, p09, p14 ve p16'da bu oran daha düşük (%30–49), ama nabız
#   yine adım = 0 dakikalarının altında; yani bu dakikalar gündüz de dinlenme.
#
# İstisna: p12. p12'de kayıtsız dakikaların nabzı daha yüksek (86'ya karşı 77):
# - Şüpheli gece ölçümleri: p12 saati gece genelde takmamış (Bölüm 10), ama 22 gecede takmış.
#   Bunların 21'inde 00–06 arası, hareket ve uyku kaydı olmadan nabız ~100. Bu gecelerin anketi
#   doldurulan 11'inde p12 5–7 saat uyuduğunu bildirmiş. Uyuyan birinde 6 saat ~100 nabız beklenmez;
#   bu ölçümler büyük ihtimalle hatalı. Fitbit'in ölçüm güven değeri de p12'de bütün kişilerden
#   düşük: ölçümlerin yalnızca %2'si en yüksek güvende, diğer kişilerde %26–40.
# - Adım kaybı: 29 Aralık'tan başlayan ~2,8 günlük (4.044 dakika) aralıkta adım ve mesafe kaydı yok,
#   ama nabız ölçülmüş ve 152'ye kadar çıkıyor. Kişi hareket etmiş, ama adımlar kaydedilmemiş.
#
# Bu yüzden p12'de "adım = 0" varsayımı ve gece nabızları her dakika için doğru değil. p12'nin nabız
# modelinin en çok zorlandığı kişi olmasının (~11 atım hata, notebook 03) sebeplerinden biri bu
# olabilir. p12 test kişisi değil; 14 geliştirme kişisinden biri, yani verisi modelin eğitiminde
# var. Bu şüpheli dakikaların modeli bozup bozmadığı notebook 03'te ayrıca denendi.


# 5. Tekrarlanan kayıtlar
# -----------------------
#
# Ham dosyalarda aynı zaman damgası birden fazla kez geçiyor mu?


# %%
satir = []
for p in KISILER:
    r = {"kişi": p}
    for d in ("steps.json", "calories.json"):
        v = oku(p, d)
        z = pd.Series([x["dateTime"] for x in v])
        r[d.replace(".json", "") + " tekrar"] = int(z.duplicated().sum())
        tek = z[z.duplicated(keep=False)]
        r[d.replace(".json", "") + " tekrarlı günler"] = ", ".join(sorted(set(tek.str[:10]))) if len(tek) else ""
    s = oku(p, "sleep.json")
    v = oku(p, "steps.json")
    d = pd.DataFrame({"z": [x["dateTime"] for x in v], "v": [x["value"] for x in v]})
    r["steps: farklı değerli tekrar"] = int((d.groupby("z")["v"].nunique() > 1).sum())
    r["uyku tekrar (logId)"] = int(pd.Series([x["logId"] for x in s]).duplicated().sum()) if s else 0
    satir.append(r)
tekrar = pd.DataFrame(satir).set_index("kişi")
goster(tekrar[(tekrar.select_dtypes("number") > 0).any(axis=1)])


# - Bütün hesaplarda aynı zaman damgasının ilk kaydı tutuldu (adım, kalori, nabız, uyku için aynı
#   kural).
#
# 6. Nabız
# --------
#
# Dakikalık nabız (o dakikadaki ölçümlerin ortalaması; Fitbit 5–15 saniyede bir ölçüyor, dakikada
# ortalama ~7 ölçüm). Kişiler dinlenik nabzına göre sıralandı.


# %%
param = pd.read_csv("analiz/katilimci_parametreleri.csv").set_index("participant_id")
sira = param["dinlenik_nabiz"].sort_values().index
fig, ax = plt.subplots(figsize=(12, 4))
veri = [tablo.loc[tablo["participant_id"] == p, "nabiz"].to_numpy() for p in sira]
bp = ax.boxplot(veri, tick_labels=list(sira), showfliers=False, patch_artist=True, widths=0.6,
                medianprops={"color": TURUNCU, "lw": 2}, boxprops={"facecolor": GRI_BAR, "edgecolor": GRI_BAR},
                whiskerprops={"color": GRI}, capprops={"color": GRI})
ax.scatter(range(1, len(sira) + 1), param.loc[sira, "dinlenik_nabiz"], color=MAVI, zorder=3, s=30, label="dinlenik nabız")
ax.scatter(range(1, len(sira) + 1), param.loc[sira, "maks_nabiz"], color=GRI, marker="_", s=200, zorder=3, label="maks. nabız")
ax.set_ylabel("nabız (atım/dk)"); ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("Kişilerin dakikalık nabız dağılımı (kutu = ortadaki %50; aşırı değerler gösterilmiyor)")
plt.tight_layout(); plt.show()


# %%
tablo["artis"] = tablo["nabiz"] - tablo["dinlenik_nabiz"]
saatlik = tablo.groupby(["saat", "uykuda"])["artis"].mean().unstack()
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(saatlik.index, tablo.groupby("saat")["artis"].mean(), color=MAVI, lw=2, label="bütün dakikalar")
ax.plot(saatlik.index, saatlik[1], color=GRI, lw=1.5, ls="--", label="uyku dakikaları")
ax.axhline(0, color=GRI, lw=1)
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("günün saati"); ax.set_ylabel("dinlenik nabız üstü (atım/dk)")
ax.legend(frameon=False); ax.set_title("Günün saatine göre ortalama nabız (16 kişi)")
plt.tight_layout(); plt.show()


# - Kişiler arasında büyük fark var: Dinlenik nabız 47 ile 68 arasında. Aynı hareket her kişide
#   farklı bir nabız seviyesi verir. Bu yüzden nabız modeli nabzın kendisini değil, dinlenik nabzın
#   üstündeki artışı tahmin ediyor .
# - Günlük ritim belirgin: Gece 2–4 arasında nabız dinlenik nabız seviyesinde, uykuda biraz altında;
#   gündüz 15–20 atım yükseliyor. (Gündüz "uyku dakikası" çok az olduğu için kesikli çizgi gündüz
#   dalgalı.) Modele saat ve uykuda mı bilgisi bu yüzden girdi olarak verildi.
#
# 7. Adım
# -------


# %%
g = gunluk[gunluk["gun_gecerli"]]
sira_adim = g.groupby("participant_id")["adim"].median().sort_values().index
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.boxplot([g.loc[g["participant_id"] == p, "adim"].dropna() for p in sira_adim], tick_labels=list(sira_adim), showfliers=False,
           patch_artist=True, widths=0.6, medianprops={"color": TURUNCU, "lw": 2},
           boxprops={"facecolor": GRI_BAR, "edgecolor": GRI_BAR}, whiskerprops={"color": GRI}, capprops={"color": GRI})
ax.axhline(10000, color=GRI, lw=1, ls="--"); ax.text(0.6, 10300, "10.000 adım", color=GRI, fontsize=9)
ax.set_ylabel("günlük adım"); ax.set_title("Kişilerin günlük adım sayısı (yalnızca geçerli günler)")
plt.tight_layout(); plt.show()
print("Günlük adım ortancası:", f"{g['adim'].median():,.0f}", "| en az:", sira_adim[0], "| en çok:", sira_adim[-1])


# - Kişiler arasında aktivite düzeyi çok farklı: ortanca günlük adım p09'da ~5.500, p02, p07 ve
#   p08'de ~16.000–17.000.
# - p16 çok hareketsiz: günde ortanca ~1.500 adım, yalnızca 19 egzersiz kaydı. Nabızdan hesaplanan
#   kondisyonu (CTL ≈ 6) da çok düşük; iki ölçü birbiriyle tutarlı.
# - Bazı günlerde saat takılı olduğu halde adım toplamı boş; bu günler grafikte atlandı.
#   Simülatördeki profiller (az aktif / orta / sporcu) bu farklılığı yansıtıyor (notebook 04).
#
# 8. Adım ile nabız ilişkisi
# --------------------------
#
# Nabız modelinin temel varsayımı: hareket arttıkça nabız artar. Veride bu ilişki var mı, ve nabız
# harekete ne kadar gecikmeli tepki veriyor?


# %%
orn = tablo.sample(n=400_000, random_state=42)
kova = pd.cut(orn["adim"], [-1, 0, 20, 40, 60, 80, 100, 120, 140, 160, 250],
              labels=["0", "1–20", "21–40", "41–60", "61–80", "81–100", "101–120", "121–140", "141–160", "160+"])
ort = orn.groupby(kova, observed=True)["artis"].agg(["median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75), "size"])
ort.columns = ["ortanca", "q25", "q75", "dakika"]
fig, ax = plt.subplots(figsize=(9, 3.6))
x = np.arange(len(ort))
ax.fill_between(x, ort["q25"], ort["q75"], color=GRI_BAR, alpha=0.7, lw=0, label="ortadaki %50")
ax.plot(x, ort["ortanca"], color=MAVI, lw=2, marker="o", label="ortanca")
ax.set_xticks(x, ort.index); ax.set_xlabel("o dakikadaki adım"); ax.set_ylabel("dinlenik nabız üstü (atım/dk)")
ax.legend(frameon=False, loc="upper left"); ax.set_title("Adım arttıkça nabız artıyor")
plt.tight_layout(); plt.show()


# %%
pencere = ["adim", "adim_5dk", "adim_15dk", "adim_30dk", "adim_60dk"]
kor = orn[pencere + ["artis"]].corr(method="spearman")["artis"].drop("artis")
goster(pd.DataFrame({"girdi": ["bu dakika", "son 5 dk", "son 15 dk", "son 30 dk", "son 60 dk"],
              "nabız artışıyla korelasyon (Spearman r)": kor.round(3).to_numpy()}).set_index("girdi"))


# - Adım arttıkça nabız düzenli olarak artıyor. Ama aynı adımda bile nabız çok dağınık (gri bant
#   geniş). Adım nabzı kısmen açıklıyor; stres, yokuş, kişinin o günkü durumu gibi etkenler veride
#   yok.
# - Son 5 ve 15 dakikanın toplam adımı, nabızla o dakikanın adımından daha güçlü ilişkili. Nabız
#   harekete gecikmeli tepki veriyor ve hareket bittikten sonra da bir süre yüksek kalıyor. Bu
#   yüzden nabız modeline geriye dönük adım pencereleri (5/15/30/60 dk) girdi olarak verildi
#   (notebook 03).
#
# 9. Egzersizler
# --------------
#
# Fitbit'in kaydettiği egzersizler (otomatik algılanan ya da kişinin başlattığı). Benzer türler
# gruplandı: Walk/Hike → yürüyüş, Run/Treadmill → koşu, Bike/Outdoor Bike/Spinning → bisiklet,
# diğerleri → diğer.


# %%
import nabiz_modeli as nm
satir = []
for p in KISILER:
    for r in oku(p, "exercise.json") or []:
        satir.append({"kişi": p, "tür": nm.EGZERSIZ_GRUBU.get(r.get("activityName"), "diger"),
                      "fitbit adı": r.get("activityName"), "süre (dk)": (r.get("duration") or 0) / 60000})
egz = pd.DataFrame(satir)
TUR = {"yuruyus": "yürüyüş", "kosu": "koşu", "bisiklet": "bisiklet", "diger": "diğer"}
egz["tür"] = egz["tür"].map(TUR)
sayim = egz.pivot_table(index="kişi", columns="tür", values="süre (dk)", aggfunc="size", fill_value=0)[list(TUR.values())]
renk = {"yürüyüş": MAVI, "koşu": TURUNCU, "bisiklet": YESIL, "diğer": GRI_BAR}
fig, ax = plt.subplots(figsize=(12, 3.8))
alt = np.zeros(len(sayim))
for t in sayim.columns:
    ax.bar(sayim.index, sayim[t], bottom=alt, color=renk[t], label=t, width=0.65, edgecolor="white", linewidth=1)
    alt += sayim[t].to_numpy()
ax.set_ylabel("egzersiz sayısı"); ax.legend(frameon=False, ncol=4, loc="upper left")
ax.set_title("Kişi başına kayıtlı egzersiz sayısı ve türü"); plt.tight_layout(); plt.show()


# %%
diger_adlar = egz.loc[egz["tür"] == "diğer", "fitbit adı"].value_counts().head(8)
print("'Diğer' grubundaki en sık Fitbit adları:", ", ".join(f"{a} ({n})" for a, n in diger_adlar.items()))
goster(egz.groupby("tür")["süre (dk)"].describe(percentiles=[0.25, 0.5, 0.75])[["count", "25%", "50%", "75%", "max"]] \
   .rename(columns={"count": "egzersiz", "25%": "alt çeyrek", "50%": "ortanca", "75%": "üst çeyrek", "max": "en uzun"}) \
   .loc[list(TUR.values())].round(0))


# Bulgu → karar:
# - En sık egzersiz yürüyüş, sonra koşu. Bisiklet az ve yalnızca bazı kişilerde var.
# - Kişiler arasında büyük fark var: bazıları yüzlerce egzersiz kaydetmiş, bazıları birkaç tane.
# - Bu dağılımlar simülatörün aksiyonlarını belirlemede kullanıldı: yürüyüş, koşu ve bisiklet
#   aksiyonları, süreler ve adım seviyeleri gerçek egzersizlerden seçildi (notebook 04).
#
# 10. Uyku
# --------
#
# Her gecenin ana uykusu (Fitbit'in `mainSleep` işareti). Gündüz şekerlemeleri hariç.


# %%
satir = []
for p in KISILER:
    s = oku(p, "sleep.json") or []
    s = pd.DataFrame(s).drop_duplicates("logId") if s else pd.DataFrame()
    if len(s):
        s = s[s["mainSleep"]]
        satir += [{"kişi": p, "uyku (saat)": m / 60} for m in s["minutesAsleep"]]
uyku = pd.DataFrame(satir)
sira_u = uyku.groupby("kişi")["uyku (saat)"].median().sort_values().index
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.boxplot([uyku.loc[uyku["kişi"] == p, "uyku (saat)"] for p in sira_u], tick_labels=list(sira_u), showfliers=False,
           patch_artist=True, widths=0.6, medianprops={"color": TURUNCU, "lw": 2},
           boxprops={"facecolor": GRI_BAR, "edgecolor": GRI_BAR}, whiskerprops={"color": GRI}, capprops={"color": GRI})
ax.axhline(7, color=GRI, lw=1, ls="--")
ax.set_ylabel("gecelik uyku (saat)"); ax.set_title("Kişilerin gecelik ana uyku süresi")
plt.tight_layout(); plt.show()
print(uyku.groupby("kişi")["uyku (saat)"].agg(["size", "median"]).round(1).T.to_string())


# Bulgu:
# - Çoğu kişi gecede 6–7,5 saat uyuyor.
# - p12 dikkat çekici: yalnızca 8 ana uyku kaydı var ve ortancası ~3,3 saat. Bu kayıtlara tek tek
#   bakalım:


# %%
p12_uyku = pd.DataFrame(oku("p12", "sleep.json"))
p12_uyku["başlangıç"] = pd.to_datetime(p12_uyku["startTime"], format="mixed")
p12_uyku["bitiş"] = pd.to_datetime(p12_uyku["endTime"], format="mixed")
p12_uyku["süre (saat)"] = (p12_uyku["minutesAsleep"] / 60).round(1)
p12_uyku["gece uykusu mu?"] = np.where(p12_uyku["başlangıç"].dt.hour.isin([20, 21, 22, 23, 0, 1, 2]) &
                                       (p12_uyku["süre (saat)"] >= 4), "evet", "hayır (gündüz/akşam kestirmesi)")
goster(p12_uyku[["başlangıç", "bitiş", "süre (saat)", "gece uykusu mu?"]])


# p12'nin "uykuları" aslında gece uykusu değil. 8 kaydın 7'si öğleden sonra ya da akşam yapılmış
# kestirmeler (ör. 14:08–15:21). Fitbit o gün başka uyku kaydı olmadığı için bunları "ana uyku" diye
# işaretlemiş. Tek gerçek gece 15 Şubat (21:42–07:44, 8,9 saat). p12 saati gece takmadığı için gece
# uykuları hiç kaydedilmemiş. *(Tam olarak: 134 gecenin 22'sinde takmış. Bu gecelerin çoğunda Fitbit
# uyku algılamamış ve nabız ~100 ölçmüş; p12 ise ankette o gecelerde 5–7 saat uyuduğunu bildiriyor.
# Bu ölçümler büyük ihtimalle hatalı.*) Yani "p12 gecede 3,3 saat uyuyor" sonucu yanlış.
#
# p12 için başka kaynak: anket
# ----------------------------
# Her sabahki wellness anketinde kişiler dün gece kaç saat uyuduklarını da yazıyor
# (`sleep_duration_h`, Bölüm 11). p12 bunu 83 gün doldurmuş. Bu kaynağa güvenebilir miyiz? Fitbit
# uykusu olan kişilerde, aynı gece için anket cevabını Fitbit'in ölçtüğü uyku süresiyle
# karşılaştıralım:


# %%
satir = []
for p in KISILER:
    s = pd.DataFrame(oku(p, "sleep.json")).drop_duplicates("logId")
    s = s[s["mainSleep"]]
    fitbit = s.groupby("dateOfSleep")["minutesAsleep"].sum() / 60
    fitbit.index = pd.to_datetime(fitbit.index)
    a = pd.read_csv(f"{p}/pmsys/wellness.csv")
    a["gün"] = pd.to_datetime(a["effective_time_frame"]).dt.tz_localize(None).dt.normalize()
    anket = a.groupby("gün")["sleep_duration_h"].last()
    j = pd.concat([fitbit.rename("fitbit"), anket.rename("anket")], axis=1, sort=True).dropna()
    satir.append({"kişi": p, "ortak gece": len(j), "Fitbit (ort. saat)": j["fitbit"].mean(), "anket (ort. saat)": j["anket"].mean(),
                  "fark (anket − Fitbit)": (j["anket"] - j["fitbit"]).mean(),
                  "benzerlik (r)": j["anket"].corr(j["fitbit"]) if len(j) >= 10 else np.nan,
                  "anket gün sayısı": int(anket.notna().sum())})
uyku_k = pd.DataFrame(satir).set_index("kişi")
diger = uyku_k.drop(index="p12")
print(f"p12 dışındaki 15 kişide ortalama fark: {diger['fark (anket − Fitbit)'].mean():+.2f} saat  |  "
      f"fark aralığı: {diger['fark (anket − Fitbit)'].min():+.1f} … {diger['fark (anket − Fitbit)'].max():+.1f}  |  "
      f"r ortancası: {diger['benzerlik (r)'].median():.2f}")
goster(uyku_k.round(2))


# Okuma:
# - İnsanlar uyku sürelerini Fitbit'e oldukça yakın bildiriyor. Ortalama fark sıfıra yakın; kimse
#   sistematik olarak çok fazla ya da çok az söylemiyor.
# - Çoğu kişide anket ile Fitbit aynı yönde değişiyor (r yüksek): Fitbit kısa uyku ölçtüğünde kişi
#   de kısa uyuduğunu söylüyor.
# - Anket tam saat olarak dolduruluyor (6, 7, 8…). Bu yüzden Fitbit kadar hassas değil, ama
#   simülatörde uyku yalnızca "6 saatten az mı?" diye kullanıldığı için bu hassasiyet yeterli.
# - p12'nin anketle Fitbit'in çakıştığı yalnızca 4 gece var; bunlar da çoğunlukla kestirmeler.
#
# Karar: Fitbit'te en az 14 gece ana uyku kaydı olmayan kişilerde simülatör uykuyu anketten alıyor.
# Bu yalnızca p12'yi etkiliyor: 8 kestirme yerine 83 günlük kendi beyanı (ortanca 6 saat). Dinlenik
# nabızda yaptığımızın aynısı: Fitbit verisi yetersizse, kişinin kendi verisinden ikinci en
# güvenilir kaynak.
#
# 11. Öz bildirim (anket) yapısı ve kapsamı
# -----------------------------------------
#
# Anketler PMSys adlı telefon uygulamasıyla toplanmış. Her katılımcının `pmsys/` klasöründe üç dosya
# var:
#
# 1) `wellness.csv` — her sabah doldurulan kısa form (günde bir satır)
#
# | Sütun | Soru | Ölçek |
# |---|---|---|
# | `effective_time_frame` | Anketin doldurulduğu an | tarih-saat (UTC) |
# | `fatigue` | Ne kadar yorgunsun? | 1–5 (1 = çok yorgun, 5 = çok dinç) |
# | `mood` | Ruh halin nasıl? | 1–5 (yüksek = iyi) |
# | `readiness` | Antrenmana ne kadar hazırsın? | 0–10 (yüksek = hazır) |
# | `sleep_duration_h` | Dün gece kaç saat uyudun? | saat (tam sayı) |
# | `sleep_quality` | Uykun nasıldı? | 1–5 (yüksek = iyi) |
# | `soreness` | Kas ağrın var mı? | 1–5 (1 = çok ağrılı, 5 = hiç yok) |
# | `soreness_area` | Ağrıyan bölgeler | vücut bölgesi kodları listesi (boş = yok) |
# | `stress` | Stres düzeyin? | 1–5 (1 = çok stresli, 5 = rahat) |
#
# 2) `srpe.csv` — her antrenmandan sonra (antrenman başına bir satır)
#
# | Sütun | Anlamı |
# |---|---|
# | `end_date_time` | Antrenmanın bittiği an |
# | `activity_names` | Antrenman türü, ör. `['individual', 'running']`, `['team', 'soccer']` |
# | `perceived_exertion` | Algılanan zorluk (RPE), 0–10 |
# | `duration_min` | Süre (dakika) |
#
# *sRPE yükü = algılanan zorluk × süre.* Notebook 02'de nabızdan hesaplanan yükle karşılaştırma için
#  kullanıldı.
#
# 3) `injury.csv` — sakatlık raporu (haftalık): `injuries` sütununda ağrıyan bölge ve şiddeti; `{}`
# = sakatlık yok. Projede kullanılmadı.
#
# Örnek: p12'nin wellness anketinin ilk satırları


# %%
goster(pd.read_csv("p12/pmsys/wellness.csv").head())


# Kapsam: kim kaç gün doldurmuş?


# %%
w = pd.DataFrame({p: {"wellness (gün)": dosya.loc[p, "wellness"], "sRPE (antrenman)": dosya.loc[p, "srpe"],
                      "sakatlık raporu": dosya.loc[p, "injury"]} for p in KISILER}).T
w["veri dönemi (gün)"] = ozet["gün"]
w["anket doldurma oranı"] = (pd.to_numeric(w["wellness (gün)"]) / w["veri dönemi (gün)"]).round(2)
goster(w)


# Yorgunluk cevapları ne kadar değişiyor?
# ---------------------------------------
#
# PMData makalesine göre (Thambawita vd., 2020, Bölüm 3) yorgunluk, uyku kalitesi, kas ağrısı, stres
# ve ruh hali 1–5 ölçeklidir:
#
# > *"Score 3 is normal, and 1-2 are scores below normal, and 4-5 are scores above normal."*
#
# Yani yüksek puan daha iyi demek: yorgunlukta 5 = çok dinç, 1 = çok yorgun. Kas ağrısında 5 = hiç
# ağrı yok. Hazır olma (readiness) ise 0–10 ölçeklidir (0 = hiç hazır değil, 10 = her şeye hazır).
#
# Bu yönü verinin kendisi de doğruluyor: yorgunluk puanı hazır olma ile pozitif ilişkili (r = 0,44).
# Veride 2 adet "0" cevabı var; ölçekte olmadığı için bunlar muhtemelen kayıt hatası.


# %%
wellness = pd.concat(
    [pd.read_csv(p / "pmsys/wellness.csv").assign(katilimci=p.name)
     for p in sorted(Path(".").glob("p[0-9][0-9]"))],
    ignore_index=True,
)
dagilim = wellness["fatigue"].value_counts().sort_index()
yuzde = (dagilim / dagilim.sum() * 100).round(1)
goster(pd.DataFrame({"gün sayısı": dagilim, "yüzde (%)": yuzde}))


# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].bar(dagilim.index, dagilim.values, color=TURUNCU, width=0.6)
axes[0].set_title("Yorgunluk (fatigue) puanı, 1–5  (3 = normal)")
axes[0].set_xlabel("puan"); axes[0].set_ylabel("gün sayısı")
for x, y in zip(dagilim.index, dagilim.values):
    axes[0].text(x, y + 15, f"%{yuzde[x]:.0f}", ha="center", color="#191919", fontsize=9)

ready = wellness["readiness"].value_counts().sort_index()
axes[1].bar(ready.index, ready.values, color=MAVI, width=0.6)
axes[1].set_title("Hazır olma (readiness) puanı, 0–10")
axes[1].set_xlabel("puan")
plt.tight_layout(); plt.show()


# Ne görüyoruz?
# - Yorgunluk cevaplarının %60'ı "3", %29'u "2". Yani insanlar neredeyse her gün aynı cevabı
#   veriyor.
# - Hazır olma (readiness) daha dağınık, ama o da öz bildirime dayalı ve aynı satır sayısıyla
#   sınırlı.
#
# Peki bu tek tek kişilerde nasıl görünüyor? Bir kişinin cevabı gün içinde ne kadar değişiyor?


# %%
kisi_ici = wellness.groupby("katilimci")["fatigue"].agg(
    gun="count", ortalama="mean", standart_sapma="std",
    en_sik_cevap=lambda s: s.mode()[0],
    en_sik_cevap_orani=lambda s: (s == s.mode()[0]).mean(),
).round(2)
goster(kisi_ici.sort_values("standart_sapma"))


# Yorum: Bazı katılımcılar neredeyse hep aynı cevabı vermiş. Örneğin p02'de standart sapma 0,17;
# cevapların büyük çoğunluğu tek bir değer.
#
# Veri setinin kendi makalesi de aynı sorunu yaşamış
# --------------------------------------------------
# PMData makalesinde (Bölüm 4) yazarlar örnek bir ML denemesi yapmış: wellness anketi, uyku skoru ve
# beslenme raporuyla ertesi günün kilo değişimini (azaldı / arttı / değişmedi) tahmin etmeye
# çalışmışlar (Random Forest ve karar ağacı, 1578 satır).
# - Önceki günün kilosu girdi olarak verildiğinde: En iyi model MCC = 0,45.
# - Önceki günün kilosu çıkarıldığında: Makalenin ifadesiyle modeller *"having problems beating the
#   majority class baseline"*, yani "hep en sık sınıfı söyle" stratejisini zorlukla geçebilmiş
#   (Random Forest MCC = 0,26).
#
# Yani öz bildirime dayalı, günde bir satırlık wellness verisiyle tahmin yapmak veri setini
# hazırlayanlar için de zor olmuş.


# Bulgu → karar:
# - Wellness anketi kişi başına 72–147 gün dolduruluyor; toplamda ~1.750 satır. Bazı kişiler
#   neredeyse her gün doldurmuş (p04, p06), bazıları günlerin ancak yarısında (p03, p13, p16).
#   Günlük yorgunluk etiketi için bu çok az. Ayrıca cevapların %60'ı "3" ve bazı kişiler neredeyse
#   her gün aynı puanı veriyor (yukarıda).
# - Bu yüzden yorgunluğu doğrudan tahmin etmek yerine nabızdan hesapladık (Banister ATL/CTL,
#   notebook 02). Anketler yalnızca bu hesabın doğrulanmasında kullanıldı.
#
# 12. Özet: bulgular → kararlar
# -----------------------------
#
# | Bulgu | Projedeki karar | Nerede |
# |---|---|---|
# | 16 kişi, kişiler arası büyük fark | Veri kişi bazında ayrıldı: 2 test kişisi hiçbir eğitimde ve seçimde yok; seçimler 14 kişide 7 katlı çapraz doğrulamayla | 03 |
# | 3 kişide maks. nabız ölçülmemiş | Tanaka formülü (208 − 0,7 × yaş) | 02 |
# | p12, p13'te dinlenik nabız dosyası yok | p13: Fitbit uyku skoru dosyası; p12: gündüz uyanık nabzın %5'i | 01 (Bölüm 2), 02 |
# | p04'ün Fitbit dinlenik nabız dosyası yalnızca son 35 günü kapsıyor (70,4; bütün dönem ~67) | Kapsam kuralı: dosya verinin %50'sinden azını kapsıyorsa uyku skoru dosyası (p04: 67,0) | 01, 02, 03 |
# | Kalori her dakika var, saat takılı olmasa bile | Yalnızca nabzın ölçüldüğü dakikalar kullanıldı | 02, 03 |
# | Kalori öneri anında bilinmiyor (seans henüz yapılmadı) | Kalori modelde girdi değil | 03 |
# | Bazı dakikalarda nabız var, adım kaydı yok; bu dakikalarda nabız düşük ve çoğu gece (kişi uyuyor ya da dinleniyor) | Nabız var, adım yoksa adım = 0 | 03 |
# | Saatin az takıldığı günler | Takılı oran < %50 ise gün geçersiz | 02 |
# | 2020-03-29 yaz saati geçişinde tekrarlanan kayıtlar | Aynı zaman damgasının ilk kaydı tutuldu | tümü |
# | Dinlenik nabız kişiden kişiye çok farklı | Model dinlenik nabız üstündeki artışı tahmin ediyor | 03 |
# | Nabız harekete gecikmeli tepki veriyor | 5/15/30/60 dk adım pencereleri | 03 |
# | Belirgin günlük ritim | Saat ve uykuda mı girdileri | 03 |
# | Yorgunluk anketi az ve az değişken | Yorgunluk nabızdan (Banister), anket yalnızca doğrulama | 01 (Bölüm 11), 02 |
# | Aktivite düzeyleri çok farklı | Simülatörde üç profil | 04 |
# | Egzersiz türleri ve süreleri | Simülatör aksiyonları gerçek egzersizlerden | 04 |
# | p12'nin 8 "ana uyku" kaydının 7'si gündüz kestirmesi | Simülatörde p12'nin uykusu anketten (83 gün) | 01, 04 |
# | p12'nin gece nabız ölçümleri şüpheli (~100, uyku yok; ölçüm güveni bütün kişilerden düşük) | Dinlenik nabız yalnızca gündüz (07–23) dakikalarından hesaplandığı için etkilenmiyor | 03 |
# | p12'de ~2,8 gün adım kaydı yok, nabız var | Not edildi; bu dakikalar adım = 0 sayıldı (sınırlılık) | 03 |
