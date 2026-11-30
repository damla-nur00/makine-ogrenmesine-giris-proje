# Güncel deney çıktıları

Bu dosya yerel `outputs/` klasörünü açıklar. Ham veri ve günlük tahmin dosyaları GitHub'a gönderilmez. Yanlış `fatigue >= 4` etiketli eski deneyler güncel yüksek yorgunluk sonuçları değildir. Doğru tanım `fatigue <= 2`.

| Yerel klasör | İçerik |
|---|---|
| `data_audit/` | Veri kalitesi ve zaman denetimleri |
| `cv_comparison/`, `feature_research_v2/`, `feature_groups_v2/` | Düzeltilmiş ön araştırma |
| `sleep_timing_corrected/`, `sleep_delay_15/`, `sleep_delay_30/`, `sleep_delay_60/` | Uyku zamanlaması ve koşullu özellik tabloları |
| `sleep_delay_experiment/`, `time_window_experiment/` | Uyku erişim ve geçmiş pencere deneyleri |
| `extended_features_v3/`, `extended_feature_research/`, `extended_ablation_v3/` | Genişletilmiş özellik ve ablasyon araştırması |
| `all_models_no_mlp/`, `all_models_mlp/` | Ana model benchmark'ları |
| `all_models/` | Diğer benchmark çalışması; nihai optimizasyon kaynağı değildir |
| `optimization_v1/`, `decision_thresholds/`, `asymmetric_regression/` | Optimizasyon, eşik ve kayıp deneyleri |
| `nested_history/`, `nested_morning/` | Nested CV |
| `final_models/` | Dondurulmuş modeller, manifest, seçim ve kalibrasyon kayıtları |
| `sealed_test/` | Tamamlanan tek seferlik kapalı test |

`split.json`, `fatigue_daily.csv`, `fatigue_enriched.csv`, `feature_enrichment.json` ve `data_audit.json` yerelde korunur. Özellikle split, final_models ve sealed_test silinmez veya yeniden üretilmez.

Nihai test özetinde 217 gün, 62 yüksek yorgunluk günü, 1.519 tahmin, 0 yeni model eğitimi ve 0 eşik değişikliği kayıtlıdır. `test_started.json` ilk başlatma kaydıdır; tamamlanma kanıtı `summary.json` ve doğrulanmış sonuç dosyalarıdır. Toplu metrikler `../results/sealed_test_metrics.csv` dosyasındadır. Günlük `test_predictions.csv`, `development_oof.csv` ve checkpoint dosyaları yerel kalır. Model dosyaları izin/gizlilik incelemesi olmadan paylaşılmaz.

Nihai modellerin tam özellik listeleri, eşikleri, sürümleri ve hash kayıtları `final_models/manifest.json`, `final_models/final_selections.json`, `final_models/personal_reference.json` ve üst dizindeki `experiment_protocol_v3.json` üzerinden izlenebilir. Kapalı test yeniden çalıştırılmaz.
