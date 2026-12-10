# Yapay-sinir-aglari--ysa
# MLP ile Banka Mevduat Kampanyası Tahmini: Nested Cross-Validation Projesi

**Ders:** Yapay Sinir Ağları (Yüksek Lisans) — Ara Sınav Ödevi
**Veri:** UCI *Bank Marketing* — yalnızca `bank-additional.csv` (4119 gözlem, 20 girdi, ikili hedef `y`)
**Görev:** Müşterinin vadeli mevduat hesabı açıp açmayacağını (`yes` / `no`) PyTorch MLP ile tahmin etmek.
**Temel seed:** öğrenci numarasının son 5 hanesi (12020) + 2026 = **14046**

---

## 1. Hızlı başlangıç

1. `YSA_Midterm_Tek_Notebook_Yorumlu.ipynb` dosyasını Google Colab'a (veya Jupyter'a) yükleyin.
2. İlk kod hücresinde `STUDENT_ID_LAST5 = 12020` değerini kontrol edin.
3. **Çalışma zamanı → Tümünü çalıştır.** CPU'da yaklaşık 2–3 dakika sürer.
4. Bitince `results/` (CSV/JSON tablolar) ve `figures/` (PNG şekiller) klasörlerini indirin. Colab oturumu kapanınca bu klasörler silinir.

Notebook kendi kendine yeterlidir: veri seti, ortak kütüphane (`src/ysa_lib.py`) ve ayar dosyası notebook içinden otomatik oluşturulur. İnternet gerekmez; yalnızca kütüphaneler kurulu değilse `pip` kullanılır.

## 2. Notebook haritası

Her kod hücresinin önünde "🔹 Kod Kümesi X.Y" başlıklı sade Türkçe bir açıklama kutusu vardır.

| Bölüm | Kod kümeleri | İçerik |
|---|---|---|
| **0 Kurulum** | 0.1 – 0.4 | Gömülü veri, öğrenci no/seed, klasörler ve ayarlar, ortak kütüphane |
| **1 EDA** | 1.0 – 1.7 | %80/%20 bölme, veri yapısı, sınıf dağılımı, sayısal ve kategorik analiz, korelasyon, aykırı değerler, hipotezler |
| **2 Nested CV** | 2.0 – 2.9 | 12 aday (6 manuel + 6 random), 108 iç eğitim, dış kat değerlendirmesi, Dummy ve lojistik regresyon, nihai seçim (36 eğitim), kayıtlar, Şekil 1 ve 5 |
| **3 Nihai test** | 3.0 – 3.9 | Nihai model (3 seed), kilitli tahminler, test metrikleri, seed kararlılığı, bootstrap GA, ROC/PR, confusion matrix, eğitim eğrileri, hata analizi |

## 3. Yöntem özeti

- **Bölme:** Stratified %80 development (3295 satır, 361 pozitif) / %20 test (824 satır, 90 pozitif). Test seti nihai adıma kadar kilitli; EDA ve model seçimi yalnızca development üzerinde yapılır.
- **Nested CV:** 3 dış kat (performans tahmini) × her birinde 3 iç kat (aday seçimi). Birincil metrik **Average Precision (AP)**.
- **Fold-local ön işleme:** Eksik doldurma, isteğe bağlı 1.–99. yüzdelik kırpma, Standard/MinMax/Robust ölçekleme ve one-hot yalnızca MLP **fit** alt kümesinde öğrenilir. Early-stop alt kümesine (%15), iç/dış doğrulama katına ve teste yalnızca `transform` uygulanır.
- **Model:** PyTorch MLP, `BCEWithLogitsLoss`, en fazla 150 epoch, early stopping (sabır 15, en iyi ağırlıkları geri yükler), `ReduceLROnPlateau` (×0,5, sabır 5).
- **Aramalar:** 6 manuel aday (her biri tek faktörü değiştirir: optimizer, ölçekleme, mimari, scheduler) ve her optimizer (SGD, Adam, AdamW) için 2 rastgele aday (`ParameterSampler`). Adaylar CV'den önce dosyaya yazılır, sonradan değiştirilmez.
- **Referanslar:** `DummyClassifier(prior)` ve `LogisticRegression` (Standard ölçekleme, `max_iter=2000`).
- **Nihai seçim kuralı (önceden tanımlı):** Tüm development üzerinde 3 katlı CV; iki yöntemin en iyi adayları arasında en yüksek ortalama AP kazanır, eşitlikte manuel. Dış CV ve test sonuçları seçimde kullanılmaz.
- **Nihai değerlendirme:** Seçilen konfigürasyon 3 farklı başlangıç seed'iyle eğitilir. Ana model önceden `primary` olarak ilan edilir. Etiketsiz tahminler kilitlenir, sonra test metrikleri ve bootstrap %95 güven aralıkları hesaplanır.

## 4. Tasarım kararları

| Karar | Gerekçe |
|---|---|
| `duration` çıkarıldı | Görüşme bitmeden bilinmez; kullanılırsa veri sızıntısı olur |
| `unknown` ayrı kategori | Eksik değer sayılmadı; `default` sütununda %20 olduğu için bilgi taşıyabilir |
| `pdays=999` silinmedi | `pdays_not_contacted` bayrağı üretildi, bu satırlarda `pdays=0` yapıldı (satırların %96'sı) |
| Aykırı değerler silinmedi | Gerçek müşteri davranışı; kırpma ve robust ölçekleme seçenek olarak denendi |
| Kopya satırlar silinmedi | `duration` çıkarılınca development'ta 13 tam kopya satır oluştu (hepsi negatif sınıf, oran %0,4). Test ile 4 satır örtüşüyor; etki ihmal edilebilir |
| Aynı katta aynı seed | Aynı (dış, iç) katta tüm adaylar aynı early-stop bölünmesi ve başlangıç seed'ini kullanır |
| Eşik 0,5 sabit | Eşik ayarı ve sınıf ağırlığı uygulanmadı; düşük Sensitivity bir sınırlama olarak raporlanır |

## 5. Sonuç özeti (seed 14046)

| Model | Dış CV AP (Ort. ± SD) | Test AP | Test ROC-AUC |
|---|---|---|---|
| Dummy (prior) | 0,110 ± 0,000 | 0,109 | 0,500 |
| Lojistik regresyon | 0,405 ± 0,055 | 0,454 | 0,778 |
| MLP — Manuel arama | 0,388 ± 0,051 | — | — |
| MLP — Random arama | 0,393 ± 0,044 | — | — |
| **Nihai MLP (R1, primary)** | — | **0,468** (%95 GA 0,367–0,581) | **0,779** (0,718–0,837) |

**Nihai model (R1):** SGD + momentum 0,9, tek gizli katman (32 nöron, tanh), lr ≈ 0,0099, weight decay 1e-3, batch 32, RobustScaler + kırpma, 63 girdi, 2081 parametre.

**Test ayrıntıları (primary):** Sensitivity 0,244 · Specificity 0,986 · Precision 0,688 · F1 0,361 · TP 22 / FP 10 / FN 68 / TN 724. Üç seed'de test AP 0,451–0,468 (ortalama 0,459 ± 0,009).

**Yorum**
- MLP, Dummy'yi açıkça geçer (AP yaklaşık 4 kat).
- MLP, lojistik regresyondan istatistiksel olarak ayrılamaz. Eşleştirilmiş bootstrap'ta AP farkının %95 aralığı (−0,012; +0,043) sıfırı içerir. Bu fark hesabı notebook'ta yoktur, ayrıca yapılmıştır; raporda kullanacaksanız notebook'a bir hücre olarak ekleyin.
- 12 aday arasında fark (AP 0,391–0,403), katlar arası SD'nin (0,02–0,045) altında kalır; nihai seçim fiilen bir beraberliktir.
- Model temkinlidir: "yes" dediğinde çoğu doğrudur, ama pozitiflerin yalnızca dörtte biri yakalanır. Yakalananların %77'si önceki kampanyası başarılı müşterilerdir.

## 6. Test etiketi kilitleme prosedürü (gerçek teslim)

1. Bölüm 3'teki `PAUSE_FOR_COMMIT = False` satırını `True` yapıp notebook'u çalıştırın. Kod, etiketsiz `results/test_predictions_locked.csv` dosyasını yazıp durur.
2. Bu dosyayı ve kodu **ayrı bir commit** ile GitHub'a yükleyin.
3. `results/.commit_confirmed` adlı boş bir dosya oluşturun ve notebook'u yeniden çalıştırın. Test etiketleri ancak bundan sonra okunur.

`results/lock_record.json` dosyasında kilitli dosyanın ve `final_hyperparameters.json` dosyasının SHA-256 değerleri bulunur.

## 7. Üretilen dosyalar

- **Tablolar (`results/`):** `dataset_split.csv`, `split_summary.csv`, `table1_*.csv` (EDA), `manual_search_results.csv`, `random_search_results.csv`, `outer_selection.csv`, `outer_cv_results.csv`, `outer_cv_summary.csv`, `test_predictions_locked.csv`, `test_metrics.csv`, `test_metrics_ci.csv`, `seed_stability_results.csv`, `error_analysis_*.csv`, `training_history.csv`, `run_log.csv`
- **Şekiller (`figures/`):** `fig1_nested_cv_flow`, `fig2a–d` (EDA), `fig3_mlp_architecture`, `fig4_training_curves`, `fig5_manual_vs_random`, `fig6_test_confusion_matrices`, `fig7_test_roc_pr`
- **Ayarlar (`configs/`):** `training.json`, `manual_candidates.json`, `random_candidates.json`, `search_space.json`, `final_hyperparameters.json`

## 8. Sık karşılaşılan sorunlar

| Sorun | Çözüm |
|---|---|
| `KeyError: 'student_id_last5'` | Ayar anahtarı kurulum hücresiyle kütüphane kodunda aynı olmalı; ikisini de `student_id_last5` yapın |
| `results/cache farklı bir seed ile üretilmiş` | `STUDENT_ID_LAST5` değiştirdiyseniz `results/` klasörünü silip yeniden çalıştırın |
| Colab'da sonuçlar kayboldu | `results/` ve `figures/` geçici diskte; oturum kapanmadan indirin |
| Sonuçlar README'dekinden biraz farklı | Farklı torch/scikit-learn sürümleri küçük sapma yaratabilir; raporda kendi çalıştırmanızın sayılarını kullanın |
| `PAUSE_FOR_COMMIT` ile `SystemExit` hatası | Beklenen davranış; commit atıp `.commit_confirmed` dosyasını oluşturun |

## 9. Sınırlamalar

- Test setinde yalnızca 90 pozitif örnek var; güven aralıkları geniştir.
- Dış CV'de n = 3 kat vardır; Ortalama ± SD bir güven aralığı değildir, katlar bağımsız tekrar değildir.
- Veri rastgele bölündü; müşteri kimliği olmadığı için kişi-bağımsız genelleme kanıtlanmış sayılmaz.
- Veri 2008–2010 Portekiz bankası kampanyasına aittir; başka dönem veya ülke için genellenemez.
- Sınıf ağırlığı veya eşik optimizasyonu uygulanmadı; Sensitivity'yi artırabilecek gelecek çalışmalardır.
- Random aramada yalnızca 6 aday vardır; "en iyi ayar bulundu" değil, "makul adaylar arasında anlamlı fark gözlenmedi" yorumu doğrudur.
- Lojistik regresyon ayarlanmadı ve development'ın tamamıyla eğitildi (MLP %85'iyle); küçük bir avantaj olabilir.

## 10. Tekrarlanabilirlik ve ortam

Aynı seed ve kütüphane sürümleriyle sonuçlar birebir tekrarlanır (sıfırdan iki çalıştırmada kilitli tahmin dosyası aynı SHA-256 değerini verdi). Süre sütunları makineye göre değişir. Geliştirme ortamı: Python 3.12, torch 2.15.0, scikit-learn 1.9.1, 1 CPU çekirdeği, GPU yok.

## 11. Veri kaynağı

Moro, S., Rita, P. ve Cortez, P. (2014). *Bank Marketing* [Veri seti]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0).
