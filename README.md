# MaltaJaya AI — Pemodelan Pembelajaran Mesin (`T12`) & Modul RAG Triase Katalog B2B

Repositori pemodelan pembelajaran mesin, evaluasi eksperimen, serta modul kecerdasan percakapan berbasis **Retrieval-Augmented Generation (RAG)** untuk **Sistem Manajemen Operasional dan Administrasi Terpadu UMKM Kerajinan Maltajaya** (Tim Capstone `A26-CS197`).

Lingkup modul pada repositori ini mencakup:
1. **Pemodelan Katalog Produk Berbasis Dataset Data Science (`T04` -> `T12`)**: Dilatih langsung di atas **2.896 SKU bersih** hasil *data wrangling* tim Data Science (`MASTER_PRODUK_ML_READY`) untuk mengklasifikasikan 18 sub-kategori produk kerajinan serta mengestimasi harga wajar dan mendeteksi dini salah ketik nominal katalog (seperti kasus nyata kurang satu angka nol `Rp53.700` vs `Rp537.000` pada audit katalog UMKM).
2. **Pemodelan Klasifikasi Risiko Keterlambatan Piutang Toko (`T12`)**: Menghasilkan pipeline prapemrosesan, penanganan ketidakseimbangan kelas (`SMOTE`), penyetelan *hyperparameter*, dan artefak model terlatih (`artifacts/risk_model.joblib`) sesuai skema 8 fitur kontrak `T02` untuk diintegrasikan ke layanan REST API pada tahap `T13`.
3. **Modul Asisten Cek Stok, FAISS RAG, & Triase Mitra B2B (Telegram -> Konversi WhatsApp)**: Menjawab pertanyaan ketersediaan 18 lini patung/salib secara instan menggunakan *Stock Banding* (tanpa membocorkan harga grosir maupun jumlah stok gudang mentah), menjawab standar *packing* peti kayu melalui **FAISS RAG**, menolak pertanyaan luar konteks melalui *guardrail*, meneruskan eskalasi keluhan otomatis ke **Owner/Manajer (Pak Mahmudi)**, serta mengarahkan calon pembeli langsung ke **WhatsApp Resmi Admin (`wa.me` *pre-filled*)** untuk penerbitan Nota A4.

---

## 1. Permasalahan Bisnis, Pengguna Sasaran, dan Penanganan Sebelumnya

### Permasalahan yang Diselesaikan & Penanganan Sebelumnya
UMKM Kerajinan Maltajaya (Studio Malta) di Bantul memproduksi dan mendistribusikan ribuan varian patung fiberglass serta salib kayu secara *business-to-business* (B2B) dengan skema pembayaran tunai dan tempo ke sekitar **200 mitra toko rohani**, gereja, serta paroki di seluruh Indonesia:
1. **Inkonsistensi Kategori & Risiko Salah Ketik Harga pada 2.911 SKU Excel**: Sebelumnya master katalog dikelola manual pada lembar kerja Excel dengan penamaan sub-kategori tidak seragam, **175 SKU tanpa ukuran cm**, baris tanpa harga (`PRD-0565`), hingga salah ketik nominal seperti `SG LENGKUNG 70CM COKLAT` (`PRD-2207`) yang tertulis **`Rp53.700`** padahal harga seri setara adalah **`Rp537.000`** (berisiko menimbulkan selisih rugi `Rp483.300` per unit saat dikutip ke nota).
2. **Pencatatan Piutang Tempo Terfragmentasi Tanpa Prioritas Penagihan**: Buku piutang nota tempo sebelumnya tersebar di banyak lembar Excel dan ruang chat WhatsApp terpisah, sehingga Owner dan Manajer harus memeriksa satu per satu untuk mengetahui toko mana yang berisiko terlambat melampaui jatuh tempo.
3. **Tumpukan Chat Pertanyaan Stok & Prosedur Berulang**: Sebagian besar chat masuk harian menanyakan ketersediaan ukuran patung/salib, pilihan kayu (jati/sono/hitam), motif batik tulis, atau aturan peti kayu luar pulau sebelum calon pembeli benar-benar siap menerbitkan pesanan nota bersama admin.

### Pengguna Sasaran
- **Owner & Manajer Internal (`owner_manager`) serta Admin Penjualan**: Memanfaatkan skor risiko keterlambatan piutang mitra toko (`ReceivableRiskPredictor`), validasi otomatis sub-kategori serta kewajaran harga SKU (`CatalogModelPredictor`), dan notifikasi otomatis di Telegram ketika masuk keluhan kiriman dari mitra.
- **Mitra Toko Rekanan & Calon Pemesan (Kanal Pra-Penjualan Telegram)**: Mengecek ketersediaan stok barang jadi 24/7 melalui menu tombol ramah pengguna tanpa kunci PIN rumit, lalu beralih satu ketukan ke WhatsApp resmi perusahaan saat siap memesan Nota A4.

---

## 2. Sumber Data, Tata Kelola Privasi, dan Pustaka yang Digunakan

### Daftar Sumber Data & Status Label
| Berkas / Sumber | Jenis, Label, & Asal Data | Kegunaan | Kebijakan Privasi & Keterbatasan |
|---|---|---|---|
| `data/raw_private/master_produk_ml_ready.csv` & `audit_excluded_rows.csv` (`KENAN_ML_Ready.xlsx`) | **Data Primer Operasional (`is_synthetic_data = False`)** hasil *data wrangling* tim Data Science (`T04`) atas katalog UMKM: **2.896 baris bersih** (17 kolom, berlabel 18 kelas `sub_kategori_clean` & `log1p_harga_jual`) + **15 baris audit anomali** | Pelatihan utama, validasi silang 5-lipat, penyetelan *hyperparameter*, evaluasi *hold-out*, dan uji deteksi salah ketik harga pada `T12` | Disimpan lokal pada folder `data/raw_private/` yang diblokir `.gitignore` agar daftar harga grosir penuh serta lembar verifikasi slip gaji karyawan pada bundel Excel tidak pernah bocor ke repositori Git publik |
| `data/processed/ds_catalog_contract_template.csv` & `data/synthetic/catalog_ml_synthetic.csv` | Templat skema 17 kolom `MASTER_PRODUK_ML_READY` & cermin sintetis berlabel (`SYN-0001`..`0348`) | Menjamin skrip pelatihan dan pengujian otomatis di repositori publik / CI tetap dapat dijalankan ulang tanpa berkas privat | Nilai harga dan nama pada `catalog_ml_synthetic.csv` murni sintetis untuk pengujian reproduksibilitas kode |
| `data/synthetic/receivables_synthetic.csv` & `data/processed/ds_feature_contract_template.csv` | Dataset sintetis berlabel (`is_synthetic_data = True`, 240 mitra anonim `CUST-ANON-001`..`240`) sesuai kontrak 8 fitur `T02` + **1 sampel validasi lapangan anonim `MITRA-TGR-01`** hasil agregasi buku kartu piutang 6 bulan (Mei–Nov 2026) dari PIC UMKM | Pelatihan dan evaluasi model klasifikasi risiko keterlambatan piutang sesuai mitigasi risiko `R03` serta uji kesesuaian terhadap pola kartu piutang riil UMKM | Digunakan untuk pelatihan populasi multi-toko karena kartu piutang UMKM masih terpisah per toko dan bersifat rahasia; nama asli toko pada sampel validasi `MITRA-TGR-01` disamarkan penuh |
| `GET /api/v1/products` (`MaltaJaya-Backend`) & `data/synthetic/catalog_snapshot_synthetic.json` | Data stok barang jadi *live* via akun layanan ber-role `produksi` (otomatis tanpa field harga jual) dengan *fallback* snapshot 60 SKU di 18 lini | Pengecekan ketersediaan stok instan dengan teknik *Stock Banding* (*Tersedia* / *Stok Terbatas* / *Pesanan Cetak*) | Tidak pernah menampilkan angka stok persis gudang maupun harga per SKU ke penanya eksternal |
| `data/synthetic/partner_feedback_sentiment.csv` & `partner_inquiry_intents.csv` | Korpus sintetis berlabel bebas duplikasi (178 kalimat sentimen 2 kelas & 176 kalimat pertanyaan 4 intent) | Pelatihan model deteksi keluhan mitra (`positif_apresiasi` vs `negatif_keluhan`) dan router 4 intent percakapan | Mencakup bahasa chat B2B informal Indonesia; variasi pesan riil perlu diperkaya berkala |
| `knowledge_base/*.md` | Empat dokumen spesifikasi 18 sub-kategori patung/salib, prosedur pemesanan Nota A4, standar *packing* peti kayu, dan klaim kiriman | Basis pengetahuan indeks vektor FAISS untuk sistem RAG | Tidak memuat data rahasia perusahaan |

### Daftar Pustaka Utama
- **Pemodelan & Pengolahan Data**: `scikit-learn==1.9.1`, `imbalanced-learn==0.14.2` (`SMOTE`), `pandas==3.1.1`, `numpy==2.5.5`, `joblib==1.6.0`.
- **Pencarian Vektor RAG & Bot Mandiri**: `faiss-cpu==1.16.0` (`IndexFlatIP`), `google-genai==3.6.1` (opsional *embedding*/sintesis jawaban RAG), `httpx==0.29.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.3`.

---

## 3. Tahapan Prapemrosesan Data dan Rekayasa Fitur Bebas Kebocoran

Eksperimen lengkap beserta visualisasi distribusi dan analisis per tahap terdokumentasi di tiga notebook terverifikasi:
- [`notebooks/01_ds_catalog_modeling.ipynb`](notebooks/01_ds_catalog_modeling.ipynb) — Pemodelan utama pada dataset hasil olahan tim Data Science (`MASTER_PRODUK_ML_READY`, `2.896` SKU).
- [`notebooks/02_receivable_risk_modeling.ipynb`](notebooks/02_receivable_risk_modeling.ipynb) — Pemodelan klasifikasi risiko keterlambatan piutang kontrak `T02` (`240` mitra).
- [`notebooks/03_b2b_nlp_models.ipynb`](notebooks/03_b2b_nlp_models.ipynb) — Pemodelan klasifikasi sentimen keluhan mitra (2 kelas) & router 4 intent.

Tahapan prapemrosesan utama:
1. **Pembagian Data Ketat Sebelum *Fitting* (*Strict Train-Test Split*)**:
   Baik pada katalog DS (`2.316` latih / `580` uji berstrata) maupun piutang toko (`192` latih / `48` uji berstrata), pembagian dilakukan **sebelum** menghitung median imputasi, kosakata TF-IDF, *One-Hot Encoding*, penskalaan `RobustScaler`, maupun *oversampling* `SMOTE`. Kolom identitas/audit (`product_uid`, `ukuran_source`, `customer_ref`) dibuang sebelum `fit`.
2. **Penanganan Nilai Hilang Kontekstual (*MNAR*) Tanpa Kebocoran Target**:
   - Pada katalog DS (`175` baris / `6,04%` `ukuran_cm_clean` kosong yang terkonsentrasi pada `TEMPAT LILIN` `77,97%` dan `PERJAMUAN` `45,83%`), seluruh baris dipertahankan memakai indikator `is_ukuran_missing` disertai `HierarchicalCatalogPreprocessor` pada `X_train`: dikelompokkan per `kategori` pada klasifikasi `sub_kategori_clean` (tanpa menyertakan `harga_jual` agar bebas kebocoran target) dan dikelompokkan per `sub_kategori_clean` pada regresi `log1p_harga_jual`.
   - Pada data piutang, `payment_ratio` kosong (`2,92%`) direkonstruksi aljabar dari `total_credit_6m / total_debit_6m`, sementara `avg_days_to_pay` kosong (`5,00%`, mitra baru) diberi indikator `missing_avg_days_to_pay` dan imputasi median `X_train`.
3. **Rekayasa Fitur Domain & Representasi Teks**:
   - Katalog DS: `TfidfVectorizer(ngram_range=(1, 2), max_features=2200, sublinear_tf=True)` pada `nama_barang`, `OneHotEncoder(handle_unknown='ignore')` pada `kategori`, `bahan_kayu`, dan `finishing_warna`, transformasi elastisitas ukuran `log1p_ukuran_cm` dengan `RobustScaler`, serta 6 indikator biner varian.
   - Piutang Toko: Fitur rasio `days_over_term`, `balance_to_debit_ratio`, dan `payment_gap_to_term_ratio` dengan `RobustScaler`.

---

## 4. Penanganan Ketidakseimbangan Kelas & Penyetelan Hyperparameter

### A. Klasifikasi 18 Sub-Kategori Katalog DS (`MASTER_PRODUK_ML_READY` — Rasio `31,07 : 1`)
Distribusi 18 kelas sub-kategori timpang antara `SALIB DINDING/GANTUNG KAYU` (`466` SKU / `16,09%`) dan `SALIB DINDING/GANTUNG MOTIF MALTA` (`15` SKU / `0,52%`). Perbandingan *5-Fold Stratified Cross-Validation* (**Macro F1-Score**) pada data latih sebelum penyetelan parameter:

| Keluarga Model | Tanpa Penanganan (`none`) | `class_weight='balanced'` | Oversampling `SMOTE` (di dalam fold latih) | Dampak Penanganan |
|---|---:|---:|---:|---|
| Logistic Regression | 0,9515 | **0,9754** | 0,9701 | `class_weight='balanced'` menaikkan CV Macro-F1 sebesar **`+0,0239` (`+2,39%`)** pada kelas minoritas |
| Calibrated LinearSVC | 0,9819 | 0,9819 | **0,9930** | `SMOTE` (`k_neighbors=3`) menaikkan CV Macro-F1 sebesar **`+0,0111`** ke **`0,9930`** (std antar-fold `0,0075`) |
| Random Forest | **0,9624** | 0,9598 | 0,9594 | Partisi pohon pada token unigram spesifik sudah stabil tanpa sintesis sampel |

Setelah penyetelan `GridSearchCV` (*5-Fold Stratified*):
- **Calibrated LinearSVC (`SMOTE`)**: Optimal pada `estimator__C=0.5` dengan **CV Macro-F1 `0,9930`**.
- **Logistic Regression (`class_weight='balanced'`)**: CV Macro-F1 naik dari `0,9754` ke **`0,9896`** (`+0,0142`) pada `C=10.0`.
- **Random Forest (`none`)**: CV Macro-F1 naik dari `0,9624` ke **`0,9728`** (`+0,0104`) pada `n_estimators=240`, `max_depth=32`, `min_samples_leaf=1`.

### B. Klasifikasi Risiko Keterlambatan Piutang (`is_late` — `77,92%` Lancar vs `22,08%` Terlambat)
Pada dataset piutang (`240` mitra), `SMOTE` meningkatkan CV F1 *Random Forest* dari `0,8336` menjadi `0,8588` (`+2,52%`) dan *Gradient Boosting* dari `0,8208` menjadi `0,8478` (`+2,70%`). Penyetelan `GridSearchCV` menaikkan CV F1 *Random Forest* lebih lanjut menjadi **`0,8847`** (`+2,59%`). Selain evaluasi pada *hold-out test set*, model juga divalidasi terhadap rekap 6 bulan terakhir (Mei–November 2026) dari sampel kartu piutang operasional UMKM yang disamarkan (**`MITRA-TGR-01`**, `7` transaksi `BON` + `ONGKIR` senilai `Rp22.396.200`, pembayaran transfer & `DP` `Rp22.406.600`, rata-rata pelunasan `9,86` hari) baik pada posisi tutup buku (`risk_score = 0,0000`, `rendah`) maupun posisi bon aktif berjalan 12 hari (`risk_score = 0,0002`, `rendah`), selaras penuh dengan rekam jejak aktual mitra tersebut.

---

## 5. Perbandingan Model dan Alasan Pemilihan Model Terbaik

### A. Dataset Data Science (`T04`): Klasifikasi 18 Sub-Kategori Katalog (`580` Sampel Uji *Hold-Out*)
| Model / Konfigurasi | Strategi Imbalance | 5-Fold CV Macro-F1 | Test Macro-F1 | 95% Bootstrap CI Macro-F1 | Test Weighted-F1 | Test Precision (Macro) | Test Recall (Macro) | Test Accuracy |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Dummy Majority Baseline | `none` | 0,0000 | 0,0154 | `[0,0130, 0,0181]` | 0,0443 | 0,0089 | 0,0556 | 0,1603 |
| **Calibrated LinearSVC (`calibrated_linear_svc_v1`)** | **`smote`** | **0,9930** | **0,9879** | **`[0,9525, 1,0000]`** | **0,9949** | **0,9839** | **0,9939** | **0,9948** |
| Logistic Regression (`logistic_regression_v1`) | `class_weight_balanced` | 0,9896 | 0,9833 | `[0,9494, 0,9974]` | 0,9897 | 0,9805 | 0,9883 | 0,9897 |
| Random Forest (`random_forest_v1`) | `none` | 0,9728 | 0,9822 | `[0,9428, 0,9962]` | 0,9880 | 0,9791 | 0,9877 | 0,9879 |

**Alasan Pemilihan `calibrated_linear_svc_v1`**: Meraih skor tertinggi pada validasi silang (**`0,9930`**) maupun data uji (**Test Macro-F1 `0,9879`**, **Weighted-F1 `0,9949`**, serta seimbang antara `PATUNG` `0,9949` dan `SALIB` `0,9791`), menghasilkan probabilitas terkalibrasi, dan berukuran ramping (`546,6 KB`).

### B. Dataset Data Science (`T04`): Regresi Harga Wajar & Deteksi Salah Ketik Katalog (`580` Sampel Uji *Hold-Out*)
| Model Regresi (`log1p_harga_jual`) | Parameter Terbaik (`GridSearchCV`) | 5-Fold CV RMSE (log) | Test $R^2$ (log) | 95% Bootstrap CI $R^2$ | Test RMSE (log) | Median Abs. Error (`Rp`) | Test MAPE (`%`) |
|---|---|---:|---:|---|---:|---:|---:|
| Dummy Median Baseline | `strategy='median'` | 1,4353 | -0,0772 | `[-0,1084, -0,0523]` | 1,5006 | Rp53.000 | 78,88% |
| **Gradient Boosting (`gradient_boosting_regressor_v1`)** | `n_estimators=260, lr=0.12, max_depth=6` | **0,1804** | **0,9745** | **`[0,9604, 0,9843]`** | **0,2310** | **Rp3.434** | **9,01%** |
| Ridge Regression (`ridge_regression_v1`) | `alpha=0.5` | 0,2101 | 0,9780 | `[0,9697, 0,9843]` | 0,2144 | Rp4.419 | 11,09% |
| Random Forest Regressor (`random_forest_regressor_v1`) | `n_estimators=180, max_depth=28` | 0,2271 | 0,9641 | `[0,9381, 0,9816]` | 0,2739 | Rp1.214 | 8,52% |

**Alasan Pemilihan `gradient_boosting_regressor_v1`**: Mencapai galat generalisasi 5-Fold CV terendah (**`0,1804`**), **MAPE `9,01%`**, ukuran artefak `303,8 KB`, serta pada uji 15 baris audit DS otomatis menangkap salah ketik 10x lipat **`PRD-2207` (`SG LENGKUNG 70CM COKLAT`, tertulis `Rp53.700` vs estimasi `Rp520.000`, SKU kembar `Rp537.000`)** sebagai `underpriced_typo_risk` dan mengestimasi harga wajar bagi SKU tanpa harga **`PRD-0565`**.

### C. Klasifikasi Risiko Piutang (`T12`) & Model NLP Triase Mitra B2B
| Tugas Pemodelan | Model Terpilih vs Pembanding | 5-Fold CV F1 | Hold-out Test F1 | Precision | Recall | Ukuran Artefak |
|---|---|---:|---:|---:|---:|---:|
| **Risiko Keterlambatan Piutang (`is_late`)** | **Random Forest + `SMOTE` (`0,8847` CV)** vs Gradient Boosting (`0,8760`) & Logistic Regression (`0,8618`) | **0,8847** | **0,9167** | **0,8462** | **1,0000** | 293 KB |
| **Sentimen Keluhan Mitra (2 Kelas)** | **TF-IDF + Complement NB (`0,9926` CV)** vs Logistic Regression (`0,9846`) & Random Forest (`0,9760`) | **0,9926** | **1,0000** | **1,0000** | **1,0000** | 48 KB |
| **Router 4 Intent Chat Mitra** | **TF-IDF + Logistic Regression (`0,8755` CV)** vs Complement NB (`0,8743`) & Random Forest (`0,7873`) | **0,8755** | **0,8063 (Macro)** | **0,8285** | **0,8056** | 64 KB |

---

## 6. Sistem RAG FAISS, Guardrail 12 Topik Luar Konteks, & Bot Triase Telegram -> WhatsApp

1. **Orkestrasi Percakapan Multi-Giliran + Stock Banding Dinamis + FAISS RAG (`app/rag/`)**:
   - `tanya_produk_stok`: Mengecek ketersediaan stok langsung ke API `MaltaJaya-Backend` (`live_backend_api`, *cache* 8 detik) di 18 lini patung dan salib tanpa membocorkan harga per SKU maupun angka stok gudang mentah, dilengkapi ringkasan koleksi siap kirim dan dukungan konteks lanjutan (*multi-turn*).
   - `pemesanan_nota`: Menjelaskan kisaran umum harga berdasarkan ukuran, layanan pesanan *custom* (ukuran, warna/motif Batik Tulis, maupun bentuk khusus), ketentuan pembelian satuan vs grosir dan pembayaran tempo, serta mengarahkan calon pemesan ke tombol resmi `https://wa.me/<nomor_perusahaan>?text=...`.
   - `keluhan_komplain`: Menjalankan model sentimen 2 kelas pada laporan kendala nyata (membedakannya dari pertanyaan garansi pra-beli) dan mengirimkan *alert* eskalasi otomatis ke Telegram Owner/Manajer (`OWNER_TELEGRAM_CHAT_ID`).
   - `info_pengiriman_prosedur`: Menjawab pengemasan peti kayu luar pulau, jaminan klaim `2 x 24 jam`, perawatan bahan, serta lokasi/jam kerja melalui **FAISS (`IndexFlatIP`)** berbasis vektor TF-IDF ternormalisasi L2.
2. **Hasil Pengujian Otomatis (`94` Skenario `pytest` & `12/12` Evaluasi Guardrail)**:
   Seluruh **94 pengujian unit dan skenario percakapan** (`tests/test_ml_models.py`, `tests/test_rag_and_triage_bot.py`, `tests/test_conversational_scenarios.py`) serta **12/12 pertanyaan luar konteks (`100%`)** pada `scripts/evaluate_guardrail.py` lulus penuh.

---

## 7. Panduan Handoff Artefak Model untuk Pengembangan Layanan FastAPI (`T13`)

Seluruh artefak model terlatih di folder `artifacts/` telah dibungkus dalam antarmuka Python murni pada [`app/ml/predictors.py`](app/ml/predictors.py) agar pengembang PIC **`T13`** dapat langsung memakainya di dalam endpoint FastAPI tanpa menulis ulang logika prapemrosesan:

```python
from app.ml.predictors import CatalogModelPredictor, ReceivableRiskPredictor

# 1. Prediksi risiko keterlambatan piutang sesuai 8 fitur kontrak T02
risk_model = ReceivableRiskPredictor()
risk_model.load()
risk_result = risk_model.predict_features(
    customer_ref="CUST-ANON-01",
    features={
        "default_term_days": 60,
        "current_balance": 2470000,
        "total_debit_6m": 11200000,
        "total_credit_6m": 8730000,
        "payment_ratio": 0.7795,
        "avg_days_to_pay": 66.0,
        "open_bon_count": 2,
        "days_since_last_payment": 15,
    },
)

# 2. Klasifikasi sub-kategori & audit salah ketik harga katalog DS (T04)
catalog_model = CatalogModelPredictor()
catalog_model.load()
audit_result = catalog_model.analyze_sku(
    nama_barang="SG LENGKUNG 70CM COKLAT",
    kategori="SALIB",
    ukuran_cm=70.0,
    input_price_idr=53700,
)
```

---

## 8. Cara Menjalankan Pelatihan, Pengujian, & Bot Telegram Mandiri

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env

# Latih ulang seluruh model & bangun indeks vektor FAISS
.venv/bin/python scripts/train_catalog_models.py
.venv/bin/python scripts/train_risk_model.py
.venv/bin/python scripts/train_nlp_models.py
.venv/bin/python scripts/build_rag_index.py

# Jalankan pengujian unit dan evaluasi 12 skenario guardrail luar konteks
.venv/bin/pytest -v
.venv/bin/python scripts/evaluate_guardrail.py

# Jalankan bot triase stok Telegram mandiri (mode long-polling setelah mengisi TELEGRAM_BOT_TOKEN di .env)
.venv/bin/python scripts/run_telegram_bot.py
```
