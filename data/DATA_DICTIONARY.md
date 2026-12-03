# Kamus Data & Kontrak Fitur Pembelajaran Mesin (`T04` <-> `T12` / `T13`)

Dokumen ini mendefinisikan struktur dataset serta tata kelola privasi untuk pelatihan dan inferensi model pembelajaran mesin pada repositori **MaltaJaya AI (`T12`)**, mencakup:
1. **Dataset Primer Hasil Wrangling Tim Data Science (`T04` — `MASTER_PRODUK_ML_READY`)**: Digunakan untuk pelatihan langsung model klasifikasi 18 sub-kategori katalog produk serta model regresi estimasi harga wajar dan deteksi anomali salah ketik harga katalog (`CatalogModelPredictor`).
2. **Dataset Kontrak Fitur Risiko Keterlambatan Piutang (`T02` / `T12`)**: Digunakan untuk menghasilkan artefak model risiko piutang (`ReceivableRiskPredictor` / `artifacts/risk_model.joblib`) yang mengikuti skema 8 fitur kontrak `T02` agar siap disajikan pada tahap pengembangan layanan API (`T13`), sesuai mitigasi risiko `R03`.

---

## 1. Kebijakan Privasi & Pemisahan Lingkungan Data

1. **`data/raw_private/` (Diblokir oleh `.gitignore` — Hanya Lokal Pelatihan)**
   - Memuat berkas asli hasil olahan internal tim Data Science (`KENAN_ML_Ready.xlsx`, `master_produk_ml_ready.csv`, dan `audit_excluded_rows.csv`).
   - Dilarang dipublikasikan ke repositori Git publik karena bundel Excel operasional turut memuat daftar harga jual riil keseluruhan SKU serta lembar verifikasi absensi/slip gaji karyawan (`ABSENSI_VERIFIED` dan `PAYROLL_VERIFIED` yang oleh kamus data DS berstatus `Audit / Non-ML`).
2. **`data/processed/ds_catalog_contract_template.csv` & `data/processed/ds_feature_contract_template.csv` (Tersedia di Repositori)**
   - Menyimpan skema kolom baku tanpa data rahasia sebagai kontrak integrasi lintas jalur belajar Data Science (`T04`) dan AI Engineer (`T12`/`T13`).
3. **`data/synthetic/catalog_ml_synthetic.csv` & `data/synthetic/receivables_synthetic.csv` (Tersedia di Repositori)**
   - Cermin data sintetis berlabel (`SYN-xxxx` dan `CUST-ANON-xxx`) agar peninjau kode atau pipeline *Continuous Integration* (CI) di lingkungan publik tetap dapat menjalankan ulang skrip pelatihan dan pengujian otomatis tanpa akses ke `data/raw_private/`.

---

## 2. Kamus Data Katalog Produk Hasil Wrangling Data Science (`MASTER_PRODUK_ML_READY` — `2.896` Baris)

Dari `2.911` baris katalog awal UMKM, tim Data Science (`T04`) mengekstraksi **`2.896` baris bersih siap latih** dan memisahkan **`15` baris anomali audit** (`AUDIT_EXCLUDED_ROWS`: harga kosong, duplikasi konflik SKU, serta *outlier* salah ketik nominal `Rp53.700` vs `Rp537.000`).

| Nama Kolom | Tipe Data | Peran di Pipeline ML | Proporsi Kosong | Deskripsi & Aturan Anti-Kebocoran Data |
|---|---|---|---:|---|
| `product_uid` | `string` | ID Pelacak (Dibuang saat `fit`) | `0,00%` | Kode unik anonim (`PRD-0001` s/d `PRD-2911`) untuk pelacakan baris saat pembagian latih/uji. Dilarang masuk sebagai fitur model. |
| `kategori` | `categorical` (`2` kelas) | Fitur (`OneHotEncoder`) | `0,00%` | Kategori induk produk: `PATUNG` (`1.730` baris) atau `SALIB` (`1.166` baris). |
| `sub_kategori_clean` | `categorical` (`18` kelas) | **Target Klasifikasi** / Fitur Regresi | `0,00%` | Sub-kategori bersih terstandarisasi dengan distribusi tidak seimbang (`466` baris `SALIB DINDING/GANTUNG KAYU` berbanding `15` baris `SALIB DINDING/GANTUNG MOTIF MALTA`, rasio `31,1 : 1`). |
| `nama_barang` | `string` | Fitur Teks (`TfidfVectorizer` 1–2 gram) | `0,00%` | Nama produk ternormalisasi ejaan (contoh: `PT MARIA TANGAN TERBUKA 12CM BIRU`). |
| `ukuran_cm_clean` | `float` (`cm`) | Fitur Numerik (`4` s/d `300` cm) | `6,04%` (`175` baris) | Dimensi tinggi/panjang produk. Imputasi median kelompok dihitung **hanya pada `X_train`**: dikelompokkan per `kategori` pada tugas klasifikasi `sub_kategori_clean` (mencegah kebocoran label target) dan dikelompokkan per `sub_kategori_clean` pada tugas regresi harga. |
| `is_ukuran_missing` | `integer` (`0`/`1`) | Fitur Biner | `0,00%` | Bernilai `1` jika `ukuran_cm_clean` kosong (dominan pada `TEMPAT LILIN` `77,97%` dan `PERJAMUAN` `45,83%` yang dinamai berdasarkan tipe, bukan tinggi cm). |
| `ukuran_source` | `categorical` | Kolom Audit (Dibuang saat `fit`) | `0,00%` | Asal pencatatan ukuran (`ORIGINAL`, `RECOVERED_KODE`, `RECOVERED_NAMA`, `MISSING`); wajib dibuang sebelum pelatihan. |
| `bahan_kayu` | `categorical` (`5` kelas) | Fitur (`OneHotEncoder`) | `0,00%` | Material produk (`NON_KAYU_RESIN`, `KAYU_JATI`, `KAYU_SONO`, `KAYU_HITAM`, `KAYU_LAIN`). |
| `finishing_warna` | `categorical` (`14` kelas) | Fitur (`OneHotEncoder`) | `0,00%` | Varian pewarnaan/penyelesaian akhir (`KLASIK`, `BATIK_TULIS`, `BATIK_KAIN`, `BATIK_LAIN`, `GOLD`, `SILVER`, `TEMBAGA`, `IVORY`, `MUTIARA`, `BIRU`, `PUTIH`, `COKLAT`, `WARNA`, `LAINNYA`). |
| `is_set_paket` | `integer` (`0`/`1`) | Fitur Biner | `0,00%` | Penanda produk bundel/set/jalan salib yang memiliki lonjakan harga signifikan dibanding satuan. |
| `is_kristen_tanpa_korpus` | `integer` (`0`/`1`) | Fitur Biner | `0,00%` | Penanda salib polos tanpa korpus yang rata-rata lebih ekonomis pada ukuran setara. |
| `is_batik` | `integer` (`0`/`1`) | Fitur Biner | `0,00%` | Penanda motif batik tulis/kain dengan premi pengerjaan rias manual. |
| `is_dinding` | `integer` (`0`/`1`) | Fitur Biner | `0,00%` | Penanda varian gantung/dinding. |
| `is_duduk_meja` | `integer` (`0`/`1`) | Fitur Biner | `0,00%` | Penanda varian duduk/meja/altar. |
| `panjang_nama_kata` | `integer` | Fitur Numerik | `0,00%` | Jumlah token kata pada `nama_barang` sebagai proksi kelengkapan atribut varian. |
| `harga_jual` | `integer` (`Rp`) | Target Evaluasi Regresi (Asli) | `0,00%` | Harga jual resmi dalam Rupiah penuh (median `Rp94.000`, rentang `Rp13.000` – `Rp48.300.000`, miring kanan ekstrem). Dipakai khusus untuk evaluasi metrik skala Rupiah (`MAE`, `MdAE`, `MAPE`) dan **tidak dimasukkan sebagai fitur pada klasifikasi `sub_kategori_clean`** agar model tetap dapat mengklasifikasikan SKU baru yang harganya belum ditetapkan. |
| `log1p_harga_jual` | `float` | **Target Pelatihan Regresi** | `0,00%` | Transformasi $\ln(1 + \text{harga\_jual})$ untuk menstabilkan varians target saat pelatihan model regresi. |

---

## 3. Kamus Data Kontrak Fitur Klasifikasi Risiko Piutang (`POST /ai/v1/risk-predict`)

| Nama Kolom | Tipe Data | Wajib di API | Deskripsi & Aturan Bisnis |
|---|---|---|---|
| `customer_ref` | `string` | Ya | Kode referensi anonim pelanggan/mitra toko (`CUST-ANON-001`). Dilarang memuat nama asli toko. |
| `is_synthetic_data` | `boolean` | Ya | Penanda apakah baris berasal dari generator sintetis (`True`) atau hasil *wrangling* operasional (`False`). |
| `default_term_days` | `integer` | Ya | Kesepakatan jatuh tempo standar mitra toko dalam satuan hari (`30`, `45`, `60`, atau `90`). |
| `current_balance` | `integer` | Ya | Saldo piutang berjalan yang belum dilunasi saat titik observasi (Rupiah penuh, `>= 0`). |
| `total_debit_6m` | `integer` | Ya | Akumulasi nilai pengadaan nota tempo (debit piutang) dalam 6 bulan terakhir (Rupiah penuh). |
| `total_credit_6m` | `integer` | Ya | Akumulasi pembayaran cicilan/pelunasan (kredit piutang) dalam 6 bulan terakhir (Rupiah penuh). |
| `payment_ratio` | `float` | Opsional (`null` diimputasi) | Rasio `total_credit_6m / total_debit_6m` pada rentang `[0.0, 1.0]`. |
| `avg_days_to_pay` | `float` | Opsional (`null` diimputasi) | Rata-rata durasi hari pelunasan nota historis (`NaN` bagi mitra baru tanpa nota tertutup). |
| `open_bon_count` | `integer` | Ya | Jumlah lembar nota/bon tempo yang masih berstatus belum lunas (`>= 0`). |
| `days_since_last_payment` | `integer` | Ya | Selisih hari sejak pembayaran terakhir diterima hingga tanggal evaluasi (`>= 0`). |
| `is_late` | `integer` (`0`/`1`) | Hanya saat *training* | Label target klasifikasi: `1` = berisiko terlambat melampaui `default_term_days + GRACE_DAYS` (`7` hari), `0` = lancar. |
