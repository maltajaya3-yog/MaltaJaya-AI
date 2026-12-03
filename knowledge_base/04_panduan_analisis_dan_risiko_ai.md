# Rujukan Tata Kelola Sistem Internal, Piutang Mitra, dan Analitik AI Maltajaya

## Integrasi Pencatatan Internal dari Gudang hingga Buku Kas
Seluruh pesanan yang telah difiksasi melalui Admin Penjualan dicatat ke dalam aplikasi web internal berbasis peran (`inventory`, `produksi`, `qc`, dan `owner_manager`):
1. Penerbitan Nota Penjualan A4 secara atomik mengurangi stok barang jadi di gudang dan mencatat mutasi keluar.
2. Batch produksi perajin hanya menambah stok barang jadi serta dasar gaji borongan apabila telah dinyatakan **Lolos QC**.
3. Nota tunai dan pembayaran cicilan piutang nota tempo tercatat otomatis ke dalam **Buku Kas Bulanan** dan **Buku Piutang per Toko**.

## Pendukung Keputusan Risiko Piutang & Privasi Data
Untuk membantu Owner dan Manajer mengelola portofolio sekitar 200 mitra toko tempo, modul analitik internal menyediakan skor risiko keterlambatan pembayaran (`rendah < 0,40`, `sedang 0,40–0,64`, `tinggi >= 0,65`) beserta ringkasan naratif eksekutif yang selalu menyamarkan identitas asli toko demi menjaga kerahasiaan data mitra UMKM.
