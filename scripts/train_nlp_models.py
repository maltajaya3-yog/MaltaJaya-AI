import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import ARTIFACTS_DIR, DATA_DIR
from app.ml.text_utils import IndonesianTextNormalizer


def build_partner_feedback_dataset(seed: int = 42) -> pd.DataFrame:
    """Bangun korpus sintetis berlabel ulasan & umpan balik mitra/pelanggan (2 kelas unik).

    Kelas 0 (`positif_apresiasi`): Apresiasi kualitas patung/salib, konfirmasi barang tiba aman,
    kepuasan layanan packing kayu, atau konfirmasi kelancaran pesanan.
    Kelas 1 (`negatif_keluhan`): Komplain kerusakan fisik kiriman (retak/patah/cat mengelupas),
    keterlambatan ekspedisi, salah ukuran/kode SKU, atau ketidakpuasan layanan yang wajib
    dieskalasi ke pemilik usaha (Owner/Manajer).
    """
    rng = np.random.default_rng(seed)

    products = [
        "Patung Bunda Maria 60 cm",
        "Patung Keluarga Kudus",
        "Patung Hati Kudus Yesus",
        "Patung Santo Yosef 40 cm",
        "Salib Dinding Kayu 50 cm",
        "Salib Altar Fiberglass",
        "Patung Malaikat Pelindung",
        "Patung Pieta 35 cm",
    ]
    cities = ["Surabaya", "Semarang", "Jakarta", "Bandung", "Medan", "Makassar", "Flores", "Pontianak"]
    batches = ["2 peti", "10 unit", "15 pcs", "satu partai", "kiriman minggu ini", "pesanan paroki"]

    pos_patterns = [
        "Kiriman {prod} tujuan {city} sudah sampai dengan aman, peti kayu rapi dan halus catnya",
        "Terima kasih Maltajaya, {batch} {prod} diterima utuh tanpa cacat dan pelanggan gereja sangat puas",
        "Kualitas finishing rias wajah {prod} bagus sekali, pekan depan toko kami mau repeat order lagi",
        "Pengiriman {batch} ke {city} tepat jadwal, pengemasan bubble wrap tebal dan aman sampai gudang",
        "Pelayanan admin cepat dan ramah, {prod} sesuai ukuran pesanan dan langsung laku di toko",
        "sdh diterima lengkap {batch} {prod} di {city}, kondisi mulus semua siap dipajang",
        "Salib dan {prod} buatannya rapi serta kokoh, pengurus paroki di {city} memberi ulasan positif",
        "Respon konfirmasi stok sangat membantu, paket {prod} tiba lebih cepat dari perkiraan",
    ]

    neg_patterns = [
        "Komplain kiriman ke {city}, ada {prod} yang bagian tangannya retak waktu peti kayu dibuka",
        "Mohon ditindaklanjuti Pak, cat pada {prod} mengelupas cukup lebar dan tidak layak pajang",
        "Pesanan {batch} tujuan {city} sudah lewat seminggu dari jadwal ekspedisi namun blm sampai juga",
        "Isi paket kurang sesuai nota, kami pesan {prod} tetapi yang datang ukuran lebih kecil",
        "Kecewa dengan ekspedisi kali ini, sudut dudukan {prod} pecah krn bantalan dalam peti kurang rapat",
        "Lapor kendala barang rusak di {city}, dua unit {prod} patah bagian ujung dan pelanggan komplain",
        "Sudah dua hari konfirmasi soal selisih jumlah {batch} {prod} tetapi blm ada kejelasan penggantian",
        "Finishing warna {prod} pada kiriman ke {city} belang dan berdebu, mohon solusi penukaran barang",
    ]

    borderline_cases: List[Tuple[str, str, int]] = [
        ("Kardus luar agak penyok sedikit kena hujan di jalan, tapi isi patung di dalamnya tetap aman dan mulus", "positif_apresiasi", 0),
        ("Ekspedisi sempat mundur sehari karena macet, namun seluruh salib kayu tiba utuh dan hasilnya memuaskan", "positif_apresiasi", 0),
        ("Harga lumayan bersaing untuk kualitas fiberglass sehalus ini, toko kami puas berlangganan", "positif_apresiasi", 0),
        ("Awalnya ragu kirim patung besar ke luar pulau, ternyata packing kayunya sangat kuat dan aman", "positif_apresiasi", 0),
        ("Peti luar terlihat utuh waktu diterima, tetapi setelah dibuka ternyata leher patung sudah retak halus", "negatif_keluhan", 1),
        ("Barang memang sudah sampai kemarin sore, sayangnya tiga salib kayu gores dalam dan catnya pudar", "negatif_keluhan", 1),
        ("Admin menjawab dengan sopan, namun masalah patung pecah dari kiriman bulan lalu belum diganti sampai sekarang", "negatif_keluhan", 1),
        ("Jumlah unit pas sesuai pesanan, tetapi ukuran tinggi patung tidak sesuai spesifikasi yang dijanjikan", "negatif_keluhan", 1),
        ("Pengiriman cepat sih, cuma bagian dasar patung miring sehingga tidak bisa berdiri tegak di altar", "negatif_keluhan", 1),
        ("Kami minta tolong perhatian pemilik, sudah dua kali kiriman berturut-turut ada bagian rias yang terkelupas", "negatif_keluhan", 1),
    ]

    seen = set()
    rows = []

    def add_unique(text: str, lname: str, lval: int) -> bool:
        norm = text.strip().lower()
        if norm in seen:
            return False
        seen.add(norm)
        rows.append(
            {
                "feedback_id": f"FDB-SYN-{len(rows) + 1:03d}",
                "is_synthetic_data": True,
                "feedback_text": text.strip(),
                "label_name": lname,
                "label": lval,
            }
        )
        return True

    attempts = 0
    while sum(1 for r in rows if r["label"] == 0) < 92 and attempts < 900:
        attempts += 1
        tpl = pos_patterns[attempts % len(pos_patterns)]
        txt = tpl.format(
            prod=rng.choice(products),
            city=rng.choice(cities),
            batch=rng.choice(batches),
        )
        add_unique(txt, "positif_apresiasi", 0)

    attempts = 0
    while sum(1 for r in rows if r["label"] == 1) < 76 and attempts < 900:
        attempts += 1
        tpl = neg_patterns[attempts % len(neg_patterns)]
        txt = tpl.format(
            prod=rng.choice(products),
            city=rng.choice(cities),
            batch=rng.choice(batches),
        )
        add_unique(txt, "negatif_keluhan", 1)

    for text, lname, lval in borderline_cases:
        add_unique(text, lname, lval)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert df["feedback_text"].str.lower().is_unique, "Terdapat duplikasi teks ulasan mitra."
    return df


def build_partner_intents_dataset(seed: int = 42) -> pd.DataFrame:
    """Bangun korpus sintetis berlabel 4 intent triase mitra & calon pembeli B2B Maltajaya."""
    intent_samples: Dict[str, List[str]] = {
        "tanya_produk_stok": [
            "Cek Stok Patung & Salib",
            "Apakah Patung Bunda Maria ukuran 60 cm saat ini ready stok?",
            "Saya mau tanya ketersediaan stok Salib Dinding kayu 30 cm untuk kebutuhan 15 pcs",
            "Patung Keluarga Kudus bahan fiberglass ukuran 30 cm apakah tersedia di gudang?",
            "Ada pilihan ukuran berapa saja untuk Patung Hati Kudus Yesus dan Santo Yosef?",
            "Kode P-009 Patung Bunda Maria Fatima 100 cm masih ada stok siap kirim atau kosong?",
            "Tolong cek stok Patung Malaikat Pelindung 25 cm kalau kami butuh 12 buah",
            "Apa perbedaan bahan fiberglass dan kayu pada koleksi salib Maltajaya?",
            "Apakah Salib Altar ukuran 60 cm ready stok minggu ini?",
            "Stok Patung Santo Antonius 30 cm apakah cukup untuk pengambilan 8 unit?",
            "Katalog patung ukuran 30 cm sampai 40 cm yang siap kirim hari ini apa saja ya?",
            "Mau cek ketersediaan Patung Pieta 35 cm sebelum toko kami buat daftar pesanan",
            "Apakah Maltajaya memproduksi salib gantung kayu ukuran 50 cm dan masih tersedia?",
            "Info stok kode P-001 dan S-001 apakah ready banyak untuk stok menyambut Natal?",
            "Patung ukuran besar 1 meter apakah ada barang jadi atau harus cetak dulu?",
            "Bisa bantu cek apakah Patung Bunda Maria 30 cm mencukupi untuk 20 pcs?",
            "Daftar patung rohani fiberglass yang sedang tersedia di gudang Bantul apa saja?",
            "Apakah kode S-003 Salib Altar ready untuk dikirim pekan ini?",
            "Cek ketersediaan stok Patung Santo Yosef dan Bunda Maria sepasang ukuran 40 cm",
            "Kalau butuh 5 unit Patung Pieta apakah stok barang jadinya langsung ada?",
            "Tanya spesifikasi bahan dan ukuran koleksi patung rohani Maltajaya",
            "Apakah patung hasil cetakan fiberglass sudah termasuk pengecatan halus dan rias?",
            "Stok Salib Dinding kode S-002 apakah masih aman untuk pengambilan lusinan?",
            "Mau tanya apakah Patung Keluarga Kudus ready stok tanpa menunggu produksi?",
            "Tolong infokan status stok Patung Hati Kudus kode P-003 sekarang",
            "Apakah tersedia patung rohani ukuran meja 25 cm sampai 30 cm yang ready?",
            "Cek apakah Patung Santo Antonius dan Malaikat Pelindung tersedia hari ini",
            "Barang jadi untuk kategori salib kayu yang siap angkut ada ukuran berapa saja?",
            "Apakah stok Patung Bunda Maria 60 cm cukup kalau toko kami ambil 6 pcs?",
            "Info ketersediaan produk kode P-002 dan P-008 di gudang Maltajaya",
            "Tanya stok patung yang sudah lolos QC dan siap dikirim",
            "Apakah ada stok salib altar fiberglass tinggi 60 cm saat ini?",
            "Ready stok tidak untuk Patung Bunda Maria dan Santo Yosef ukuran 30 cm?",
            "Mau cek ketersediaan barang jadi untuk Salib Dinding kayu jati di gudang",
            "Berapa ukuran tinggi Patung Hati Kudus yang saat ini ready stok?",
            "Apakah tersedia stok Patung Keluarga Kudus untuk kebutuhan 10 unit?",
            "Cek stok kode P-004 dan P-005 apakah masih tersedia siap kirim?",
            "Koleksi patung ukuran sedang yang tidak perlu menunggu pre-order apa saja?",
            "Masih ada stok siap angkut untuk Patung Malaikat Pelindung ukuran 25 cm?",
            "Info ketersediaan Salib Kayu 30 cm dan 50 cm apakah stoknya mencukupi?",
            "Tanya ketersediaan unit Patung Pieta fiberglass yang sudah selesai cat",
            "Stok gudang untuk Patung Bunda Maria Fatima 100 cm apakah masih ada?",
            "Apakah produk kode S-001 dan S-002 saat ini ready stok untuk toko?",
            "Cek apakah ada stok barang jadi untuk patung rohani ukuran meja",
        ],
        "pemesanan_nota": [
            "Cara Pesan & WhatsApp Admin",
            "Saya dari toko rohani rekanan mau pesan 10 Patung Bunda Maria dan minta disambungkan ke admin",
            "Bagaimana cara order partai besar untuk kebutuhan gereja dan konfirmasi harganya?",
            "Kami ingin memesan 15 pcs Salib Dinding 30 cm, tolong arahkan ke nomor WhatsApp penjualan",
            "Mau beli borongan untuk stok toko jelang Paskah, bagaimana prosedur pembuatan notanya?",
            "Berapa harga grosir toko rekanan untuk pengambilan rutin dengan sistem nota tempo?",
            "Tolong hubungkan ke WA admin Maltajaya, saya siap order Patung Keluarga Kudus 8 unit",
            "Bagaimana syarat pengajuan pembelian tempo bagi mitra toko langganan?",
            "Saya mau lanjut pemesanan Patung Santo Yosef yang tadi ready stok, hubungi ke mana ya?",
            "Minta kontak WhatsApp resmi perusahaan untuk negosiasi pesanan khusus paroki",
            "Kalau mau repeat order patung kode P-001 sebanyak 25 pcs lewat jalur mana?",
            "Cara mendapatkan penawaran harga resmi dan rincian total nota pembelian bagaimana?",
            "Toko kami mau buka order baru bulan ini, mohon link WhatsApp bagian administrasi nota",
            "Apakah pembelian jumlah banyak untuk toko mitra bisa mendapatkan jadwal tempo 60 hari?",
            "Saya tertarik memesan Salib Altar dan Patung Pieta, bagaimana langkah konfirmasi pembayarannya?",
            "Minta nomor WA bagian penjualan Maltajaya untuk kirim daftar belanja toko kami",
            "Prosedur pemesanan patung pre-order jika kami ingin memesan 30 unit sekaligus",
            "Kami mau jadi mitra toko resmi Maltajaya dan ambil stok awal, hubungi siapa?",
            "Tolong buatkan pengantar pesan ke WhatsApp admin untuk order 12 Salib Kayu 50 cm",
            "Bagaimana alur dari konfirmasi pesanan di WhatsApp sampai diterbitkan nota A4?",
            "Saya mau tanya diskon pengambilan grosir dan langsung pesan untuk pengiriman minggu depan",
            "Hubungkan saya dengan bagian pemasaran atau Pak Mahmudi untuk kontrak pengadaan patung",
            "Langkah fiksasi order dan pelunasan tunai bagi pembeli gereja atau perorangan",
            "Kami sudah cocok dengan ukurannya dan ingin langsung memesan sekarang lewat admin",
            "Info kontak resmi untuk konfirmasi harga jual dan penerbitan nota penjualan",
            "Mau pesan kombinasi patung dan salib beberapa kode SKU sekaligus untuk toko di Surabaya",
            "Kemana saya harus mengirim alamat tujuan dan daftar fix order patung?",
            "Minta tautan chat langsung ke admin penjualan supaya pesanan segera diproses",
            "Bagaimana ketentuan uang muka atau pembayaran tunai saat memesan barang pre-order?",
            "Saya ingin order resmi atas nama pengurus gereja, mohon diarahkan ke WhatsApp kantor",
            "Cara konfirmasi kesepakatan harga dan ongkos kirim sebelum nota dicetak",
            "Siap beli 6 unit Patung Hati Kudus Yesus, tolong arahkan ke admin order",
            "Saya mau langsung pesan sekarang lewat WhatsApp admin penjualan Maltajaya",
            "Tolong kirimkan link WA resmi untuk order grosir toko rohani kami",
            "Bagaimana cara memesan patung untuk paroki dan konfirmasi pembayaran nota?",
            "Mau order 20 pcs Salib Dinding kayu dan tanya harga rekanan toko",
            "Hubungkan ke nomor WhatsApp bagian penjualan untuk proses pembelian patung",
            "Kami ingin membuka pesanan nota tempo baru untuk pengiriman bulan ini",
            "Siap ambil partai besar Patung Bunda Maria, minta kontak admin order",
            "Cara mengajukan pesanan resmi dan rincian harga grosir mitra toko",
            "Mau pesan barang yang ready stok tadi, langkah lanjut ke WA bagaimana?",
            "Minta nomor WhatsApp kantor Maltajaya untuk fiksasi daftar belanja toko",
            "Ingin beli 12 unit patung untuk gereja, mohon disambungkan ke bagian nota",
            "Prosedur konfirmasi order dan penerbitan nota A4 lewat admin penjualan",
        ],
        "keluhan_komplain": [
            "Sampaikan Keluhan / Masukan",
            "Komplain Pak, kiriman patung ke toko kami kemarin ada dua unit yang tangannya retak",
            "Saya kecewa karena cat Patung Bunda Maria yang baru sampai mengelupas di bagian jubah",
            "Pesanan toko kami sudah lewat seminggu dari jadwal janji kirim tapi belum tiba juga",
            "Lapor barang rusak waktu peti kayu dibuka, bagian alas patung pecah cukup parah",
            "Jumlah salib di dalam paket kurang dua buah dibanding angka yang tertulis pada nota A4",
            "Kami menerima kode barang yang salah, pesan ukuran 60 cm tetapi yang dikirim 30 cm",
            "Mohon diteruskan ke pemilik usaha, klaim kerusakan pengiriman bulan lalu belum ada solusi",
            "Peti pengemasan kali ini kurang kuat sehingga sudut salib altar patah di perjalanan",
            "Keluhan pelanggan kami: warna cat wajah patung belang dan berbeda dari contoh sebelumnya",
            "Kenapa nomor ekspedisi yang diberikan belum bisa dilacak padahal barang dibutuhkan besok?",
            "Ada cacat produksi pada bagian sambungan fiberglass yang luput dari pemeriksaan",
            "Kami keberatan karena barang pengganti rework yang dijanjikan belum ikut terkirim",
            "Tolong sampaikan ke Pak Mahmudi, kiriman partai besar kami mengalami kerusakan di kargo",
            "Bagian gantungan belakang salib kayu lepas pada lima unit yang baru kami terima pagi ini",
            "Komplain pelayanan: pesan konfirmasi selisih barang di WA kemarin belum ditanggapi tuntas",
            "Kondisi kardus dalam basah dan merusak lapisan pernis salib, mohon penanganan segera",
            "Terdapat keretakan memanjang di punggung Patung Santo Yosef saat dikeluarkan dari peti",
            "Kami minta penukaran unit karena patung tidak bisa berdiri rata dan miring ke depan",
            "Masalah serius pada pengiriman luar pulau, tiga patung rusak akibat guncangan ekspedisi",
            "Keluhan mitra toko: terdapat perbedaan rincian item antara fisik barang dan lembar nota",
            "Mohon eskalasi ke pimpinan, pesanan untuk acara pemberkatan gereja terlambat datang",
            "Kualitas rias mata pada batch kiriman terakhir kurang rapi dibanding standar biasanya",
            "Lapor komplain purnajual, ujung jari patung malaikat patah di dalam bungkusan",
            "Kami butuh pertanggungjawaban penggantian atas unit yang pecah saat bongkar muat",
            "Kecewa berat karena jadwal pengiriman mundur terus tanpa pemberitahuan lebih dulu",
            "Ada bagian fiberglass yang berlubang kecil dan kasar pada permukaan patung",
            "Tolong ditangani segera oleh manajer, mitra di daerah komplain keras soal keterlambatan",
            "Salib yang diterima kayunya melengkung dan retak pada sambungan tengah",
            "Laporan ketidakpuasan mitra atas kondisi pengemasan yang terlalu longgar",
            "Barang pesanan datang dalam keadaan kotor berdebu dan lecet di beberapa sisi",
            "Minta solusi cepat untuk dua patung besar yang rusak waktu sampai di paroki",
            "Komplain kiriman kemarin, ada patung yang patah bagian jari saat dibuka",
            "Kecewa karena pesanan kami terlambat jauh dari jadwal pengiriman yang dijanjikan",
            "Lapor kerusakan paket, permukaan cat salib mengelupas dan tergores dalam",
            "Jumlah barang yang tiba di toko kami kurang dibanding catatan lembar nota",
            "Mohon eskalasi keluhan ini ke pemilik usaha karena barang datang pecah",
            "Ukuran patung yang dikirim salah dan tidak sesuai kode pesanan kami",
            "Keluhan pelanggan toko: bagian dudukan patung retak waktu keluar dari peti",
            "Kenapa komplain selisih barang minggu lalu belum ada penggantian sampai hari ini?",
            "Kondisi peti kayu jebol di perjalanan sehingga dua unit salib altar rusak",
            "Tolong ditindaklanjuti manajer, hasil pengecatan kiriman terakhir belang",
            "Lapor kendala pengiriman kargo, paket basah dan merusak lapisan patung",
            "Kami komplain karena barang rework pengganti masih cacat pada bagian wajah",
        ],
        "info_pengiriman_prosedur": [
            "Info Packing & Pengiriman",
            "Apakah pengiriman patung ke luar Pulau Jawa menggunakan pengaman peti kayu?",
            "Berapa lama estimasi waktu pengerjaan produksi jika stok patung sedang kosong atau pre-order?",
            "Jam operasional gudang dan bengkel kerajinan Maltajaya di Bantul buka hari apa saja?",
            "Bagaimana standar keamanan pengemasan agar patung fiberglass tidak pecah di ekspedisi?",
            "Ekspedisi kargo atau truk apa yang biasa dipakai Maltajaya untuk kirim ke luar kota?",
            "Jika stok di gudang hanya tersedia sebagian dari jumlah pesanan, bagaimana skema pengirimannya?",
            "Bagaimana cara merawat dan membersihkan patung fiberglass supaya warna cat awet bertahun-tahun?",
            "Dimana lokasi workshop UMKM Kerajinan Maltajaya dan apakah mitra boleh ambil sendiri di gudang?",
            "Berapa batas waktu pelaporan dan syarat bukti foto jika terjadi kerusakan saat pengiriman?",
            "Apakah setiap patung yang dikirim sudah melewati pemeriksaan Quality Control lebih dulu?",
            "Jelaskan tahapan pemeriksaan kualitas sebelum barang masuk ke gudang barang jadi",
            "Apakah ongkos kirim dan biaya peti kayu ditanggung pembeli atau bagaimana ketentuannya?",
            "Bagaimana prosedur pengiriman bertahap untuk pesanan patung yang sebagian masuk antrean cetak?",
            "Berapa rata-rata durasi cetak, pengecatan, dan rias patung sampai siap kirim?",
            "Apakah Maltajaya melayani pengiriman rutin ke toko-toko rohani di seluruh Indonesia?",
            "Standar lapisan pelindung bubble wrap sebelum dimasukkan ke dalam rangka kayu seperti apa?",
            "Informasi alur pengemasan bagian packing setelah lembar nota A4 diterbitkan",
            "Apa keunggulan material fiberglass dan kayu yang digunakan oleh perajin Maltajaya?",
            "Apakah pembeli luar kota bisa menunjuk ekspedisi langganan sendiri saat pengambilan barang?",
            "Bagaimana kebijakan klaim kerusakan ekspedisi saat paket baru tiba di lokasi tujuan?",
            "Jadwal pengiriman barang dari gudang Bantul biasanya diproses pada hari kerja apa?",
            "Penjelasan mengenai sistem antrean produksi dan QC untuk menjaga mutu patung rohani",
            "Apakah salib dinding kayu sudah dilengkapi pengait gantung siap pasang dari pabrik?",
            "Panduan penyimpanan stok patung di gudang toko agar tidak lembap dan jamur",
            "Bagaimana ketentuan pencatatan kekurangan stok pesanan menjadi jadwal produksi berikutnya?",
            "Info umum profil usaha kerajinan rohani Maltajaya Bantul Yogyakarta",
            "Syarat dokumentasi video atau foto saat membuka peti kayu ketika barang sampai",
            "Apakah patung ukuran 100 cm dipacking satu peti khusus per unit demi keamanan?",
            "Prosedur pengambilan langsung di lokasi gudang menggunakan armada toko sendiri",
            "Penjelasan tahapan pengecatan dan pengeringan sebelum patung dinyatakan lolos QC",
            "Bagaimana aturan penggabungan pengiriman beberapa item salib dan patung dalam satu koli?",
            "Apakah pengiriman luar kota selalu memakai pelindung bubble wrap dan peti kayu?",
            "Berapa hari estimasi pengerjaan produksi untuk barang yang statusnya pre-order?",
            "Jam buka operasional gudang Maltajaya di Bantul dari hari apa sampai apa?",
            "Bagaimana cara merawat patung fiberglass agar catnya tidak mudah pudar?",
            "Ekspedisi kargo apa saja yang mendukung pengiriman peti kayu ke luar pulau?",
            "Berapa batas hari pelaporan klaim jika ada kendala saat paket baru tiba?",
            "Apakah mitra toko diperbolehkan mengambil barang langsung di workshop Bantul?",
            "Bagaimana standar pemeriksaan Quality Control sebelum barang dikirim ke toko?",
            "Penjelasan skema kirim bertahap bila stok hanya mencukupi sebagian pesanan",
            "Apakah biaya pembuatan peti kayu dihitung terpisah sesuai ukuran patung?",
            "Panduan cara menyimpan stok salib kayu di gudang agar terhindar dari lembap",
            "Syarat menyertakan foto atau video saat membuka peti kiriman ekspedisi",
        ],
    }

    rows = []
    for intent_label, phrases in intent_samples.items():
        for phrase in phrases:
            rows.append(
                {
                    "sample_id": f"INT-SYN-{len(rows) + 1:03d}",
                    "is_synthetic_data": True,
                    "text": phrase.strip(),
                    "intent": intent_label,
                }
            )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert df["text"].str.lower().is_unique, "Terdapat duplikasi kalimat intent."
    return df


def compare_text_classifiers(
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    average_mode: str = "macro",
) -> Tuple[Pipeline, List[Dict[str, Any]], List[str]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    labels = sorted(list(set(y_train)))

    candidates = [
        (
            "logistic_regression_tfidf",
            "TF-IDF + Logistic Regression",
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "clf__C": [0.5, 1.5, 4.0],
            },
        ),
        (
            "complement_nb_tfidf",
            "TF-IDF + Complement Naive Bayes",
            ComplementNB(),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "clf__alpha": [0.2, 0.5, 1.0],
            },
        ),
        (
            "random_forest_tfidf",
            "TF-IDF + Random Forest",
            RandomForestClassifier(class_weight="balanced", random_state=42),
            {
                "tfidf__ngram_range": [(1, 2)],
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [None, 16],
            },
        ),
    ]

    results: List[Dict[str, Any]] = []
    fitted: Dict[str, Pipeline] = {}

    for key, name, clf, grid_params in candidates:
        pipe = Pipeline(
            [
                ("norm", IndonesianTextNormalizer()),
                (
                    "tfidf",
                    TfidfVectorizer(sublinear_tf=True, min_df=1, max_features=4000),
                ),
                ("clf", clf),
            ]
        )
        scoring = "f1_macro" if average_mode == "macro" else "f1"
        grid = GridSearchCV(pipe, param_grid=grid_params, scoring=scoring, cv=cv, n_jobs=-1)
        grid.fit(X_train, y_train)

        best_pipe: Pipeline = grid.best_estimator_
        fitted[key] = best_pipe
        y_pred = best_pipe.predict(X_test)

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        results.append(
            {
                "model_key": key,
                "display_name": name,
                "best_params": {k: str(v) for k, v in grid.best_params_.items()},
                "cv_f1": round(float(grid.best_score_), 4),
                "holdout_test": {
                    "f1": round(float(f1_score(y_test, y_pred, average=average_mode, zero_division=0)), 4),
                    "precision": round(float(precision_score(y_test, y_pred, average=average_mode, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_test, y_pred, average=average_mode, zero_division=0)), 4),
                    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                    "confusion_matrix": cm.tolist(),
                },
            }
        )

    results.sort(
        key=lambda r: (r["cv_f1"], r["holdout_test"]["f1"], r["holdout_test"]["accuracy"]),
        reverse=True,
    )
    winner_pipe = fitted[results[0]["model_key"]]
    return winner_pipe, results, [str(lbl) for lbl in labels]


def main() -> None:
    syn_dir = DATA_DIR / "synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Bersihkan CSV lama internal jika digantikan agar repo tetap rapi tanpa file yatim
    for old_name in ("internal_collection_notes.csv", "internal_staff_intents.csv"):
        old_file = syn_dir / old_name
        if old_file.exists():
            old_file.unlink()

    feedback_df = build_partner_feedback_dataset(seed=42)
    feedback_csv = syn_dir / "partner_feedback_sentiment.csv"
    feedback_df.to_csv(feedback_csv, index=False)

    Xf_train, Xf_test, yf_train, yf_test = train_test_split(
        feedback_df["feedback_text"],
        feedback_df["label"],
        test_size=0.20,
        stratify=feedback_df["label"],
        random_state=42,
    )
    fb_winner, fb_results, _ = compare_text_classifiers(
        Xf_train, Xf_test, yf_train, yf_test, average_mode="binary"
    )
    notes_artifact = ARTIFACTS_DIR / "notes_sentiment_model.joblib"
    joblib.dump(
        {
            "pipeline": fb_winner,
            "model_name": fb_results[0]["model_key"],
            "model_version": "2.0.0",
            "label_map": {0: "positif_apresiasi", 1: "negatif_keluhan"},
        },
        notes_artifact,
    )

    intents_df = build_partner_intents_dataset(seed=42)
    intents_csv = syn_dir / "partner_inquiry_intents.csv"
    intents_df.to_csv(intents_csv, index=False)

    Xi_train, Xi_test, yi_train, yi_test = train_test_split(
        intents_df["text"],
        intents_df["intent"],
        test_size=0.20,
        stratify=intents_df["intent"],
        random_state=42,
    )
    intent_winner, intent_results, intent_labels = compare_text_classifiers(
        Xi_train, Xi_test, yi_train, yi_test, average_mode="macro"
    )
    intent_artifact = ARTIFACTS_DIR / "intent_router_model.joblib"
    joblib.dump(
        {
            "pipeline": intent_winner,
            "model_name": intent_results[0]["model_key"],
            "model_version": "2.0.0",
            "classes": intent_labels,
        },
        intent_artifact,
    )

    nlp_report = {
        "partner_feedback_sentiment_model": {
            "dataset_path": str(feedback_csv.relative_to(PROJECT_ROOT)),
            "total_rows": int(len(feedback_df)),
            "class_counts": feedback_df["label_name"].value_counts().to_dict(),
            "selected_model": fb_results[0]["model_key"],
            "comparison": fb_results,
        },
        "partner_intent_router_model": {
            "dataset_path": str(intents_csv.relative_to(PROJECT_ROOT)),
            "total_rows": int(len(intents_df)),
            "class_counts": intents_df["intent"].value_counts().to_dict(),
            "labels_order": intent_labels,
            "selected_model": intent_results[0]["model_key"],
            "comparison": intent_results,
        },
    }
    report_path = ARTIFACTS_DIR / "nlp_evaluation_report.json"
    report_path.write_text(json.dumps(nlp_report, indent=2), encoding="utf-8")

    print(
        f"Feedback sentiment winner: {fb_results[0]['display_name']} | "
        f"CV_F1={fb_results[0]['cv_f1']:.4f} | Test_F1={fb_results[0]['holdout_test']['f1']:.4f}"
    )
    print(
        f"Partner intent winner    : {intent_results[0]['display_name']} | "
        f"CV_F1={intent_results[0]['cv_f1']:.4f} | Test_Macro_F1={intent_results[0]['holdout_test']['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
