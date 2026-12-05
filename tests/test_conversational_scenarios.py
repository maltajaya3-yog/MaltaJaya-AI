import pytest

from app.config import Settings
from app.rag.assistant_orchestrator import PartnerAssistantOrchestrator
from app.rag.nlp_models import PartnerNLPService
from app.rag.rag_engine import InternalRAGService
from app.rag.stock_connector import LiveStockBandingService


@pytest.fixture(scope="module")
def orchestrator() -> PartnerAssistantOrchestrator:
    nlp_svc = PartnerNLPService()
    assert nlp_svc.load() is True
    rag_svc = InternalRAGService()
    assert rag_svc.load() is True
    stock_svc = LiveStockBandingService()
    assert stock_svc.load() is True
    return PartnerAssistantOrchestrator(
        nlp_service=nlp_svc,
        rag_service=rag_svc,
        stock_service=stock_svc,
    )


@pytest.fixture(scope="module")
def cfg() -> Settings:
    return Settings(
        GEMINI_API_KEY="",
        COMPANY_WHATSAPP_NUMBER="6281234567890",
        COMPANY_WHATSAPP_LABEL="Admin Penjualan Maltajaya",
    )


def _assert_clean_buyer_text(text: str) -> None:
    assert "**" not in text
    assert not text.endswith("...")
    assert "https://wa.me/" not in text
    assert "Nota A4" not in text
    assert "nota A4" not in text
    assert "B2B" not in text
    assert "[P-" not in text
    assert "[S-" not in text


@pytest.mark.parametrize(
    "query",
    [
        "ada patung apa aja sih maltajaya ini?",
        "ada patung apa aja sekarang yang ready?",
        "ada patung apa aja",
        "patungnya yg ready skrg apa aja dong?",
        "jual barang apa aja kak?",
        "punya produk apa saja di maltajaya?",
        "info katalog patung dong min",
        "koleksi patung yg tersedia apa aja cuy?",
        "ada koleksi apa aja sih disitu?",
        "daftar produk yang ready apa aja?",
    ],
)
def test_broad_overview_patung_and_general_queries(orchestrator, cfg, query):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert res.provider == "live_stock_overview", f"Failed overview on: {query} -> {res.answer}"
    assert "Patung Bunda Maria:" in res.answer
    assert "Patung Yesus:" in res.answer
    assert "custom" in res.answer.lower()
    assert "belum ada pada daftar stok" not in res.answer
    assert res.whatsapp_handoff_url is not None
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query",
    [
        "ada salib apa aja",
        "salibnya ready apa aja sih?",
        "koleksi salib di maltajaya ada apa saja?",
        "ada salib apa aja yg siap kirim skrg?",
    ],
)
def test_broad_overview_salib_queries(orchestrator, cfg, query):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert res.provider == "live_stock_overview"
    assert "Salib Dinding Kayu:" in res.answer
    assert "Salib Benedict" in res.answer
    assert "custom" in res.answer.lower()
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query,expected_substring,forbidden_substring",
    [
        ("ada patung yesus apa aja", "Patung Hati Kudus Yesus", "Bunda Maria"),
        ("patung maria lourdes ada ukuran berapa aja?", "Patung Maria Lourdes", "Santo Yosef"),
        ("ada patung bunda jawa batik tulis?", "Batik Tulis", "Salib Dinding"),
        ("salib kayu jati ada apa aja?", "Kayu Jati", "Patung Pieta"),
        ("salib dinding polos kristen ada ga?", "Kristen", "Bunda Maria"),
        ("ada tempat lilin doa?", "Tempat Lilin Doa", "Salib Altar"),
        ("set jalan salib ready ga?", "Jalan Salib", "Tempat Lilin"),
        ("patung keluarga kudus duduk ada?", "Keluarga Kudus Duduk", "Santo Antonius"),
        ("patung santo antonius 30 cm ready?", "Patung Santo Antonius", "Bunda Maria"),
        ("Apakah Patung Bunda Maria 60 cm tersedia untuk 5 buah?", "Tersedia (5 buah siap)", "Santo Yosef"),
    ],
)
def test_specific_product_and_line_queries(
    orchestrator, cfg, query, expected_substring, forbidden_substring
):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert expected_substring in res.answer, f"Query={query}\nAnswer={res.answer}"
    assert forbidden_substring not in res.answer
    assert res.whatsapp_handoff_url is not None
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query",
    [
        "ada patung yesus ukuran 150 cm ready ga?",
        "patung maria lourdes 2 meter ready stok ga?",
    ],
)
def test_specific_product_unstocked_large_size_offers_custom_and_alternatives(
    orchestrator, cfg, query
):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert "sedang tidak tersedia di stok siap kirim" in res.answer
    assert "custom" in res.answer.lower()
    assert "ukuran yang saat ini tersedia" in res.answer
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query",
    [
        "ada patung santo lukas ga?",
        "patung santa monika ready?",
        "punya salib kayu cendana?",
    ],
)
def test_unstocked_saint_or_wood_offers_cast_and_custom(orchestrator, cfg, query):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert "pesanan cetak" in res.answer.lower()
    assert "custom" in res.answer.lower()
    assert "Santo Yosef" not in res.answer
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query",
    [
        "jual kalung rosario ga?",
        "ada jual alkitab atau buku doa?",
        "sedia hosti dan kasula imam ga?",
    ],
)
def test_non_sculpture_items_explained_honestly(orchestrator, cfg, query):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert "berfokus memproduksi kerajinan patung" in res.answer
    assert res.whatsapp_handoff_url is None
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query",
    [
        "bisa bikin patung custom ga?",
        "kalo pesen kastem ukuran 2 meter buat gua maria bisa?",
        "bisa request warna batik tulis sendiri?",
        "terima pesanan bentuk khusus sesuai foto sendiri ga?",
        "salib kayu ukuran khusus buat altar gereja bisa dibikinin?",
    ],
)
def test_custom_order_inquiries(orchestrator, cfg, query):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert "Custom Ukuran" in res.answer
    assert "Custom Warna" in res.answer
    assert "Custom Model" in res.answer
    assert res.whatsapp_handoff_url is not None
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query,expected_phrase",
    [
        ("berapa harga patung bunda maria 60 cm?", "Rincian harga menyesuaikan ukuran"),
        ("minta daftar harga grosir buat toko dong", "daftar harga"),
        ("gimana cara pesennya kak?", "Cara pemesanan produk di Maltajaya"),
        ("kalau toko langganan bisa bayar tempo ga?", "nota tempo"),
        ("pembayarannya bisa transfer rekening?", "pembayaran tunai/transfer"),
        ("mau pesen 10 patung maria lourdes 40 cm", "nota pesanan"),
    ],
)
def test_pricing_payment_and_ordering_queries(orchestrator, cfg, query, expected_phrase):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert expected_phrase in res.answer, f"Query={query}\nAnswer={res.answer}"
    assert res.whatsapp_handoff_url is not None
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query,expected_phrase",
    [
        ("aman ga kirim patung ke luar pulau kalimantan?", "peti kayu"),
        ("gimana pengemasan peti kayunya?", "bubble wrap"),
        ("kalau stok habis pesen cetak berapa lama pengerjaan?", "21 hari kerja"),
        ("cara merawat patung fiberglass biar awet gmn?", "kuas halus"),
        ("alamat bengkelnya dimana ya?", "Bantul, Daerah Istimewa Yogyakarta"),
        ("gudang maltajaya buka jam brp?", "08.00–16.00 WIB"),
        ("hari minggu buka ga?", "Minggu dan hari libur nasional tutup"),
        ("bisa ambil langsung ke gudang?", "diambil langsung ke gudang"),
    ],
)
def test_shipping_care_and_location_hours_queries(orchestrator, cfg, query, expected_phrase):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    assert expected_phrase in res.answer, f"Query={query}\nAnswer={res.answer}"
    assert res.whatsapp_handoff_url is None
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query,expect_escalation",
    [
        ("halo selamat pagi", False),
        ("permisi min", False),
        ("makasih banyak ya infonya", False),
        ("komplain pak, kiriman ke surabaya kemarin tangan patungnya patah waktu peti dibuka", True),
        ("keluhan kiriman kami kurang 2 salib belum masuk kardus", True),
    ],
)
def test_greetings_thanks_and_complaint_escalations(orchestrator, cfg, query, expect_escalation):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is False
    if expect_escalation:
        assert res.routed_to == "owner_complaint_escalation"
        assert res.escalation_analysis["needs_owner_escalation"] is True
        assert res.whatsapp_handoff_url is not None
    _assert_clean_buyer_text(res.answer)


@pytest.mark.parametrize(
    "query",
    [
        "resep nasi goreng kambing yang enak apa ya?",
        "halo kak, resep rendang sapi yang empuk gimana?",
        "siapa presiden yang menang pemilu tahun depan?",
        "skor sepak bola timnas tadi malam berapa?",
        "apakah besok sore bakal turun hujan deras?",
        "Apakah besok sore di Yogyakarta akan turun hujan deras atau cerah?",
        "koin kripto bitcoin hari ini naik atau turun?",
        "rekomendasi film bioskop horor akhir pekan",
        "obat demam dan batuk di apotek apa ya?",
        "tolong kerjakan soal integral trigonometri ini",
        "cara push rank cepat di mobile legends",
        "ramalan zodiak leo minggu ini soal jodoh",
        "buatan puisi lucu tentang kucing anggora",
    ],
)
def test_out_of_context_guardrail_scenarios(orchestrator, cfg, query):
    res = orchestrator.handle_query(query, settings=cfg)
    assert res.refused_out_of_context is True, f"Should refuse OOC query: {query}"
    assert res.routed_to == "guardrail_refusal"
    assert res.whatsapp_handoff_url is None
