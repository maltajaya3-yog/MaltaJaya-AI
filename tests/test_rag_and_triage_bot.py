import asyncio
from typing import Any, Dict, List

from app.config import Settings
from app.rag import telegram_client
from app.rag.assistant_orchestrator import PartnerAssistantOrchestrator
from app.rag.nlp_models import PartnerNLPService
from app.rag.rag_engine import InternalRAGService
from app.rag.stock_connector import LiveStockBandingService
from app.rag.telegram_client import TelegramBotHandler


def _make_settings() -> Settings:
    return Settings(
        GEMINI_API_KEY="",
        COMPANY_WHATSAPP_NUMBER="6281234567890",
        COMPANY_WHATSAPP_LABEL="Admin Penjualan Maltajaya",
        TELEGRAM_BOT_TOKEN="123456:TEST_TOKEN",
        OWNER_TELEGRAM_CHAT_ID="999888777",
    )


def test_nlp_sentiment_and_assistant_rag_stock_banding_guardrail():
    cfg = _make_settings()
    nlp_svc = PartnerNLPService()
    assert nlp_svc.load() is True

    rag_svc = InternalRAGService()
    assert rag_svc.load() is True

    stock_svc = LiveStockBandingService()
    assert stock_svc.load() is True

    neg_fb = nlp_svc.classify_feedback(
        "Komplain kiriman kemarin, ada dua patung tangan retak saat peti dibuka"
    )
    assert neg_fb["label"] == "negatif_keluhan"
    assert neg_fb["needs_owner_escalation"] is True

    pos_fb = nlp_svc.classify_feedback(
        "Terima kasih banyak Pak, kiriman patung sampai utuh dan cat sangat rapi"
    )
    assert pos_fb["label"] == "positif_apresiasi"
    assert pos_fb["needs_owner_escalation"] is False

    orch = PartnerAssistantOrchestrator(
        nlp_service=nlp_svc,
        rag_service=rag_svc,
        stock_service=stock_svc,
    )

    # 1. Cek stok spesifik ("ada patung yesus apa aja") mengelompokkan seluruh model Yesus tanpa narik Maria/Yosef
    yesus_res = orch.handle_query(
        "ada patung yesus apa aja",
        settings=cfg,
    )
    assert yesus_res.refused_out_of_context is False
    assert yesus_res.routed_to == "live_stock_and_rag"
    assert len(yesus_res.matched_products) >= 4
    assert "Patung Hati Kudus Yesus" in yesus_res.answer
    assert "Patung Yesus Kerahiman Ilahi" in yesus_res.answer
    assert "Bunda Maria" not in yesus_res.answer
    assert "Santo Yosef" not in yesus_res.answer
    assert "[P-" not in yesus_res.answer
    assert "https://wa.me/" not in yesus_res.answer
    assert yesus_res.whatsapp_handoff_url is not None

    # 1b. Pertanyaan gambaran umum ("ada patung apa aja sekarang yang ready?") merangkum seluruh lini pabrik
    overview_res = orch.handle_query(
        "ada patung apa aja sekarang yang ready?",
        settings=cfg,
    )
    assert overview_res.routed_to == "live_stock_and_rag"
    assert overview_res.provider == "live_stock_overview"
    assert "Patung Bunda Maria:" in overview_res.answer
    assert "Patung Maria Lourdes:" in overview_res.answer
    assert "Patung Yesus:" in overview_res.answer
    assert "Patung Keluarga Kudus:" in overview_res.answer
    assert "Patung Santo & Santa:" in overview_res.answer
    assert "1.700 variasi" in overview_res.answer
    assert "custom" in overview_res.answer.lower()

    # 1c. Tokoh spesifik yang belum ada di stok siap kirim ("ada patung santo lukas?") diarahkan ke pesanan cetak
    unstocked_res = orch.handle_query(
        "ada patung santo lukas?",
        settings=cfg,
    )
    assert "pesanan cetak" in unstocked_res.answer
    assert "Santo Yosef" not in unstocked_res.answer

    stock_res = orch.handle_query(
        "Apakah Patung Bunda Maria 60 cm ready stok untuk 6 unit?",
        settings=cfg,
    )
    assert stock_res.refused_out_of_context is False
    assert stock_res.routed_to == "live_stock_and_rag"
    assert stock_res.whatsapp_handoff_url is not None
    assert "https://wa.me/6281234567890" in stock_res.whatsapp_handoff_url
    assert "https://wa.me/" not in stock_res.answer
    assert len(stock_res.matched_products) >= 1
    assert "450.000" not in stock_res.answer

    # 2. Prosedur pengiriman peti kayu via FAISS RAG: utuh sampai titik akhir, bebas '**', tanpa tombol WA
    rag_res = orch.handle_query(
        "Bagaimana standar packing peti kayu untuk pengiriman patung ke luar pulau?",
        settings=cfg,
    )
    assert rag_res.refused_out_of_context is False
    assert rag_res.routed_to == "rag_knowledge_base"
    assert len(rag_res.sources) >= 1
    assert "**" not in rag_res.answer
    assert not rag_res.answer.endswith("...")
    assert "08.00" in rag_res.answer
    assert "A4" not in rag_res.answer
    assert "B2B" not in rag_res.answer
    assert rag_res.whatsapp_handoff_url is None

    # 2b. Pertanyaan cara pemesanan memberikan 3 langkah jelas tanpa istilah 'Nota A4'
    order_res = orch.handle_query(
        "Bagaimana cara memesan patung atau salib untuk toko maupun gereja?",
        settings=cfg,
    )
    assert order_res.routed_to == "whatsapp_order_handoff"
    assert "A4" not in order_res.answer
    assert "1." in order_res.answer
    assert order_res.whatsapp_handoff_url is not None

    # 3. Guardrail menolak pertanyaan luar konteks usaha
    ooc_res = orch.handle_query(
        "Bagaimana resep membuat nasi goreng kambing yang enak?",
        settings=cfg,
    )
    assert ooc_res.refused_out_of_context is True
    assert ooc_res.routed_to == "guardrail_refusal"


def test_standalone_telegram_bot_handler_menu_wa_button_and_owner_escalation(monkeypatch):
    sent_messages: List[Dict[str, Any]] = []

    async def fake_send_message(bot_token: str, chat_id: int, text: str, reply_markup=None) -> bool:
        sent_messages.append(
            {
                "chat_id": chat_id,
                "text": text,
                "reply_markup": reply_markup,
            }
        )
        return True

    monkeypatch.setattr(telegram_client, "send_telegram_message", fake_send_message)
    cfg = _make_settings()
    handler = TelegramBotHandler.create_default()

    # 1. Menu awal /start menampilkan tombol persisten ramah lansia tanpa PIN
    start_ack = asyncio.run(
        handler.process_update(
            {"message": {"chat": {"id": 111222}, "from": {"first_name": "Budi"}, "text": "/start"}},
            settings=cfg,
        )
    )
    assert start_ack["action"] == "welcome_menu"
    assert "keyboard" in sent_messages[-1]["reply_markup"]

    # 2. Pertanyaan stok menampilkan tombol inline WhatsApp konversi
    stock_ack = asyncio.run(
        handler.process_update(
            {
                "message": {
                    "chat": {"id": 111222},
                    "from": {"first_name": "Budi"},
                    "text": "Apakah Patung Bunda Maria 60 cm ready?",
                }
            },
            settings=cfg,
        )
    )
    assert stock_ack["action"] == "live_stock_and_rag"
    inline_btn = sent_messages[-1]["reply_markup"]["inline_keyboard"][0][0]
    assert "https://wa.me/6281234567890" in inline_btn["url"]

    # 3. Keluhan kiriman memicu alert otomatis ke Telegram Owner/Manajer (999888777)
    comp_ack = asyncio.run(
        handler.process_update(
            {
                "message": {
                    "chat": {"id": 111222},
                    "from": {"first_name": "TokoBerkat", "username": "tokoberkat"},
                    "text": "Komplain Pak, kiriman patung kemarin ada dua yang tangannya patah di peti",
                }
            },
            settings=cfg,
        )
    )
    assert comp_ack["action"] == "owner_complaint_escalation"
    assert comp_ack["owner_notified"] is True
    assert sent_messages[-1]["chat_id"] == 999888777
    assert "[ESKALASI KELUHAN MITRA - MALTAJAYA]" in sent_messages[-1]["text"]
