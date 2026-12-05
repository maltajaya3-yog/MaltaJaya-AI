import asyncio
import logging
from typing import Any, Dict, Optional

import httpx

from app.config import Settings, get_settings
from app.rag.assistant_orchestrator import PartnerAssistantOrchestrator
from app.rag.nlp_models import PartnerNLPService
from app.rag.rag_engine import InternalRAGService
from app.rag.stock_connector import LiveStockBandingService

logger = logging.getLogger(__name__)

PERSISTENT_MENU_KEYBOARD: Dict[str, Any] = {
    "keyboard": [
        [{"text": "Cek Stok Patung & Salib"}, {"text": "Cara Pemesanan"}],
        [{"text": "Info Pengemasan & Kiriman"}, {"text": "Sampaikan Keluhan"}],
    ],
    "resize_keyboard": True,
    "is_persistent": True,
}

WELCOME_TEXT = (
    "Selamat datang di Layanan Katalog Kerajinan Maltajaya.\n\n"
    "Silakan tekan tombol menu di bawah layar atau ketik langsung pertanyaan Anda:\n"
    "1. Cek Stok Patung & Salib: Contoh ketik 'Apakah Patung Bunda Maria 60 cm tersedia 5 buah?'\n"
    "2. Cara Pemesanan: Langkah memesan untuk toko rohani, gereja, atau pribadi.\n"
    "3. Info Pengemasan & Kiriman: Pengamanan peti kayu luar kota/pulau dan jadwal pengiriman.\n"
    "4. Sampaikan Keluhan: Laporkan kendala kiriman agar langsung dibantu pemilik usaha."
)

COMPLAINT_PROMPT_TEXT = (
    "Silakan ketik rincian kendala atau masukan Anda (misalnya kondisi peti, nama patung/salib, "
    "atau keterlambatan kiriman).\n\n"
    "Contoh:\n"
    "Komplain kiriman ke Surabaya, ada Patung Bunda Maria 60 cm yang retak saat peti dibuka."
)


async def send_telegram_message(
    bot_token: str,
    chat_id: int,
    text: str,
    reply_markup: Optional[Dict[str, Any]] = None,
) -> bool:
    token = bot_token.strip()
    if not token:
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload: Dict[str, Any] = {"chat_id": chat_id, "text": text}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
        return True
    except Exception as exc:
        logger.warning("Failed sending Telegram message to chat_id=%s: %s", chat_id, exc)
        return False


def build_whatsapp_inline_button(wa_url: str, label: str) -> Dict[str, Any]:
    return {
        "inline_keyboard": [
            [{"text": f"Hubungi {label} (WhatsApp)", "url": wa_url}]
        ]
    }


class TelegramBotHandler:
    """Pemroses pesan masuk Telegram mandiri (tanpa ketergantungan server FastAPI T13)."""

    def __init__(self, orchestrator: PartnerAssistantOrchestrator) -> None:
        self.orchestrator = orchestrator
        self._chat_histories: Dict[int, list] = {}

    @classmethod
    def create_default(cls) -> "TelegramBotHandler":
        nlp_svc = PartnerNLPService()
        nlp_svc.load()
        rag_svc = InternalRAGService()
        rag_svc.load()
        stock_svc = LiveStockBandingService()
        stock_svc.load()
        orch = PartnerAssistantOrchestrator(
            nlp_service=nlp_svc,
            rag_service=rag_svc,
            stock_service=stock_svc,
        )
        return cls(orchestrator=orch)

    async def process_update(
        self,
        update: Dict[str, Any],
        settings: Optional[Settings] = None,
    ) -> Dict[str, Any]:
        cfg = settings or get_settings()
        msg = update.get("message") or {}
        text_raw = (msg.get("text") or "").strip()
        chat = msg.get("chat") or {}
        chat_id = chat.get("id")

        if not text_raw or chat_id is None:
            return {"ok": True, "action": "ignored_non_text", "owner_notified": False}

        sender = msg.get("from") or {}
        uname = f" (@{sender['username']})" if sender.get("username") else ""
        sender_label = f"{sender.get('first_name') or 'Mitra'}{uname}"

        lowered = text_raw.lower()
        if lowered in {"/start", "/menu", "menu", "mulai", "/help"}:
            await send_telegram_message(
                cfg.telegram_bot_token,
                int(chat_id),
                WELCOME_TEXT,
                reply_markup=PERSISTENT_MENU_KEYBOARD,
            )
            return {
                "ok": True,
                "action": "welcome_menu",
                "owner_notified": False,
                "reply_preview": WELCOME_TEXT[:200],
            }

        if text_raw in {"Sampaikan Keluhan / Masukan", "Sampaikan Keluhan"}:
            await send_telegram_message(
                cfg.telegram_bot_token,
                int(chat_id),
                COMPLAINT_PROMPT_TEXT,
                reply_markup=PERSISTENT_MENU_KEYBOARD,
            )
            return {
                "ok": True,
                "action": "complaint_input_prompt",
                "owner_notified": False,
                "reply_preview": COMPLAINT_PROMPT_TEXT[:200],
            }

        prior_history = self._chat_histories.get(int(chat_id), [])
        res = self.orchestrator.handle_query(text_raw, settings=cfg, history=prior_history)
        updated_hist = (prior_history + [
            {"role": "user", "content": text_raw},
            {"role": "assistant", "content": res.answer},
        ])[-8:]
        self._chat_histories[int(chat_id)] = updated_hist
        inline_markup = (
            build_whatsapp_inline_button(res.whatsapp_handoff_url, cfg.company_whatsapp_label)
            if res.whatsapp_handoff_url and not res.refused_out_of_context
            else PERSISTENT_MENU_KEYBOARD
        )
        await send_telegram_message(
            cfg.telegram_bot_token,
            int(chat_id),
            res.answer,
            reply_markup=inline_markup,
        )

        owner_notified = False
        owner_chat_id = cfg.parsed_owner_chat_id
        if (
            res.routed_to == "owner_complaint_escalation"
            and res.escalation_analysis
            and bool(res.escalation_analysis.get("needs_owner_escalation"))
            and owner_chat_id is not None
            and owner_chat_id != int(chat_id)
        ):
            conf = float(res.escalation_analysis.get("confidence", 0.0))
            alert_text = (
                "[ESKALASI KELUHAN MITRA - MALTAJAYA]\n"
                f"Pengirim: {sender_label}\n"
                f"Klasifikasi AI: {res.escalation_analysis.get('label')} (keyakinan: {conf:.2f})\n"
                f"Pesan Masuk: {text_raw}\n\n"
                "Saran: Mohon cek tindak lanjut foto/nota yang diarahkan ke WhatsApp Admin."
            )
            owner_notified = await send_telegram_message(
                cfg.telegram_bot_token,
                owner_chat_id,
                alert_text,
            )

        return {
            "ok": True,
            "action": res.routed_to,
            "owner_notified": owner_notified,
            "reply_preview": res.answer[:200],
        }


async def run_polling_loop(settings: Optional[Settings] = None) -> None:
    cfg = settings or get_settings()
    token = cfg.telegram_bot_token.strip()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN belum diatur pada file .env.")

    handler = TelegramBotHandler.create_default()
    offset = 0
    base_url = f"https://api.telegram.org/bot{token}"

    async with httpx.AsyncClient(timeout=35.0) as client:
        # Pastikan webhook lama dihapus agar mode long-polling berjalan bersih
        await client.post(f"{base_url}/deleteWebhook")
        logger.info("Telegram triage bot polling started.")
        while True:
            try:
                resp = await client.get(
                    f"{base_url}/getUpdates",
                    params={"offset": offset, "timeout": 25},
                )
                resp.raise_for_status()
                body = resp.json()
                for item in body.get("result", []):
                    offset = int(item["update_id"]) + 1
                    await handler.process_update(item, settings=cfg)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Polling iteration error: %s", exc)
                await asyncio.sleep(3.0)
