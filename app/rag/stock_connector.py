import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx

from app.config import DATA_DIR, Settings

logger = logging.getLogger(__name__)

SKU_PATTERN = re.compile(r"\b([a-zA-Z]{1,4}-\d{2,4})\b")
QTY_PATTERN = re.compile(r"\b(\d{1,4})\s*(pcs|unit|buah|biji|patung|salib|set)\b", re.IGNORECASE)
SIZE_PATTERN = re.compile(r"\b(\d{2,3})\s*(cm|meter|m)\b", re.IGNORECASE)

GENERIC_CATEGORY_WORDS = {"patung", "salib"}

STOP_SEARCH_WORDS = {
    "apakah",
    "apa",
    "aja",
    "saja",
    "macam",
    "jenis",
    "varian",
    "koleksi",
    "model",
    "daftar",
    "list",
    "pilihan",
    "ready",
    "stok",
    "stock",
    "tersedia",
    "ada",
    "masih",
    "mau",
    "tanya",
    "cek",
    "tolong",
    "info",
    "infokan",
    "ketersediaan",
    "gudang",
    "bantul",
    "maltajaya",
    "untuk",
    "kebutuhan",
    "ambil",
    "pesan",
    "order",
    "beli",
    "berapa",
    "ukuran",
    "bahan",
    "kode",
    "produk",
    "barang",
    "jadi",
    "saat",
    "ini",
    "hari",
    "minggu",
    "kami",
    "saya",
    "toko",
    "kalau",
    "butuh",
    "cukup",
    "tidak",
    "ya",
    "dong",
    "kak",
    "pak",
    "bu",
    "min",
    "admin",
    "dan",
    "atau",
    "yang",
    "di",
    "ke",
    "pcs",
    "unit",
    "cara",
    "langkah",
    "prosedur",
    "grosir",
    "ecer",
    "mitra",
    "rekanan",
    "langganan",
    "gereja",
    "paroki",
    "pemesanan",
    "pembelian",
    "nota",
    "buah",
    "cm",
}

SYNONYM_MAP = {
    "jesus": "yesus",
    "kristus": "yesus",
    "josef": "yosef",
    "yusuf": "yosef",
    "fiber": "fiberglass",
}


def build_whatsapp_handoff_url(
    whatsapp_number: str,
    prefilled_message: str,
) -> str:
    digits = "".join(ch for ch in whatsapp_number if ch.isdigit())
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    if not digits:
        digits = "6281200000000"
    return f"https://wa.me/{digits}?text={quote(prefilled_message)}"


def format_buyer_product_label(name: str, variant_label: str, size_label: str) -> str:
    parts = [
        p.strip()
        for p in (variant_label, size_label)
        if p and p.strip() and p.strip() != "-"
    ]
    if parts:
        return f"{name} ({', '.join(parts)})"
    return name


def extract_requested_quantity(query: str) -> Optional[int]:
    match = QTY_PATTERN.search(query)
    if not match:
        return None
    val = int(match.group(1))
    return val if val > 0 else None


def extract_size_hint(query: str) -> Optional[str]:
    match = SIZE_PATTERN.search(query)
    if not match:
        return None
    num = int(match.group(1))
    unit = match.group(2).lower()
    if unit in {"meter", "m"} and num <= 3:
        return f"{num * 100} cm"
    return f"{num} cm"


def mask_stock_to_band(
    current_stock: int,
    stock_status: Optional[str] = None,
    requested_qty: Optional[int] = None,
) -> Tuple[str, str]:
    """Konversi angka stok internal menjadi status ketersediaan singkat tanpa membocorkan jumlah gudang."""
    if stock_status == "uninitialized" or current_stock <= 0:
        return ("pre_order", "Pesanan Cetak")

    if requested_qty is not None:
        if current_stock >= requested_qty:
            return ("ready_stock", f"Tersedia ({requested_qty} buah siap)")
        return ("limited_stock", "Stok Terbatas")

    if current_stock >= 10:
        return ("ready_stock", "Tersedia")
    return ("limited_stock", "Stok Terbatas")


class LiveStockBandingService:
    """Pencari ketersediaan produk dari API MaltaJaya-Backend dengan fallback snapshot katalog."""

    def __init__(
        self,
        snapshot_path: Path = DATA_DIR / "synthetic" / "catalog_snapshot_synthetic.json",
    ) -> None:
        self.snapshot_path = snapshot_path
        self._snapshot_items: List[Dict[str, Any]] = []
        self._snapshot_is_synthetic: bool = True
        self._jwt_token: Optional[str] = None
        self._jwt_expires_epoch: float = 0.0
        self._live_cache_items: Optional[List[Dict[str, Any]]] = None
        self._live_cache_epoch: float = 0.0

    def load(self) -> bool:
        if not self.snapshot_path.exists():
            self._snapshot_items = []
            return False
        raw = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        self._snapshot_items = list(raw.get("items", []))
        self._snapshot_is_synthetic = bool(raw.get("is_synthetic_data", True))
        return len(self._snapshot_items) > 0

    @property
    def is_loaded(self) -> bool:
        return len(self._snapshot_items) > 0

    def _get_backend_token(self, settings: Settings) -> Optional[str]:
        base = settings.backend_api_base_url.strip().rstrip("/")
        email = settings.backend_service_email.strip()
        password = settings.backend_service_password
        if not (base and email and password):
            return None

        now = time.time()
        if self._jwt_token and now < (self._jwt_expires_epoch - 60):
            return self._jwt_token

        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(
                    f"{base}/auth/login",
                    json={"email": email, "password": password},
                )
                resp.raise_for_status()
                data = resp.json().get("data", {})
                token = data.get("access_token")
                expires_ms = data.get("expires_at")
                if token:
                    self._jwt_token = str(token)
                    self._jwt_expires_epoch = (
                        float(expires_ms) / 1000.0 if expires_ms else (now + 3600)
                    )
                    return self._jwt_token
        except Exception as exc:
            logger.warning("Backend service login unavailable, falling back to snapshot: %s", exc)
        return None

    def _fetch_live_products(self, settings: Settings) -> Optional[List[Dict[str, Any]]]:
        now = time.time()
        if self._live_cache_items is not None and (now - self._live_cache_epoch) < 10.0:
            return self._live_cache_items

        token = self._get_backend_token(settings)
        if not token:
            return None
        base = settings.backend_api_base_url.strip().rstrip("/")
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(
                    f"{base}/products",
                    params={"limit": 500},
                    headers={"Authorization": f"Bearer {token}"},
                )
                resp.raise_for_status()
                items = resp.json().get("data", [])
                if isinstance(items, list):
                    self._live_cache_items = items
                    self._live_cache_epoch = now
                    return items
        except Exception as exc:
            logger.warning("Live product query failed, using catalog snapshot: %s", exc)
        return None

    def search_availability(
        self, query: str, settings: Settings, max_results: int = 5
    ) -> Dict[str, Any]:
        if not self.is_loaded:
            self.load()

        requested_qty = extract_requested_quantity(query)
        size_hint = extract_size_hint(query)
        sku_matches = [m.upper() for m in SKU_PATTERN.findall(query)]

        raw_tokens = [
            SYNONYM_MAP.get(w, w)
            for w in re.sub(r"[^a-zA-Z0-9\s-]", " ", query.lower()).split()
            if len(w) >= 3 and w not in STOP_SEARCH_WORDS and not w.isdigit()
        ]
        category_filters = [w for w in raw_tokens if w in GENERIC_CATEGORY_WORDS]
        specific_tokens = [w for w in raw_tokens if w not in GENERIC_CATEGORY_WORDS]

        live_items = (
            self._fetch_live_products(settings)
            if settings.backend_api_base_url.strip()
            else None
        )
        source_mode = "live_backend_api" if live_items is not None else "catalog_snapshot"
        catalog = live_items if live_items is not None else self._snapshot_items

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for item in catalog:
            sku = str(item.get("sku_code", "")).upper()
            name = str(item.get("name", ""))
            cat = str(item.get("main_category", "")).lower()
            variant = str(item.get("variant_label", ""))
            size = str(item.get("size_label", ""))
            haystack = f"{name} {cat} {variant} {size}".lower()

            # Jika pengguna menyebut kategori eksplisit ('patung' atau 'salib') saja, saring kategori tersebut
            if category_filters and not any(cf in haystack for cf in category_filters):
                if sku not in sku_matches:
                    continue

            score = 0.0
            matched_specific = 0
            if sku in sku_matches:
                score += 12.0
                matched_specific += 1

            for tok in specific_tokens:
                if re.search(rf"\b{re.escape(tok)}\b", haystack) or tok in haystack:
                    score += 3.5
                    matched_specific += 1

            if size_hint and size_hint.lower() == size.lower():
                score += 2.5

            # Jika ada kata kunci spesifik (mis. 'yesus', 'maria', 'pieta'), WAJIB cocok minimal 1 kata spesifik
            # agar produk lain di kategori yang sama (mis. Bunda Maria saat menanyakan Yesus) tidak ikut muncul.
            if specific_tokens or sku_matches:
                if matched_specific > 0:
                    scored.append((score, item))
            elif category_filters or size_hint:
                scored.append((score + 1.0, item))

        exact_match_found = True
        if not scored:
            if specific_tokens or sku_matches:
                exact_match_found = False
                selected = []
            else:
                selected = catalog[:max_results]
        else:
            scored.sort(key=lambda pair: pair[0], reverse=True)
            selected = [it for _, it in scored[:max_results]]

        banded_items = []
        for it in selected:
            qty_raw = int(it.get("current_stock") or 0)
            st_status = it.get("stock_status")
            band_key, band_desc = mask_stock_to_band(
                current_stock=qty_raw,
                stock_status=st_status,
                requested_qty=requested_qty,
            )
            name_clean = str(it.get("name", ""))
            var_clean = str(it.get("variant_label") or "-")
            size_clean = str(it.get("size_label") or "-")
            banded_items.append(
                {
                    "sku_code": str(it.get("sku_code", "")),
                    "name": name_clean,
                    "variant_label": var_clean,
                    "size_label": size_clean,
                    "display_label": format_buyer_product_label(name_clean, var_clean, size_clean),
                    "availability_band": band_key,
                    "availability_text": band_desc,
                }
            )

        if banded_items:
            lead_item = banded_items[0]
            qty_part = f" sebanyak {requested_qty} unit" if requested_qty else ""
            wa_text = (
                f"Halo {settings.company_whatsapp_label}, saya ingin menanyakan harga dan pemesanan "
                f"{lead_item['display_label']}{qty_part}."
            )
        else:
            wa_text = (
                f"Halo {settings.company_whatsapp_label}, saya ingin menanyakan ketersediaan dan pemesanan "
                f"produk Maltajaya ({query.strip()[:100]})."
            )

        wa_url = build_whatsapp_handoff_url(settings.company_whatsapp_number, wa_text)
        return {
            "source_mode": source_mode,
            "is_synthetic_catalog": (source_mode == "catalog_snapshot" and self._snapshot_is_synthetic),
            "requested_qty": requested_qty,
            "exact_match_found": exact_match_found,
            "matched_items": banded_items,
            "whatsapp_handoff_url": wa_url,
        }
