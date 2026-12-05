from collections import OrderedDict
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

import httpx

from app.config import DATA_DIR, Settings

logger = logging.getLogger(__name__)

SKU_PATTERN = re.compile(r"\b([a-zA-Z]{1,4}-\d{2,4})\b")
QTY_PATTERN = re.compile(r"\b(\d{1,4})\s*(pcs|unit|buah|biji|patung|salib|set)\b", re.IGNORECASE)
SIZE_PATTERN = re.compile(r"\b(\d{2,3})\s*(cm|meter|m)\b", re.IGNORECASE)

GENERIC_CATEGORY_WORDS = {"patung", "salib"}
GENERIC_MATERIAL_WORDS = {"fiberglass", "resin", "cm"}

# Kata percakapan umum Bahasa Indonesia yang bukan nama tokoh/seri patung
CONVERSATIONAL_WORDS = {
    "apakah", "apa", "aja", "saja", "macam", "jenis", "varian", "koleksi", "model",
    "daftar", "list", "pilihan", "semua", "seluruh", "katalog", "ready", "stok",
    "stock", "tersedia", "siap", "kirim", "ada", "masih", "mau", "ingin", "tanya",
    "cek", "lihat", "tampilkan", "kasih", "berikan", "tolong", "info", "infokan",
    "ketersediaan", "gudang", "bantul", "maltajaya", "untuk", "kebutuhan", "ambil",
    "pesan", "order", "beli", "berapa", "ukuran", "size", "tinggi", "bahan", "kode",
    "produk", "barang", "jadi", "saat", "ini", "sekarang", "hari", "minggu", "bulan",
    "kami", "saya", "aku", "kita", "toko", "gereja", "paroki", "kalau", "jika",
    "bila", "butuh", "perlu", "cukup", "tidak", "nggak", "enggak", "belum", "sudah",
    "bisa", "boleh", "ya", "dong", "deh", "nih", "kak", "pak", "bu", "mas", "mbak",
    "min", "admin", "gan", "bro", "dan", "atau", "yang", "di", "ke", "dari", "pada",
    "dengan", "buat", "punya", "jual", "cari", "kira", "pcs", "unit", "buah", "biji",
    "cara", "langkah", "prosedur", "grosir", "ecer", "mitra", "rekanan", "langganan",
    "pemesanan", "pembelian", "nota", "harga",
}

SYNONYM_MAP = {
    "jesus": "yesus",
    "kristus": "yesus",
    "josef": "yosef",
    "yusuf": "yosef",
    "yoseph": "yosef",
    "michael": "mikael",
    "gabrielle": "gabriel",
    "carmel": "karmel",
    "theresa": "theresia",
    "benedictus": "benedict",
    "benediktus": "benedict",
    "sonokeling": "sono",
    "eboni": "hitam",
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


def infer_product_line(item: Dict[str, Any]) -> str:
    explicit = str(item.get("sub_category_label") or "").strip()
    if explicit:
        return explicit

    name_low = str(item.get("name", "")).lower()
    cat_low = str(item.get("main_category", "")).lower()
    if cat_low == "salib" or name_low.startswith("salib"):
        if "benedict" in name_low and "medali" in name_low:
            return "Salib Benedict's Medali Kayu"
        if "benedict" in name_low:
            return "Salib Benedict's"
        if "malta" in name_low or "ikat" in name_low or "bunga" in name_low:
            return "Salib Motif Malta"
        if "meja" in name_low or "duduk" in name_low or "altar" in name_low:
            return "Salib Meja/Duduk Kayu"
        return "Salib Dinding Kayu"

    if "lourdes" in name_low:
        return "Patung Maria Lourdes"
    if "tangan terbuka" in name_low and "maria" in name_low:
        return "Patung Maria Tangan Terbuka"
    if "maria" in name_low or "fatima" in name_low:
        return "Patung Bunda Maria"
    if "keluarga" in name_low:
        return "Patung Keluarga Kudus"
    if "yesus" in name_low or "jesus" in name_low or "ecce homo" in name_low or "kerahiman" in name_low:
        return "Patung Yesus"
    if "pieta" in name_low and "lilin" not in name_low:
        return "Patung Pieta"
    if "perjamuan" in name_low:
        return "Relief Perjamuan Kudus"
    if "natal" in name_low or "jalan salib" in name_low:
        return "Perlengkapan Natal & Jalan Salib"
    if "lilin" in name_low:
        return "Tempat Lilin Doa"
    return "Patung Santo & Santa"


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
    if stock_status == "uninitialized" or current_stock <= 0:
        return ("pre_order", "Pesanan Cetak")

    if requested_qty is not None:
        if current_stock >= requested_qty:
            return ("ready_stock", f"Tersedia ({requested_qty} buah siap)")
        return ("limited_stock", "Stok Terbatas")

    if current_stock >= 10:
        return ("ready_stock", "Tersedia")
    return ("limited_stock", "Stok Terbatas")


def build_grouped_overview_lines(items: List[Dict[str, Any]], only_ready: bool = False) -> List[str]:
    """Rangkum stok puluhan SKU menjadi daftar per lini produk yang padat dan mudah dibaca pembeli."""
    grouped: "OrderedDict[str, OrderedDict[str, List[str]]]" = OrderedDict()
    for it in items:
        qty = int(it.get("current_stock") or 0)
        if only_ready and qty <= 0:
            continue
        if str(it.get("sku_code", "")).startswith("DEMO "):
            continue
        line_name = infer_product_line(it)
        prod_name = str(it.get("name", "")).strip()
        short_name = re.sub(r"^(Patung|Salib)\s+", "", prod_name, flags=re.IGNORECASE).strip()
        size_lbl = str(it.get("size_label") or "").strip()

        if line_name not in grouped:
            grouped[line_name] = OrderedDict()
        if short_name not in grouped[line_name]:
            grouped[line_name][short_name] = []
        if size_lbl and size_lbl != "-" and size_lbl not in grouped[line_name][short_name]:
            grouped[line_name][short_name].append(size_lbl)

    summary_lines: List[str] = []
    for line_name, models_map in grouped.items():
        model_parts: List[str] = []
        for m_name, sizes in list(models_map.items())[:6]:
            if sizes:
                model_parts.append(f"{m_name} ({', '.join(sizes)})")
            else:
                model_parts.append(m_name)
        summary_lines.append(f"• {line_name}: {'; '.join(model_parts)}")
    return summary_lines


def build_grouped_model_lines(banded_items: List[Dict[str, Any]]) -> List[str]:
    """Kelompokkan item hasil pencarian spesifik yang memiliki nama sama tetapi beda ukuran/warna."""
    grouped: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
    for m in banded_items:
        nm = m["name"]
        if nm not in grouped:
            grouped[nm] = []
        grouped[nm].append(m)

    lines: List[str] = []
    for nm, variants in grouped.items():
        if len(variants) == 1:
            v = variants[0]
            label = v.get("display_label") or nm
            if v["availability_band"] == "pre_order":
                lines.append(f"• {label} — Pesanan Cetak")
            elif v["availability_band"] == "limited_stock":
                lines.append(f"• {label} — Stok Terbatas")
            else:
                lines.append(f"• {label}")
        else:
            ready_specs = []
            po_specs = []
            for v in variants:
                spec_parts = [
                    p for p in (v["size_label"], v["variant_label"])
                    if p and p != "-"
                ]
                spec_txt = " ".join(spec_parts)
                if v["availability_band"] == "pre_order":
                    po_specs.append(spec_txt)
                else:
                    ready_specs.append(spec_txt)
            desc_chunks = []
            if ready_specs:
                desc_chunks.append(f"tersedia {', '.join(ready_specs)}")
            if po_specs:
                desc_chunks.append(f"pesanan cetak {', '.join(po_specs)}")
            lines.append(f"• {nm} ({'; '.join(desc_chunks)})")
    return lines


class LiveStockBandingService:
    """Pencari ketersediaan produk berbasis kamus entitas katalog & pengelompokan lini produk."""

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

    @staticmethod
    def _extract_catalog_vocabulary(catalog: List[Dict[str, Any]]) -> Set[str]:
        vocab: Set[str] = set()
        for item in catalog:
            if str(item.get("sku_code", "")).startswith("DEMO "):
                continue
            text = " ".join(
                str(item.get(k) or "")
                for k in ("name", "variant_label", "sub_category_label")
            ).lower()
            for tok in re.sub(r"[^a-z0-9\s]", " ", text).split():
                norm = SYNONYM_MAP.get(tok, tok)
                if (
                    len(norm) >= 3
                    and not norm.isdigit()
                    and norm not in GENERIC_CATEGORY_WORDS
                    and norm not in GENERIC_MATERIAL_WORDS
                    and norm not in CONVERSATIONAL_WORDS
                ):
                    vocab.add(norm)
        return vocab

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
        if self._live_cache_items is not None and (now - self._live_cache_epoch) < 8.0:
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
        self, query: str, settings: Settings, max_results: int = 12
    ) -> Dict[str, Any]:
        if not self.is_loaded:
            self.load()

        requested_qty = extract_requested_quantity(query)
        size_hint = extract_size_hint(query)
        sku_matches = [m.upper() for m in SKU_PATTERN.findall(query)]

        live_items = (
            self._fetch_live_products(settings)
            if settings.backend_api_base_url.strip()
            else None
        )
        source_mode = "live_backend_api" if live_items is not None else "catalog_snapshot"
        raw_catalog = live_items if live_items is not None else self._snapshot_items
        catalog = [it for it in raw_catalog if not str(it.get("sku_code", "")).startswith("DEMO ")]

        catalog_vocab = self._extract_catalog_vocabulary(catalog)

        normalized_tokens = [
            SYNONYM_MAP.get(w, w)
            for w in re.sub(r"[^a-zA-Z0-9\s-]", " ", query.lower()).split()
            if len(w) >= 3 and not w.isdigit()
        ]
        category_filters = [w for w in normalized_tokens if w in GENERIC_CATEGORY_WORDS]
        matched_vocab_tokens = [w for w in normalized_tokens if w in catalog_vocab]
        unknown_non_conv_tokens = [
            w
            for w in normalized_tokens
            if w not in catalog_vocab
            and w not in GENERIC_CATEGORY_WORDS
            and w not in GENERIC_MATERIAL_WORDS
            and w not in CONVERSATIONAL_WORDS
        ]

        wants_only_ready = any(w in query.lower() for w in ("ready", "tersedia", "siap kirim"))

        # 1. Pertanyaan gambaran umum katalog ("ada patung apa aja sekarang yang ready?", "ada salib apa aja?")
        if not matched_vocab_tokens and not sku_matches and not size_hint and not unknown_non_conv_tokens:
            cat_subset = [
                it
                for it in catalog
                if not category_filters
                or str(it.get("main_category", "")).lower() in category_filters
            ]
            overview_lines = build_grouped_overview_lines(cat_subset, only_ready=wants_only_ready)
            target_cat = (
                "patung"
                if category_filters == ["patung"]
                else ("salib" if category_filters == ["salib"] else "patung dan salib")
            )
            wa_text = (
                f"Halo {settings.company_whatsapp_label}, saya ingin menanyakan katalog {target_cat} "
                "serta daftar harga pemesanan."
            )
            return {
                "source_mode": source_mode,
                "query_mode": "broad_overview",
                "target_category": target_cat,
                "total_active_skus_in_category": len(cat_subset),
                "ready_skus_in_category": sum(1 for it in cat_subset if int(it.get("current_stock") or 0) > 0),
                "overview_lines": overview_lines,
                "is_synthetic_catalog": (source_mode == "catalog_snapshot" and self._snapshot_is_synthetic),
                "requested_qty": requested_qty,
                "exact_match_found": True,
                "matched_items": [],
                "grouped_model_lines": [],
                "whatsapp_handoff_url": build_whatsapp_handoff_url(settings.company_whatsapp_number, wa_text),
            }

        # 2. Jika ada kata tokoh/entitas asing yang tidak ada di katalog sama sekali (mis. "patung santo lukas")
        only_honorific_matched = set(matched_vocab_tokens).issubset({"santo", "santa", "bunda"})
        if unknown_non_conv_tokens and (not matched_vocab_tokens or only_honorific_matched) and not sku_matches:
            wa_text = (
                f"Halo {settings.company_whatsapp_label}, saya ingin menanyakan apakah bisa memesan cetak "
                f"produk: {query.strip()[:100]}."
            )
            return {
                "source_mode": source_mode,
                "query_mode": "unstocked_specific",
                "target_category": category_filters[0] if category_filters else "produk",
                "overview_lines": [],
                "is_synthetic_catalog": (source_mode == "catalog_snapshot" and self._snapshot_is_synthetic),
                "requested_qty": requested_qty,
                "exact_match_found": False,
                "matched_items": [],
                "grouped_model_lines": [],
                "whatsapp_handoff_url": build_whatsapp_handoff_url(settings.company_whatsapp_number, wa_text),
            }

        # 3. Pencarian lini/tokoh/ukuran spesifik (mis. "ada patung yesus apa aja", "patung maria lourdes 60 cm")
        scored: List[Tuple[float, Dict[str, Any]]] = []
        # Kata seperti 'santo'/'santa' bersifat gelar bila diikuti nama spesifik ('santo antonius')
        non_title_vocab = [t for t in matched_vocab_tokens if t not in {"santo", "santa"}]
        effective_vocab = non_title_vocab if non_title_vocab else matched_vocab_tokens

        for item in catalog:
            sku = str(item.get("sku_code", "")).upper()
            name = str(item.get("name", ""))
            cat = str(item.get("main_category", "")).lower()
            variant = str(item.get("variant_label", ""))
            size = str(item.get("size_label", ""))
            sub_lbl = infer_product_line(item)
            haystack_raw = f"{name} {cat} {variant} {size} {sub_lbl}".lower()
            haystack_words = {
                SYNONYM_MAP.get(w, w)
                for w in re.sub(r"[^a-z0-9\s]", " ", haystack_raw).split()
            }

            if category_filters and cat not in category_filters and sku not in sku_matches:
                continue

            score = 0.0
            matched_count = 0
            if sku in sku_matches:
                score += 15.0
                matched_count += 1

            for tok in effective_vocab:
                if tok in haystack_words or tok in haystack_raw:
                    # Beri bobot lebih tinggi jika cocok di nama produk langsung (bukan hanya nama lini)
                    if tok in name.lower():
                        score += 5.0
                    else:
                        score += 2.5
                    matched_count += 1

            if size_hint:
                if size_hint.lower() == size.lower():
                    score += 4.0
                    if not effective_vocab and not sku_matches:
                        matched_count += 1
                elif effective_vocab and len(effective_vocab) >= 1 and requested_qty is not None:
                    # Jika bertanya ketersediaan kuantitas untuk ukuran spesifik (mis. 60 cm ready 5 buah), utamakan ukuran tersebut
                    score -= 1.5

            if matched_count > 0 and score > 0:
                # Jika banyak token spesifik disebut (mis. 'maria lourdes'), wajib cocok seluruh token inti jika ada yang cocok penuh
                scored.append((matched_count * 10.0 + score, item))

        # Bila ada item yang cocok dengan SEMUA effective_vocab, saring hanya yang cocok penuh agar presisi tinggi
        if effective_vocab and len(effective_vocab) >= 2:
            full_matches = [
                pair for pair in scored if pair[0] >= (len(effective_vocab) * 10.0)
            ]
            if full_matches:
                scored = full_matches

        # Bila pengguna menyebut ukuran spesifik & kuantitas (mis. "Maria 60 cm 5 buah") dan ukuran itu ada, saring ukuran tsb
        if size_hint and requested_qty is not None:
            exact_size_matches = [
                pair for pair in scored if str(pair[1].get("size_label", "")).lower() == size_hint.lower()
            ]
            if exact_size_matches:
                scored = exact_size_matches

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

        grouped_lines = build_grouped_model_lines(banded_items)
        if banded_items:
            lead_item = banded_items[0]
            qty_part = f" sebanyak {requested_qty} buah" if requested_qty else ""
            wa_text = (
                f"Halo {settings.company_whatsapp_label}, saya ingin menanyakan harga dan pemesanan "
                f"{lead_item['display_label']}{qty_part}."
            )
        else:
            wa_text = (
                f"Halo {settings.company_whatsapp_label}, saya ingin menanyakan ketersediaan dan pemesanan "
                f"produk Maltajaya ({query.strip()[:100]})."
            )

        return {
            "source_mode": source_mode,
            "query_mode": "specific_search",
            "overview_lines": [],
            "is_synthetic_catalog": (source_mode == "catalog_snapshot" and self._snapshot_is_synthetic),
            "requested_qty": requested_qty,
            "exact_match_found": len(banded_items) > 0,
            "matched_items": banded_items,
            "grouped_model_lines": grouped_lines,
            "whatsapp_handoff_url": build_whatsapp_handoff_url(settings.company_whatsapp_number, wa_text),
        }
