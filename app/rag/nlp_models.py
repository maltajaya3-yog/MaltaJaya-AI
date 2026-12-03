from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np

from app.config import ARTIFACTS_DIR


class PartnerNLPService:
    """Layanan inferensi klasifikasi sentimen ulasan/keluhan mitra (2 kelas) dan router 4 intent B2B."""

    def __init__(
        self,
        sentiment_model_path: Path = ARTIFACTS_DIR / "notes_sentiment_model.joblib",
        intent_model_path: Path = ARTIFACTS_DIR / "intent_router_model.joblib",
    ) -> None:
        self.sentiment_model_path = sentiment_model_path
        self.intent_model_path = intent_model_path
        self._sentiment_bundle: Optional[dict] = None
        self._intent_bundle: Optional[dict] = None

    def load(self) -> bool:
        ok_sent = False
        ok_intent = False
        if self.sentiment_model_path.exists():
            self._sentiment_bundle = joblib.load(self.sentiment_model_path)
            ok_sent = True
        if self.intent_model_path.exists():
            self._intent_bundle = joblib.load(self.intent_model_path)
            ok_intent = True
        return ok_sent and ok_intent

    @property
    def is_loaded(self) -> bool:
        return self._sentiment_bundle is not None and self._intent_bundle is not None

    def classify_feedback(self, text: str) -> Dict[str, object]:
        if not self._sentiment_bundle and not self.load():
            raise RuntimeError("Artefak model klasifikasi sentimen mitra belum tersedia.")
        assert self._sentiment_bundle is not None
        pipe = self._sentiment_bundle["pipeline"]
        label_map: Dict[int, str] = self._sentiment_bundle["label_map"]

        probs = pipe.predict_proba([text])[0]
        pred_idx = int(np.argmax(probs))
        confidence = round(float(probs[pred_idx]), 4)
        label_name = label_map[pred_idx]
        needs_escalation = bool(pred_idx == 1)

        if needs_escalation:
            recommendation = (
                "Teruskan keluhan secara prioritas ke Owner/Manajer (Pak Mahmudi) beserta permintaan "
                "dokumentasi foto kondisi barang/nota untuk verifikasi penggantian atau perbaikan."
            )
        else:
            recommendation = (
                "Simpan sebagai ulasan positif mitra dan tawarkan bantuan pemesanan kembali bila dibutuhkan."
            )

        return {
            "label": label_name,
            "confidence": confidence,
            "needs_owner_escalation": needs_escalation,
            "model_name": str(self._sentiment_bundle.get("model_name", "tfidf_classifier")),
            "recommended_action": recommendation,
        }

    def predict_intent(self, query_text: str) -> Tuple[str, float, Dict[str, float]]:
        if not self._intent_bundle and not self.load():
            raise RuntimeError("Artefak model router 4 intent belum tersedia.")
        assert self._intent_bundle is not None
        pipe = self._intent_bundle["pipeline"]

        probs = pipe.predict_proba([query_text])[0]
        classes = list(pipe.classes_)
        best_idx = int(np.argmax(probs))
        intent = str(classes[best_idx])
        confidence = round(float(probs[best_idx]), 4)
        dist = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}
        return intent, confidence, dist
