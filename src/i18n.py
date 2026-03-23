"""Lightweight i18n (Turkish / English)."""

from __future__ import annotations

import os
from typing import Literal


Locale = Literal["en", "tr"]


TRANSLATIONS: dict[str, dict[Locale, str]] = {
    "upload_dataset": {"en": "Upload Dataset", "tr": "Veri Seti Yükle"},
    "telemetry_overview": {"en": "Telemetry Overview", "tr": "Telemetri Özeti"},
    "time_series_analysis": {"en": "Time Series Analysis", "tr": "Zaman Serisi Analizi"},
    "anomaly_detection": {"en": "Anomaly Detection", "tr": "Anomali Tespiti"},
    "model_comparison": {"en": "Model Comparison", "tr": "Model Karşılaştırma"},
    "explainability": {"en": "Explainability", "tr": "Açıklanabilirlik"},
    "hyperparameter_tuning": {"en": "Hyperparameter Tuning", "tr": "Hiperparametre Optimizasyonu"},
    "live_monitoring": {"en": "Live Monitoring", "tr": "Canlı İzleme"},
    "anomaly_report": {"en": "Anomaly Report", "tr": "Anomali Raporu"},
    "model_registry": {"en": "Model Registry", "tr": "Model Kayıtları"},
    "export_results": {"en": "Export Results", "tr": "Sonuçları Dışa Aktar"},
    "drift_detection": {"en": "Concept Drift", "tr": "Kavram Kayması"},
    "feedback_labeling": {"en": "Feedback & Labeling", "tr": "Geri Bildirim & Etiketleme"},
    "map_view": {"en": "Map View", "tr": "Harita Görünümü"},
    "settings": {"en": "Settings", "tr": "Ayarlar"},
    "rows": {"en": "Rows", "tr": "Satır"},
    "flights": {"en": "Flights", "tr": "Uçuş"},
    "missing": {"en": "Missing", "tr": "Eksik"},
    "anomalies": {"en": "Anomalies", "tr": "Anomaliler"},
    "model": {"en": "Model", "tr": "Model"},
    "run_detection": {"en": "Run detection", "tr": "Tespiti çalıştır"},
    "run_all_models": {"en": "Run all models", "tr": "Tüm modelleri çalıştır"},
    "save_bundle": {"en": "Save bundle", "tr": "Bundle'ı kaydet"},
    "language": {"en": "Language", "tr": "Dil"},
    "dark_mode": {"en": "Dark mode", "tr": "Karanlık mod"},
    "high_risk": {"en": "High", "tr": "Yüksek"},
    "medium_risk": {"en": "Medium", "tr": "Orta"},
    "low_risk": {"en": "Low", "tr": "Düşük"},
    "no_dataset": {"en": "Upload or generate a dataset first.",
                   "tr": "Önce bir veri seti yükleyin veya oluşturun."},
}


_current_locale: Locale = os.getenv("FTAD_LOCALE", "en")  # type: ignore


def set_locale(locale: Locale) -> None:
    global _current_locale
    _current_locale = locale


def get_locale() -> Locale:
    return _current_locale


def t(key: str, **format_kwargs) -> str:
    entry = TRANSLATIONS.get(key)
    if entry is None:
        return key.format(**format_kwargs) if format_kwargs else key
    value = entry.get(_current_locale) or entry.get("en", key)
    return value.format(**format_kwargs) if format_kwargs else value
