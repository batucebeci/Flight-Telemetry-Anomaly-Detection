"""Multi-channel alert dispatcher: webhook, Slack, SMTP."""

from __future__ import annotations

import json
import os
import smtplib
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Any
from urllib import request as urllib_request

from .logger import get_logger


log = get_logger(__name__)


@dataclass
class Alert:
    severity: str            # "info" | "warning" | "critical"
    title: str
    body: str
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "severity": self.severity,
            "title": self.title,
            "body": self.body,
            "metadata": self.metadata,
        }


class NotificationChannel:
    enabled: bool = False
    name: str = "base"
    def send(self, alert: Alert) -> bool: raise NotImplementedError


class WebhookChannel(NotificationChannel):
    name = "webhook"
    def __init__(self, url: str | None = None):
        self.url = url or os.getenv("FTAD_WEBHOOK_URL", "")
        self.enabled = bool(self.url)

    def send(self, alert: Alert) -> bool:
        if not self.enabled:
            return False
        body = json.dumps(alert.as_dict()).encode("utf-8")
        req = urllib_request.Request(
            self.url, data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=5):
                pass
            return True
        except Exception as exc:
            log.warning("Webhook delivery failed: %s", exc)
            return False


class SlackChannel(NotificationChannel):
    name = "slack"
    def __init__(self, webhook_url: str | None = None):
        self.url = webhook_url or os.getenv("FTAD_SLACK_WEBHOOK_URL", "")
        self.enabled = bool(self.url)

    def send(self, alert: Alert) -> bool:
        if not self.enabled:
            return False
        color = {"critical": "#d62728", "warning": "#ff7f0e",
                 "info": "#1f77b4"}.get(alert.severity, "#888")
        payload = {
            "attachments": [{
                "color": color,
                "title": f"[{alert.severity.upper()}] {alert.title}",
                "text": alert.body,
                "fields": [
                    {"title": k, "value": str(v), "short": True}
                    for k, v in alert.metadata.items()
                ],
            }]
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            self.url, data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=5):
                pass
            return True
        except Exception as exc:
            log.warning("Slack delivery failed: %s", exc)
            return False


class EmailChannel(NotificationChannel):
    name = "email"
    def __init__(self):
        self.host = os.getenv("FTAD_SMTP_HOST", "")
        self.port = int(os.getenv("FTAD_SMTP_PORT", "587"))
        self.user = os.getenv("FTAD_SMTP_USER", "")
        self.password = os.getenv("FTAD_SMTP_PASS", "")
        self.to_addr = os.getenv("FTAD_SMTP_TO", "")
        self.from_addr = os.getenv("FTAD_SMTP_FROM", self.user)
        self.enabled = bool(self.host and self.user and self.to_addr)

    def send(self, alert: Alert) -> bool:
        if not self.enabled:
            return False
        msg = EmailMessage()
        msg["Subject"] = f"[FTAD][{alert.severity.upper()}] {alert.title}"
        msg["From"] = self.from_addr
        msg["To"] = self.to_addr
        details = "\n".join(f"{k}: {v}" for k, v in alert.metadata.items())
        msg.set_content(f"{alert.body}\n\n{details}")
        try:
            with smtplib.SMTP(self.host, self.port, timeout=10) as smtp:
                smtp.starttls()
                smtp.login(self.user, self.password)
                smtp.send_message(msg)
            return True
        except Exception as exc:
            log.warning("Email delivery failed: %s", exc)
            return False


class NotificationDispatcher:
    def __init__(self, channels: list[NotificationChannel] | None = None):
        self.channels = channels or [WebhookChannel(), SlackChannel(), EmailChannel()]

    def send(self, alert: Alert) -> dict[str, bool]:
        results: dict[str, bool] = {}
        for ch in self.channels:
            if not ch.enabled:
                results[ch.name] = False
                continue
            results[ch.name] = ch.send(alert)
        return results

    def critical_anomalies(self, df: Any, threshold: int = 5) -> int:
        if "is_anomaly" not in df.columns:
            return 0
        critical = df[(df["is_anomaly"] == 1) & (df["risk_level"] == "High")]
        if len(critical) < threshold:
            return 0
        alert = Alert(
            severity="critical",
            title="High-risk anomaly cluster",
            body=f"{len(critical)} high-risk anomalies detected.",
            metadata={
                "flights": ", ".join(map(str, sorted(set(critical["flight_id"])))),
                "max_score": round(float(critical["anomaly_score"].max()), 3),
            },
        )
        self.send(alert)
        return len(critical)
