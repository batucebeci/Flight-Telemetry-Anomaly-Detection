"""Live streaming source adapters (MQTT, Kafka)."""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

from .logger import get_logger
from .optional_deps import require


log = get_logger(__name__)


@dataclass
class StreamMessage:
    topic: str
    payload: dict
    received_at: float = field(default_factory=time.time)


class StreamSource:
    """Common interface — subclasses override connect/iter/close."""
    def connect(self) -> None: raise NotImplementedError
    def messages(self, max_messages: int | None = None) -> Iterator[StreamMessage]:
        raise NotImplementedError
    def close(self) -> None: raise NotImplementedError


class MQTTStreamSource(StreamSource):
    def __init__(self, host: str = "localhost", port: int = 1883,
                 topic: str = "telemetry/#", client_id: str = "ftad-dashboard"):
        self.host, self.port, self.topic, self.client_id = host, port, topic, client_id
        self._client = None
        self._queue: queue.Queue[StreamMessage] = queue.Queue()
        self._stop = threading.Event()

    def _on_message(self, _client, _userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            payload = {"raw": msg.payload.decode("utf-8", errors="replace")}
        self._queue.put(StreamMessage(topic=msg.topic, payload=payload))

    def connect(self) -> None:
        mqtt = require("paho.mqtt.client")
        self._client = mqtt.Client(client_id=self.client_id)
        self._client.on_message = self._on_message
        self._client.connect(self.host, self.port, keepalive=60)
        self._client.subscribe(self.topic, qos=1)
        self._client.loop_start()
        log.info("MQTT connected: %s:%d %s", self.host, self.port, self.topic)

    def messages(self, max_messages: int | None = None) -> Iterator[StreamMessage]:
        count = 0
        while not self._stop.is_set():
            try:
                msg = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            yield msg
            count += 1
            if max_messages is not None and count >= max_messages:
                return

    def close(self) -> None:
        self._stop.set()
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()


class KafkaStreamSource(StreamSource):
    def __init__(self, bootstrap_servers: str = "localhost:9092",
                 topic: str = "telemetry", group_id: str = "ftad-dashboard"):
        self.bootstrap_servers, self.topic, self.group_id = bootstrap_servers, topic, group_id
        self._consumer = None

    def connect(self) -> None:
        kafka = require("kafka")
        self._consumer = kafka.KafkaConsumer(
            self.topic,
            bootstrap_servers=self.bootstrap_servers.split(","),
            group_id=self.group_id,
            value_deserializer=lambda v: json.loads(v.decode("utf-8")),
            auto_offset_reset="earliest",
            enable_auto_commit=True,
        )
        log.info("Kafka connected: %s %s", self.bootstrap_servers, self.topic)

    def messages(self, max_messages: int | None = None) -> Iterator[StreamMessage]:
        if self._consumer is None:
            raise RuntimeError("KafkaStreamSource.connect must be called first")
        count = 0
        for raw in self._consumer:
            yield StreamMessage(topic=raw.topic, payload=raw.value)
            count += 1
            if max_messages is not None and count >= max_messages:
                return

    def close(self) -> None:
        if self._consumer is not None:
            self._consumer.close()


def consume_to_callback(
    source: StreamSource,
    callback: Callable[[StreamMessage], None],
    max_messages: int | None = None,
) -> int:
    source.connect()
    count = 0
    try:
        for msg in source.messages(max_messages=max_messages):
            callback(msg)
            count += 1
    finally:
        source.close()
    return count
