"""Find Anything search WebSocket handler (wss://<controller>:7443/wss/nl-search/v1)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import ssl
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from .config import Config, SearchConfig
from .control import DeviceStateStore
from .embedder import Embedder, OllamaTextEmbedder
from .languages import select_language, translate_dictionary
from .ram_tags import RamTagVocabulary
from .search_translation import OllamaTranslator
from .semantic_search import SemanticTagIndex
from .temporal import parse_time_window
from .tls import PinnedTCPConnector, load_or_pin_fingerprint
from .ucp4 import MAX_RECORD_BYTES, decode_message, make_response

__all__ = ["SearchService", "parse_time_window"]

LOG = logging.getLogger(__name__)
MAX_SEARCH_IMAGE_BYTES = 6 * 1024 * 1024
_MAX_PENDING_REQUESTS = 4


class SearchService:
    """Connects to Protect's NL Search WebSocket and serves NL_PARSE & IMAGE_SEARCH."""

    def __init__(
        self,
        config: Config,
        store: DeviceStateStore,
        embedder: Embedder,
        vocab: RamTagVocabulary,
        *,
        client_ssl_context: ssl.SSLContext,
        search_fingerprint: str | None,
        media_fingerprint: str,
        semantic_index: SemanticTagIndex | None = None,
    ) -> None:
        self.config = config
        self.search_config = getattr(config, "search", None) or SearchConfig()
        self._translator: OllamaTranslator | None = None
        if self.search_config.uses_ollama:
            base_url, model = config.search_ollama_settings()
            self._translator = OllamaTranslator(base_url, model, self.search_config.translation)
        self.store = store
        self.embedder = embedder
        self.vocab = vocab
        self.client_ssl_context = client_ssl_context
        self.search_fingerprint = search_fingerprint
        self.media_fingerprint = media_fingerprint

        emb_cfg = getattr(config, "embeddings", None)
        cache_dir_raw = getattr(emb_cfg, "model_dir", None)
        cache_dir = Path(cache_dir_raw) if cache_dir_raw else None
        self.semantic_index = semantic_index or SemanticTagIndex(
            vocab, embedder, cache_dir=cache_dir
        )

        self._inference_lock = asyncio.Lock()
        self._lifecycle_lock = asyncio.Lock()
        self._stopping = False
        self._task: asyncio.Task[None] | None = None
        self._warmup_task: asyncio.Task[None] | None = None
        self._session: aiohttp.ClientSession | None = None
        self._media_session: aiohttp.ClientSession | None = None
        self.connected = False
        self.last_error: str | None = None
        self.queries_served = 0
        self.image_queries_served = 0

    @property
    def search_url(self) -> str:
        host = self.config.controller.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"wss://{host}:{self.config.controller.search_port}/wss/nl-search/v1"

    def _ensure_search_session(self) -> aiohttp.ClientSession:
        assert self.search_fingerprint is not None
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=PinnedTCPConnector(
                    ssl_context=self.client_ssl_context,
                    expected_fingerprint=self.search_fingerprint,
                ),
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
            )
        return self._session

    async def _infer[T](self, run: Callable[[], Coroutine[Any, Any, T]]) -> T:
        async with self._inference_lock:
            if isinstance(self.embedder, OllamaTextEmbedder):
                return await run()
            task = asyncio.create_task(run())
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                # Cancelling an asyncio wait cannot stop ONNX running in a thread.
                # Hold the slot even if shutdown interrupts the drain a second time.
                while not task.done():
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await asyncio.shield(task)
                if not task.cancelled():
                    task.exception()
                raise

    async def _warm_semantic_index(self) -> None:
        try:
            await self.semantic_index.prepare(embed_batch=self._embed_index_batch)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.semantic_index.last_error = f"{type(exc).__name__}: {exc}"
            LOG.warning("Background semantic tag index warmup failed: %s", self.semantic_index.last_error)

    async def _embed_index_batch(self, texts: list[str], batch_size: int) -> list[list[float]]:
        return await self._infer(
            lambda: self.embedder.embed_texts_batch(texts, batch_size=batch_size)  # type: ignore[attr-defined]
        )

    async def start(self) -> None:
        async with self._lifecycle_lock:
            if self._task is not None or not self.config.embeddings.enabled:
                return
            self._stopping = False
            if self.search_fingerprint is not None:
                self._ensure_search_session()
            self._media_session = aiohttp.ClientSession(
                connector=PinnedTCPConnector(
                    ssl_context=self.client_ssl_context,
                    expected_fingerprint=self.media_fingerprint,
                ),
                timeout=aiohttp.ClientTimeout(total=20),
            )
            if self.semantic_index.supports_semantic and not getattr(
                self.embedder, "lazy_text_model", False
            ):
                self._warmup_task = asyncio.create_task(
                    self._warm_semantic_index(), name="keystone-semantic-tags"
                )
            self._task = asyncio.create_task(self._run_loop(), name="keystone-search")

    async def stop(self) -> None:
        async with self._lifecycle_lock:
            self._stopping = True
            tasks = [task for task in (self._warmup_task, self._task) if task is not None]
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            self._warmup_task = None
            self._task = None
            await self.semantic_index.close()
            for sess in (self._session, self._media_session):
                if sess is not None and not sess.closed:
                    await sess.close()
            self._session = None
            self._media_session = None
            if self._translator is not None:
                await self._translator.close()
            self.connected = False

    async def _run_loop(self) -> None:
        backoff = 2.0
        while not self._stopping:
            if not self.store.adopted:
                await asyncio.sleep(2.0)
                continue
            try:
                if self.search_fingerprint is None:
                    self.search_fingerprint, _ = await asyncio.to_thread(
                        load_or_pin_fingerprint,
                        self.config.state_dir,
                        "search",
                        self.config.controller.host,
                        self.config.controller.search_port,
                        configured_fingerprint=self.config.controller.search_fingerprint,
                        auto_pin=self.config.controller.auto_pin_tls,
                    )
                if self._stopping:
                    return
                self._ensure_search_session()
                await self._connect_once()
                backoff = 2.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._stopping:
                    return
                self.connected = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                LOG.warning("Search WSS disconnected (%s); retrying in %.0fs", self.last_error, backoff)
                backoff = min(30.0, backoff * 2)
                await asyncio.sleep(backoff)

    async def _connect_once(self) -> None:
        assert self._session is not None
        try:
            async with self._session.ws_connect(
                self.search_url,
                headers={"x-ident": self.store.mac.lower()},
                protocols=("ucp4",),
                heartbeat=30,
                max_msg_size=MAX_RECORD_BYTES,
            ) as ws:
                self.connected = True
                self.last_error = None
                LOG.info("Connected Find Anything search WSS to %s", self.search_url)
                await self._serve_requests(ws)
        finally:
            self.connected = False
            if self._translator is not None:
                await self._translator.close()

    async def _serve_requests(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        pending: deque[tuple[asyncio.Task[bytes | None], asyncio.Event]] = deque()
        slots = asyncio.BoundedSemaphore(_MAX_PENDING_REQUESTS)
        has_pending = asyncio.Event()

        def signal_head() -> None:
            if len(pending) > 1:
                pending[0][1].set()

        async def send_replies() -> None:
            # Protect's tolerance for out-of-order replies is undocumented.
            while True:
                await has_pending.wait()
                task, _ = pending[0]
                reply = await asyncio.shield(task)
                if reply is not None and not ws.closed:
                    await ws.send_bytes(reply)
                pending.popleft()
                if not pending:
                    has_pending.clear()
                signal_head()
                slots.release()

        async with asyncio.TaskGroup() as group:
            writer = group.create_task(send_replies())
            async for frame in ws:
                if frame.type == aiohttp.WSMsgType.BINARY:
                    await slots.acquire()
                    waiting_reply = asyncio.Event()
                    task = group.create_task(
                        self.handle_frame(frame.data, waiting_reply=waiting_reply)
                    )
                    pending.append((task, waiting_reply))
                    has_pending.set()
                    signal_head()
                elif frame.type == aiohttp.WSMsgType.ERROR:
                    raise ConnectionError("Search WebSocket transport error")
            writer.cancel()
            for task, _ in pending:
                task.cancel()

    async def handle_frame(
        self, wire: bytes, *, waiting_reply: asyncio.Event | None = None
    ) -> bytes | None:
        msg = decode_message(wire)
        if msg.header.get("type") != "request":
            return None
        req_id = str(msg.header.get("id") or "")
        action = str(msg.header.get("action") or "")

        try:
            if action == "NL_PARSE":
                result = await self._handle_nl_parse(msg.body, waiting_reply=waiting_reply)
            elif action == "IMAGE_SEARCH":
                result = await self._handle_image_search(msg.body)
            else:
                return make_response(req_id, {}, error=f"Unsupported search action: {action}", error_code=95)
            return make_response(req_id, result, error=None, error_code=0)
        except Exception as exc:
            LOG.warning("Search %s failed: %s", action, exc)
            return make_response(req_id, {}, error=str(exc), error_code=5)

    async def _handle_nl_parse(
        self, body: dict[str, Any], *, waiting_reply: asyncio.Event | None = None
    ) -> dict[str, Any]:
        query = str(body.get("querySentence") or "").strip()
        if not query:
            raise ValueError("Empty querySentence")

        t0 = time.monotonic()
        vehicles = getattr(self.config, "vehicles", None) or {}
        nicknames = tuple(sorted(vehicles.values(), key=len, reverse=True))
        protected_names = nicknames
        if self.search_config.language != "en":
            query = unicodedata.normalize("NFC", query)
            protected_names = tuple(unicodedata.normalize("NFC", name) for name in nicknames)
        temporal_language = select_language(
            query, self.search_config.language, self.search_config.auto_default_language, protected_names
        )
        time_filters = parse_time_window(
            query, int(time.time() * 1000), self.store.timezone,
            language=temporal_language, protected_names=protected_names,
        )
        visual = time_filters.pop("visualQuery")
        translation = self.search_config.translation
        visual_language = None
        if visual and translation.enabled:
            visual_language = select_language(
                visual,
                self.search_config.language,
                self.search_config.auto_default_language,
                protected_names,
                visual_only=True,
                command_source=query,
            )
        if visual_language is not None:
            if self._translator is not None:
                translated = await self._translator.translate(
                    visual, visual_language, protected_names, waiting_reply=waiting_reply
                )
                if translated is not None:
                    visual = translated
                elif not translation.fallback_to_original:
                    raise RuntimeError("Find Anything query translation unavailable")
            elif translation.backend == "dictionary":
                visual = translate_dictionary(visual, visual_language, protected_names)

        # Resolve configured household vehicle nicknames before semantic tag extraction so a
        # nickname like "Blueberry" maps to vehicle tags instead of fruit tags.
        remaining = visual.replace("’", "'")
        nickname_tags: list[dict[str, Any]] = []
        for nickname, normalized_name in zip(nicknames, protected_names, strict=True):
            name = str(normalized_name).replace("’", "'").strip()
            if not name:
                continue
            remaining, matches = re.subn(
                rf"(?<!\w){re.escape(name)}(?!\w)", " ", remaining, flags=re.IGNORECASE
            )
            if matches:
                nickname_tags.append(
                    {"matchedWord": nickname, "tags": self.vocab.vehicle_tags(name)}
                )
        remaining = " ".join(remaining.split()).strip(" ,.!?")

        analysis = await self._infer(
            lambda: self.semantic_index.analyze_query(
                remaining,
                embed_query=visual if temporal_language is not None else (visual or query),
                background_embed_batch=self._embed_index_batch,
            )
        )
        key_tags = nickname_tags + analysis.key_tags
        object_types = list(analysis.object_types)
        if nickname_tags and "vehicle" not in object_types:
            object_types.append("vehicle")

        self.queries_served += 1
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        LOG.info(
            "Find Anything NL_PARSE query=%r -> visual=%r objectTypes=%s keyTags=%d semantic=%s (%.0fms)",
            query,
            visual,
            object_types,
            len(key_tags),
            analysis.used_semantic_index,
            elapsed_ms,
        )
        return {
            "keyTags": key_tags,
            "objectTypes": object_types,
            "txtEmbed": [round(v, 6) for v in analysis.txt_embed],
            "model": self.embedder.model_name,
            "dim": self.embedder.dimensions,
            "exact_match": False,
            **time_filters,
        }

    async def _handle_image_search(self, body: dict[str, Any]) -> dict[str, Any]:
        uri = str(body.get("imgUri") or "").strip()
        parsed = urlsplit(uri)
        if (
            parsed.scheme != "https"
            or parsed.hostname != self.config.controller.host
            or (parsed.port or 443) != self.config.controller.media_port
            or not parsed.path.startswith("/internal/files/")
            or ".." in parsed.path
        ):
            raise ValueError(f"Rejected unexpected IMAGE_SEARCH URI: {uri!r}")

        assert self._media_session is not None
        headers = {
            "x-ident": self.store.mac,
            "x-type": self.config.device.model,
            "x-sysid": self.config.device.sysid,
        }
        async with self._media_session.get(uri, headers=headers, allow_redirects=False) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Protect image fetch returned HTTP {resp.status}")
            try:
                await resp.content.readexactly(MAX_SEARCH_IMAGE_BYTES + 1)
            except asyncio.IncompleteReadError as exc:
                img_bytes = exc.partial
            else:
                raise ValueError("Search image exceeds maximum size")

        vectors = await self._infer(
            lambda: self.embedder.embed_image_crops(img_bytes, [(0.0, 0.0, 1.0, 1.0)])
        )
        self.image_queries_served += 1
        return {"imgEmbed": [round(v, 6) for v in vectors[0]]}
