import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from keystone.config import Config, SearchTranslationConfig, load_config
from keystone.embedder import OllamaTextEmbedder
from keystone.languages import LANGUAGES
from keystone.ram_tags import RamTagVocabulary
from keystone.search import SearchService
from keystone.search_translation import OllamaTranslator
from keystone.ucp4 import decode_message, make_request

DUTCH = LANGUAGES["nl"]


def client(*, cache_size=256, timeout_seconds=5):
    return OllamaTranslator(
        "http://127.0.0.1:11434/api",
        "test-model",
        SearchTranslationConfig(cache_size=cache_size, timeout_seconds=timeout_seconds),
    )


def mock_ollama(translator, *, raw=b"", status=200):
    response = MagicMock(status=status)
    response.content.readexactly = AsyncMock(
        side_effect=asyncio.IncompleteReadError(raw, len(raw) + 1)
    )
    session = MagicMock(close=AsyncMock())
    session.post.return_value.__aenter__.return_value = response
    translator._session = session
    return session


async def test_ollama_payload_limited_to_visual_text_and_restores_identifiers():
    translator = client()
    data = {"translation": "no white <keep0> <keep1> near <keep2> <keep3>"}
    raw = json.dumps({"done": True, "message": {"content": json.dumps(data)}}).encode()
    session = mock_ollama(translator, raw=raw)
    query = "geen witte Tesla AB-123-C bij Jan de Vries 42"
    assert await translator.translate(query, DUTCH, ("Jan de Vries",)) == (
        "no white Tesla AB-123-C near Jan de Vries 42"
    )
    args, kwargs = session.post.call_args
    payload = kwargs["json"]
    assert args == ("http://127.0.0.1:11434/api/chat",)
    assert payload["model"] == "test-model"
    assert not payload["stream"]
    assert not kwargs["allow_redirects"]
    assert payload["options"]["num_predict"] > 0
    assert "tools" not in payload
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1] == {
        "role": "user",
        "content": "geen witte <keep0> <keep1> bij <keep2> <keep3>",
    }
    await translator.close()
    session.close.assert_awaited_once()


@pytest.mark.parametrize(
    "raw",
    [
        b"not-json",
        b"[]",
        b'{"done":false}',
        b'{"done":true,"message":1}',
        b'{"done":true,"message":{"content":"red car"}}',
        b'{"done":true,"message":{"content":"{\\"translation\\":\\"\\"}"}}',
        b'{"done":true,"message":{"content":"{\\"translation\\":\\"red car\\",\\"other\\":true}"}}',
        b'{"done":true,"message":{"content":"{\\"translation\\":\\"red car\\"}","tool_calls":[{}]}}',
        b'{"done":true,"done_reason":"length","message":{"content":"{\\"translation\\":\\"red car\\"}"}}',
        json.dumps(
            {"done": True, "message": {"content": json.dumps({"translation": "x" * 513})}}
        ).encode(),
        json.dumps(
            {"done": True, "message": {"content": json.dumps({"translation": "red\ncar"})}}
        ).encode(),
    ],
)
async def test_malformed_ollama_responses_are_not_cached(raw):
    translator = client()
    session = mock_ollama(translator, raw=raw)
    for _ in range(2):
        assert await translator.translate("rode auto", DUTCH) is None
    assert session.post.call_count == 2


async def test_oversized_ollama_response():
    translator = client()
    session = mock_ollama(translator)
    response = session.post.return_value.__aenter__.return_value
    response.content.readexactly.side_effect = None
    response.content.readexactly.return_value = b"x" * (16 * 1024 + 1)
    assert await translator.translate("rode auto", DUTCH) is None


@pytest.mark.parametrize(
    ("text", "result"),
    [
        ("rode bestelbus AB123C", "red van"),
        ("rode bestelbus AB-123-C", "red van <keep0> <keep0>"),
        ("rode bestelbus", "red van <keep0>"),
        ("geen rode bestelbus", "red van"),
        ("rode bestelbus", "no red van"),
    ],
)
async def test_changed_identifiers_and_negation_fail_validation(monkeypatch, text, result):
    translator = client()
    monkeypatch.setattr(translator, "_request", AsyncMock(return_value=result))
    assert await translator.translate(text, DUTCH) is None


async def test_invalid_queries_skip_ollama(monkeypatch):
    translator = client()
    request = AsyncMock()
    monkeypatch.setattr(translator, "_request", request)
    assert await translator.translate("x" * 513, DUTCH) is None
    assert await translator.translate("rode auto <keep0>", DUTCH) is None
    request.assert_not_awaited()


async def test_lru_cache_evicts_least_recent_and_can_be_disabled(monkeypatch):
    translator = client(cache_size=2)
    request = AsyncMock(side_effect=["red car", "white van", "black cat", "white van"])
    monkeypatch.setattr(translator, "_request", request)
    assert await translator.translate("rode auto", DUTCH) == "red car"
    assert await translator.translate("witte bestelbus", DUTCH) == "white van"
    assert await translator.translate("rode auto", DUTCH) == "red car"
    assert await translator.translate("zwarte kat", DUTCH) == "black cat"
    assert await translator.translate("witte bestelbus", DUTCH) == "white van"
    assert [call.args[0] for call in request.await_args_list] == [
        "rode auto",
        "witte bestelbus",
        "zwarte kat",
        "witte bestelbus",
    ]

    translator = client(cache_size=0)
    request = AsyncMock(return_value="red car")
    monkeypatch.setattr(translator, "_request", request)
    await translator.translate("rode auto", DUTCH)
    await translator.translate("rode auto", DUTCH)
    assert request.await_count == 2


async def test_concurrent_requests_share_translation_even_if_one_caller_is_cancelled(monkeypatch):
    translator = client()
    started = asyncio.Event()
    release = asyncio.Event()

    async def request(text, language):
        started.set()
        await release.wait()
        return "white <keep0>"

    mocked = AsyncMock(side_effect=request)
    monkeypatch.setattr(translator, "_request", mocked)
    abandoned = asyncio.create_task(translator.translate("witte Tesla", DUTCH))
    await started.wait()
    waiting = asyncio.create_task(translator.translate("witte Volvo", DUTCH))
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    release.set()
    assert await waiting == "white Volvo"
    assert await translator.translate("witte Tesla", DUTCH) == "white Tesla"
    mocked.assert_awaited_once()


async def test_parallel_translation_requests_are_bounded_and_cancelled_on_close(monkeypatch):
    translator = client()
    all_started = asyncio.Event()
    started = 0

    async def request(text, language):
        nonlocal started
        started += 1
        if started == 4:
            all_started.set()
        await asyncio.Future()

    monkeypatch.setattr(translator, "_request", request)
    tasks = [
        asyncio.create_task(translator.translate(query, DUTCH))
        for query in ("rode auto", "witte bestelbus", "zwarte kat", "bruine hond")
    ]
    await asyncio.wait_for(all_started.wait(), timeout=1)
    assert await translator.translate("groene fiets", DUTCH) is None
    await translator.close()
    assert all(
        isinstance(result, asyncio.CancelledError)
        for result in await asyncio.gather(*tasks, return_exceptions=True)
    )


async def test_timeout_does_not_cache_failure_and_leaves_event_loop_free(monkeypatch):
    translator = client(timeout_seconds=0.01)

    async def stall(text, language):
        await asyncio.Event().wait()

    request = AsyncMock(side_effect=stall)
    monkeypatch.setattr(translator, "_request", request)
    assert await translator.translate("rode auto", DUTCH) is None
    request.side_effect = None
    request.return_value = "red car"
    assert await translator.translate("rode auto", DUTCH) == "red car"
    assert request.await_count == 2


def ollama_service(*, fallback=True):
    config = Config()
    config.search.language = "nl"
    config.search.translation.enabled = True
    config.search.translation.backend = "ollama"
    config.search.translation.fallback_to_original = fallback
    embedder = SimpleNamespace(
        embed_text=AsyncMock(return_value=[0.1] * 768), model_name="clip-ViT-L-14", dimensions=768
    )
    svc = SearchService(
        config,
        SimpleNamespace(timezone="Europe/Amsterdam"),
        embedder,
        RamTagVocabulary(),
        client_ssl_context=None,
        search_fingerprint=None,
        media_fingerprint="",
    )
    return svc, embedder


async def test_concurrent_nl_parse_requests_translate_only_the_visual_query(monkeypatch):
    svc, embedder = ollama_service()
    translator = svc._translator
    assert translator is not None
    remote = AsyncMock(return_value="red car")
    monkeypatch.setattr(translator, "_request", remote)
    requests = [
        make_request("NL_PARSE", {"querySentence": query})
        for query in ("rode auto gisteren", "rode auto vorige week")
    ]
    replies = await asyncio.gather(*(svc.handle_frame(wire) for _, wire in requests))
    results = [decode_message(reply) for reply in replies]
    assert [reply.header["id"] for reply in results] == [req_id for req_id, _ in requests]
    assert all(reply.header["errorCode"] == 0 for reply in results)
    assert [reply.body["timeTag"] for reply in results] == ["yesterday", "last_week"]
    assert all(reply.body["objectTypes"] == ["vehicle"] for reply in results)
    remote.assert_awaited_once_with("rode auto", "Dutch")
    assert [call.args for call in embedder.embed_text.await_args_list] == [
        ("red car",),
        ("red car",),
    ]
    await svc.stop()


@pytest.mark.parametrize("fallback", [True, False])
async def test_unavailable_ollama_uses_configured_wire_fallback(monkeypatch, fallback):
    svc, embedder = ollama_service(fallback=fallback)
    translator = svc._translator
    assert translator is not None
    remote = AsyncMock(side_effect=aiohttp.ClientConnectionError("test refused connection"))
    monkeypatch.setattr(translator, "_request", remote)
    req_id, request = make_request("NL_PARSE", {"querySentence": "rode auto gisteren"})
    reply = decode_message(await svc.handle_frame(request))
    assert reply.header["id"] == req_id
    remote.assert_awaited_once_with("rode auto", "Dutch")
    if fallback:
        assert reply.header["errorCode"] == 0
        assert {"startTime", "endTime", "timeTag"} <= reply.body.keys()
        embedder.embed_text.assert_awaited_once_with("rode auto")
    else:
        assert reply.header["errorCode"] == 5
        assert reply.body == {}
        embedder.embed_text.assert_not_awaited()
    await svc.stop()


@pytest.mark.parametrize(
    ("yaml_value", "field"),
    [
        ("fallback_to_original: 'false'", "fallback_to_original"),
        ("timeout_seconds: 0", "timeout_seconds"),
        ("timeout_seconds: .inf", "timeout_seconds"),
        ("timeout_seconds: true", "timeout_seconds"),
        ("cache_size: -1", "cache_size"),
        ("cache_size: 4097", "cache_size"),
        ("cache_size: 4.5", "cache_size"),
        ("ollama: 1", "ollama"),
        ("ollama: {base_url: 'ws://localhost'}", "ollama.base_url"),
        ("ollama: {base_url: 'http://user:pass@localhost'}", "ollama.base_url"),
        ("ollama: {base_url: 'http://localhost:90000'}", "ollama.base_url"),
        ("ollama: {model: ['test']}", "ollama.model"),
        ("ollama: {model: 'two words'}", "ollama.model"),
    ],
)
def test_invalid_ollama_config(tmp_path, yaml_value, field):
    config = tmp_path / "config.yaml"
    config.write_text(f"search:\n  translation:\n    {yaml_value}\n")
    with pytest.raises(ValueError, match=field):
        load_config(config)


def test_ollama_config_env_override_and_reuse(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(
        "vision:\n  base_url: http://192.0.2.10:11434/api\n  model: vision-test\n"
        "search:\n  language: nl\n  translation:\n    enabled: true\n    backend: ollama\n"
    )
    assert load_config(config).search_ollama_settings() == (
        "http://192.0.2.10:11434/api",
        "vision-test",
    )

    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_FALLBACK_TO_ORIGINAL", "false")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_TIMEOUT_SECONDS", "1.5")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_CACHE_SIZE", "16")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_OLLAMA_BASE_URL", "https://192.0.2.11")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_OLLAMA_MODEL", "translation-test:latest")
    cfg = load_config(config)
    assert not cfg.search.translation.fallback_to_original
    assert cfg.search.translation.timeout_seconds == 1.5
    assert cfg.search.translation.cache_size == 16
    assert cfg.search_ollama_settings() == ("https://192.0.2.11", "translation-test:latest")


def test_ollama_model_required_only_when_backend_is_used(tmp_path):
    config = tmp_path / "config.yaml"
    settings = (
        "vision:\n  provider: disabled\n"
        "search:\n  language: {language}\n  translation:\n    enabled: true\n    backend: ollama\n"
    )
    config.write_text(settings.format(language="en"))
    assert not load_config(config).search.uses_ollama
    config.write_text(settings.format(language="nl"))
    with pytest.raises(ValueError, match="ollama.model"):
        load_config(config)
    config.write_text(settings.format(language="nl") + "    ollama: {model: translation-test}\n")
    assert load_config(config).search_ollama_settings() == (
        "http://127.0.0.1:11434",
        "translation-test",
    )


@pytest.mark.parametrize(
    ("source", "contradictory", "valid"),
    [
        ("persoon die niets draagt", "person carrying something", "person carrying nothing"),
        ("persoon zonder rugzak", "person carrying a backpack", "person without a backpack"),
        ("auto zonder aanhanger", "car towing a trailer", "car without a trailer"),
        ("man die geen jas draagt", "man in a jacket", "man not wearing a jacket"),
        ("niemand bij de voordeur", "someone at the front door", "nobody at the front door"),
        ("nooit een auto", "a car", "never a car"),
        ("nergens een pakket", "a package somewhere", "no package anywhere"),
        ("persoon rent niet", "person running", "person not running"),
    ],
)
async def test_review_source_negation_is_validated_and_rejections_are_not_cached(
    monkeypatch, source, contradictory, valid
):
    translator = client()
    request = AsyncMock(side_effect=[contradictory, valid])
    monkeypatch.setattr(translator, "_request", request)
    assert await translator.translate(source, DUTCH) is None
    assert await translator.translate(source, DUTCH) == valid
    assert await translator.translate(source, DUTCH) == valid
    assert request.await_count == 2


@pytest.mark.parametrize(
    ("query", "masked", "model_output", "expected"),
    [
        (
            "persoon bij Rode Kruis",
            "persoon bij <keep0>",
            "person near <keep0>",
            "person near Rode Kruis",
        ),
        (
            'persoon bij "Rode Kruis"',
            "persoon bij <keep0>",
            "person near <keep0>",
            'person near "Rode Kruis"',
        ),
        (
            "Rode auto bij New Groene Poort",
            "Rode auto bij <keep0>",
            "red car near <keep0>",
            "red car near New Groene Poort",
        ),
        (
            "witte Tesla AB-123-C",
            "witte <keep0> <keep1>",
            "white <keep0> <keep1>",
            "white Tesla AB-123-C",
        ),
    ],
)
async def test_review_masks_full_proper_names(monkeypatch, query, masked, model_output, expected):
    translator = client()
    request = AsyncMock(return_value=model_output)
    monkeypatch.setattr(translator, "_request", request)
    assert await translator.translate(query, DUTCH) == expected
    request.assert_awaited_once_with(masked, "Dutch")


@pytest.mark.parametrize("provider", ["ollama", "OLLAMA", "oLLaMa", " OLLAMA "])
def test_review_ollama_provider_spellings_reuse_vision(tmp_path, monkeypatch, provider):
    path = tmp_path / "config.yaml"
    path.write_text(
        "vision:\n  provider: ollama\n  base_url: http://192.0.2.10:11434/api\n  model: vision-test\n"
        "search:\n  language: nl\n  translation:\n    enabled: true\n    backend: ollama\n"
    )
    monkeypatch.setenv("KEYSTONE_VISION_PROVIDER", provider)
    config = load_config(path)
    assert config.vision.provider == "ollama"
    assert config.search_ollama_settings() == ("http://192.0.2.10:11434/api", "vision-test")


@pytest.mark.parametrize("provider", ["disabled", "OpenAI-Compatible"])
def test_review_non_ollama_vision_does_not_supply_translation_settings(
    tmp_path, monkeypatch, provider
):
    path = tmp_path / "config.yaml"
    path.write_text(
        f"vision:\n  provider: {provider}\n  base_url: https://192.0.2.23/v1\n  model: vision-test\n"
        "search:\n  language: nl\n  translation:\n    enabled: true\n    backend: ollama\n"
    )
    with pytest.raises(ValueError, match="ollama.model"):
        load_config(path)
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_OLLAMA_MODEL", "translation-test")
    assert load_config(path).search_ollama_settings() == (
        "http://127.0.0.1:11434",
        "translation-test",
    )
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_OLLAMA_BASE_URL", "http://192.0.2.10:11434")
    assert load_config(path).search_ollama_settings() == (
        "http://192.0.2.10:11434",
        "translation-test",
    )


class SearchSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.closed = False
        self.close_read = asyncio.Event()

    def send_request(self, action, body):
        req_id, wire = make_request(action, body)
        self.incoming.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=wire))
        return req_id

    def disconnect(self):
        self.closed = True
        self.incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        frame = await self.incoming.get()
        if frame is None:
            self.close_read.set()
            raise StopAsyncIteration
        return frame

    async def send_bytes(self, wire):
        await self.outgoing.put(decode_message(wire))


def attach_search_socket(svc):
    socket = SearchSocket()
    svc.store.mac = "020000000001"
    svc._session = MagicMock(closed=False, close=AsyncMock())
    svc._session.ws_connect.return_value.__aenter__.return_value = socket
    svc._task = asyncio.create_task(svc._connect_once())
    return socket


async def test_review_websocket_slow_translation_does_not_block_other_requests(monkeypatch):
    svc, embedder = ollama_service()
    svc.search_config.language = "auto"
    svc.config.controller.host = "192.0.2.10"
    image = b"test-frame"
    embedder.embed_image_crops = AsyncMock(return_value=[[0.1] * 768])
    media = MagicMock(status=200)
    media.content.readexactly = AsyncMock(side_effect=asyncio.IncompleteReadError(image, 20))
    svc._media_session = MagicMock(closed=False, close=AsyncMock())
    svc._media_session.get.return_value.__aenter__.return_value = media
    started = asyncio.Event()

    async def hang(text, language):
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(svc._translator, "_request", hang)
    socket = attach_search_socket(svc)
    try:
        slow_id = socket.send_request("NL_PARSE", {"querySentence": "rode auto"})
        await asyncio.wait_for(started.wait(), 1)
        image_id = socket.send_request(
            "IMAGE_SEARCH", {"imgUri": "https://192.0.2.10:7444/internal/files/test"}
        )
        english_id = socket.send_request("NL_PARSE", {"querySentence": "red car"})
        replies = [await asyncio.wait_for(socket.outgoing.get(), 1) for _ in range(3)]
        assert [response.header["id"] for response in replies] == [slow_id, image_id, english_id]
        assert all(response.header["errorCode"] == 0 for response in replies)
        assert replies[1].body["imgEmbed"]
        embedder.embed_image_crops.assert_awaited_once_with(image, [(0.0, 0.0, 1.0, 1.0)])
    finally:
        await svc.stop()


@pytest.mark.parametrize("disconnect", [True, False])
async def test_review_websocket_cleans_up_pending_translation(monkeypatch, disconnect):
    svc, _ = ollama_service()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang(text, language):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    monkeypatch.setattr(svc._translator, "_request", hang)
    socket = attach_search_socket(svc)
    try:
        socket.send_request("NL_PARSE", {"querySentence": "rode auto"})
        await asyncio.wait_for(started.wait(), 1)
        if disconnect:
            socket.disconnect()
            await asyncio.wait_for(asyncio.shield(svc._task), 1)
        else:
            await asyncio.wait_for(svc.stop(), 1)
        assert cancelled.is_set()
        assert not svc._translator._in_flight
        assert not svc.connected
        assert socket.outgoing.empty()
    finally:
        await svc.stop()


async def test_review_english_visual_query_with_dutch_time_skips_ollama(monkeypatch):
    svc, embedder = ollama_service()
    svc.search_config.language = "auto"
    request = AsyncMock()
    monkeypatch.setattr(svc._translator, "_request", request)
    result = await svc._handle_nl_parse(
        {"querySentence": "person who rode past the house gisteren"}
    )
    assert result["timeTag"] == "yesterday"
    request.assert_not_awaited()
    embedder.embed_text.assert_awaited_once_with("person who rode past the house")


async def test_review_websocket_backpressures_pending_requests(monkeypatch):
    svc, _ = ollama_service()
    capacity_used = asyncio.Event()
    release = asyncio.Event()
    started = 0

    async def stalled_frame(wire, **kwargs):
        nonlocal started
        started += 1
        if started == 4:
            capacity_used.set()
        await release.wait()
        return await handle_frame(wire, **kwargs)

    handle_frame = svc.handle_frame
    monkeypatch.setattr(svc, "handle_frame", stalled_frame)
    svc.search_config.language = "en"
    socket = attach_search_socket(svc)
    try:
        ids = [socket.send_request("NL_PARSE", {"querySentence": "red car"}) for _ in range(12)]
        await asyncio.wait_for(capacity_used.wait(), 1)
        assert started == 4
        release.set()
        replies = [await asyncio.wait_for(socket.outgoing.get(), 1) for _ in ids]
        assert [response.header["id"] for response in replies] == ids
    finally:
        release.set()
        await svc.stop()


async def test_review_websocket_drains_running_inference_before_reconnecting(monkeypatch):
    svc, embedder = ollama_service()
    svc.search_config.language = "en"
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def embed(visual):
        started.set()
        await release.wait()
        finished.set()
        return [0.1] * 768

    embedder.embed_text.side_effect = embed
    socket = attach_search_socket(svc)
    try:
        socket.send_request("NL_PARSE", {"querySentence": "red car"})
        await asyncio.wait_for(started.wait(), 1)
        socket.disconnect()
        await asyncio.wait_for(socket.close_read.wait(), 1)
        assert not svc._task.done()
        assert not finished.is_set()
        release.set()
        await asyncio.wait_for(asyncio.shield(svc._task), 1)
        assert finished.is_set()
        assert not svc.connected
        assert socket.outgoing.empty()

        new_socket = attach_search_socket(svc)
        request_id = new_socket.send_request("NL_PARSE", {"querySentence": "blue car"})
        assert (await asyncio.wait_for(new_socket.outgoing.get(), 1)).header["id"] == request_id
    finally:
        release.set()
        await svc.stop()


def test_review_explicit_yaml_translation_settings_take_precedence(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "vision:\n  provider: OLLAMA\n  base_url: http://192.0.2.10:11434\n  model: vision-test\n"
        "search:\n  language: nl\n  translation:\n    enabled: true\n    backend: ollama\n"
        "    ollama:\n      base_url: http://192.0.2.11:11434\n      model: translation-test\n"
    )
    assert load_config(path).search_ollama_settings() == (
        "http://192.0.2.11:11434",
        "translation-test",
    )


async def test_final_review_niks_translation_is_rejected_and_never_cached(monkeypatch):
    translator = client()
    request = AsyncMock(side_effect=["person carrying a bag", "person not carrying anything"])
    monkeypatch.setattr(translator, "_request", request)
    query = "persoon die niks draagt"
    assert await translator.translate(query, DUTCH) is None
    assert await translator.translate(query, DUTCH) == "person not carrying anything"
    assert await translator.translate(query, DUTCH) == "person not carrying anything"
    assert request.await_count == 2


@pytest.mark.parametrize("fallback", [True, False])
async def test_final_review_healthy_translation_runs_behind_an_image(monkeypatch, fallback):
    svc, embedder = ollama_service(fallback=fallback)
    image_started = asyncio.Event()
    release_image = asyncio.Event()
    all_translations_started = asyncio.Event()
    translations = []

    async def hold_image(body):
        image_started.set()
        await release_image.wait()
        return {"imgEmbed": [0.1] * 768}

    async def translate(text, language):
        translations.append(text)
        if len(translations) == 3:
            all_translations_started.set()
        return {"rode auto": "red car", "witte bestelbus": "white van", "zwarte kat": "black cat"}[
            text
        ]

    monkeypatch.setattr(svc, "_handle_image_search", hold_image)
    monkeypatch.setattr(svc._translator, "_request", translate)
    socket = attach_search_socket(svc)
    try:
        ids = [socket.send_request("IMAGE_SEARCH", {})]
        await asyncio.wait_for(image_started.wait(), 1)
        ids.extend(
            socket.send_request("NL_PARSE", {"querySentence": query})
            for query in ("rode auto", "witte bestelbus", "zwarte kat")
        )
        await asyncio.wait_for(all_translations_started.wait(), 1)
        assert socket.outgoing.empty()
        release_image.set()
        responses = [await asyncio.wait_for(socket.outgoing.get(), 1) for _ in ids]
        assert [response.header["id"] for response in responses] == ids
        assert all(response.header["errorCode"] == 0 for response in responses)
        assert [call.args[0] for call in embedder.embed_text.await_args_list] == [
            "red car",
            "white van",
            "black cat",
        ]
    finally:
        release_image.set()
        await svc.stop()


async def test_final_review_stop_during_send_reset(monkeypatch):
    svc, _ = ollama_service()
    socket = SearchSocket()
    svc.store.mac = "020000000001"
    svc.store.adopted = True
    svc.search_fingerprint = "ab" * 32
    session = MagicMock(closed=False, close=AsyncMock())
    session.ws_connect.return_value.__aenter__.return_value = socket
    svc._session = session
    sending = asyncio.Event()
    fault = asyncio.Event()

    async def fail_send(wire):
        sending.set()
        await fault.wait()
        raise ConnectionResetError("test transport reset")

    monkeypatch.setattr(socket, "send_bytes", fail_send)
    svc._task = asyncio.create_task(svc._run_loop())
    socket.send_request("NL_PARSE", {"querySentence": "red car"})
    await asyncio.wait_for(sending.wait(), 1)
    fault.set()
    stopping = asyncio.create_task(svc.stop())
    try:
        await asyncio.wait_for(asyncio.shield(stopping), 1)
        session.ws_connect.assert_called_once()
        session.close.assert_awaited_once()
        assert not svc.connected
        assert svc._task is None
    finally:
        if not stopping.done():
            svc._task.cancel()
            await stopping


async def test_final_review_stop_cancels_ollama_embedding_request():
    cfg = Config()
    cfg.embeddings.backend = "ollama"
    cfg.search.language = "en"
    embedder = OllamaTextEmbedder(cfg.embeddings)
    svc = SearchService(
        cfg,
        SimpleNamespace(timezone="Europe/Amsterdam"),
        embedder,
        RamTagVocabulary(),
        client_ssl_context=None,
        search_fingerprint=None,
        media_fingerprint="",
    )
    started = asyncio.Event()
    released = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocking_body():
        started.set()
        try:
            await released.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return {"embeddings": [[0.1] * 768]}

    response = MagicMock(status=200, json=AsyncMock(side_effect=blocking_body))
    session = MagicMock(closed=False, close=AsyncMock())
    session.post.return_value.__aenter__.return_value = response
    embedder._session = session
    socket = attach_search_socket(svc)
    socket.send_request("NL_PARSE", {"querySentence": "red car"})
    await asyncio.wait_for(started.wait(), 1)
    stopping = asyncio.create_task(svc.stop())
    try:
        await asyncio.wait_for(asyncio.shield(stopping), 1)
        assert cancelled.is_set()
        session.post.return_value.__aexit__.assert_awaited_once()
        assert socket.outgoing.empty()
    finally:
        released.set()
        await stopping
        await embedder.close()
    session.close.assert_awaited_once()


async def test_final_review_healthy_translation_finishes_when_it_precedes_image(monkeypatch):
    svc, embedder = ollama_service(fallback=False)
    started = asyncio.Event()
    release = asyncio.Event()
    image_started = asyncio.Event()

    async def translate(text, language):
        started.set()
        await release.wait()
        return "red car"

    async def image(body):
        image_started.set()
        return {"imgEmbed": [0.1] * 768}

    monkeypatch.setattr(svc._translator, "_request", translate)
    monkeypatch.setattr(svc, "_handle_image_search", image)
    socket = attach_search_socket(svc)
    try:
        text_id = socket.send_request("NL_PARSE", {"querySentence": "rode auto"})
        await asyncio.wait_for(started.wait(), 1)
        image_id = socket.send_request("IMAGE_SEARCH", {})
        await asyncio.wait_for(image_started.wait(), 1)
        assert socket.outgoing.empty()
        release.set()
        replies = [await asyncio.wait_for(socket.outgoing.get(), 1) for _ in range(2)]
        assert [response.header["id"] for response in replies] == [text_id, image_id]
        assert all(response.header["errorCode"] == 0 for response in replies)
        embedder.embed_text.assert_awaited_once_with("red car")
    finally:
        release.set()
        await svc.stop()


async def test_final_review_busy_search_translation_can_complete_and_cache(monkeypatch):
    translator = client()
    following_reply = asyncio.Event()
    started = asyncio.Event()
    release = asyncio.Event()

    async def translate(text, language):
        started.set()
        await release.wait()
        return "red car"

    request = AsyncMock(side_effect=translate)
    monkeypatch.setattr(translator, "_request", request)
    first = asyncio.create_task(
        translator.translate("rode auto", DUTCH, waiting_reply=following_reply)
    )
    try:
        await asyncio.wait_for(started.wait(), 1)
        following_reply.set()
        assert await asyncio.wait_for(asyncio.shield(first), 1) is None
        release.set()
        assert await translator.translate("rode auto", DUTCH) == "red car"
        assert await translator.translate("rode auto", DUTCH) == "red car"
        request.assert_awaited_once()
    finally:
        await translator.close()


async def test_final_review_reconnect_and_intentional_restart(monkeypatch):
    svc, _ = ollama_service()
    svc.search_config.language = "en"
    svc.store.mac = "020000000001"
    svc.store.adopted = True
    svc.search_fingerprint = "ab" * 32
    first, reconnected, restarted = (SearchSocket() for _ in range(3))

    async def reset(wire):
        raise ConnectionResetError("test transport reset")

    monkeypatch.setattr(first, "send_bytes", reset)
    mock_connector = MagicMock()
    monkeypatch.setattr("keystone.search.PinnedTCPConnector", mock_connector)
    session = MagicMock(closed=False, close=AsyncMock())
    replacement = MagicMock(closed=False, close=AsyncMock())
    media_session = MagicMock(closed=False, close=AsyncMock())
    new_media_session = MagicMock(closed=False, close=AsyncMock())
    session.ws_connect.side_effect = [
        MagicMock(**{"__aenter__.return_value": first}),
        MagicMock(**{"__aenter__.return_value": reconnected}),
    ]
    replacement.ws_connect.return_value.__aenter__.return_value = restarted
    monkeypatch.setattr(
        "keystone.search.aiohttp.ClientSession",
        MagicMock(side_effect=[session, media_session, replacement, new_media_session]),
    )
    await svc.start()
    try:
        first.send_request("NL_PARSE", {"querySentence": "red car"})
        req_id = reconnected.send_request("NL_PARSE", {"querySentence": "red car"})
        assert (await asyncio.wait_for(reconnected.outgoing.get(), 6)).header["id"] == req_id
        assert session.ws_connect.call_count == 2
        await svc.stop()
        session.close.assert_awaited_once()
        media_session.close.assert_awaited_once()

        await svc.start()
        req_id = restarted.send_request("NL_PARSE", {"querySentence": "red car"})
        assert (await asyncio.wait_for(restarted.outgoing.get(), 1)).header["id"] == req_id
    finally:
        await svc.stop()
    replacement.close.assert_awaited_once()
    new_media_session.close.assert_awaited_once()


@pytest.mark.parametrize(
    ("query", "english"),
    [
        ("Vuilniswagen in de straat", "Garbage truck in the street"),
        ("Bakfiets op de oprit", "Cargo bike in the driveway"),
        ("Eekhoorn in de tuin", "Squirrel in the garden"),
        ("Koerier bij de deur", "Courier near the door"),
        ("Waar is de pakketbezorger", "Where is the delivery person"),
    ],
)
async def test_review_ollama_translates_ordinary_title_case_words(monkeypatch, query, english):
    translator = client()
    request = AsyncMock(return_value=english)
    monkeypatch.setattr(translator, "_request", request)
    assert await translator.translate(query, DUTCH) == english
    request.assert_awaited_once_with(query, "Dutch")


async def test_review_ollama_preserves_case_sensitive_identifiers_and_names(monkeypatch):
    translator = client()
    request = AsyncMock(return_value='Cargo bike by <keep0> <keep1> <keep2> <keep3> <keep4> <keep5>')
    monkeypatch.setattr(translator, "_request", request)
    query = 'Bakfiets bij DHL eBike AX21 "De Schuur" blauwe raket Witte van Dijk'
    assert await translator.translate(query, DUTCH, ("blauwe raket",)) == (
        'Cargo bike by DHL eBike AX21 "De Schuur" blauwe raket Witte van Dijk'
    )
    request.assert_awaited_once_with(
        'Bakfiets bij <keep0> <keep1> <keep2> <keep3> <keep4> <keep5>', "Dutch"
    )
