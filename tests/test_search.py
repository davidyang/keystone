import asyncio
import logging
from datetime import datetime
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from keystone.app import KeystoneRuntime
from keystone.config import Config
from keystone.ram_tags import (
    _CANONICAL_NORMALIZATIONS,
    _DOMAIN_SEARCH_EXPANSIONS,
    RamTagVocabulary,
)
from keystone.search import SearchService, parse_time_window
from keystone.semantic_search import SemanticTagIndex, extract_query_chunks
from keystone.ucp4 import decode_message, make_request

TZ = ZoneInfo("America/Los_Angeles")


def ms(local: str) -> int:
    return int(datetime.fromisoformat(local).replace(tzinfo=TZ).timestamp() * 1000)


NOW = ms("2026-12-02 18:00")
NOW_3PM = ms("2026-12-02 15:00")


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("past 25 minutes", "12-02 17:35", "12-02 18:00"),
        ("last 48 hours", "11-30 18:00", "12-02 18:00"),
        ("in the past 3 days", "11-29 18:00", "12-02 18:00"),
        ("this week", "11-30 00:00", "12-02 18:00"),
        ("last week", "11-23 00:00", "11-30 00:00"),
        ("over the weekend", "11-28 00:00", "11-30 00:00"),
        ("this past weekend", "11-28 00:00", "11-30 00:00"),
        ("monday", "11-30 00:00", "12-01 00:00"),
        ("last tuesday", "12-01 00:00", "12-02 00:00"),
        ("on wednesday afternoon", "12-02 12:00", "12-02 18:00"),
        ("friday night", "11-27 18:00", "11-28 00:00"),
        ("yesterday at 3pm", "12-01 14:55", "12-01 15:05"),
        ("around 10:30am today", "12-02 10:00", "12-02 11:00"),
        ("tuesday between 2pm and 5pm", "12-01 14:00", "12-01 17:00"),
        ("between 2 and 5pm", "12-02 14:00", "12-02 17:00"),
        ("between 11 and 2pm", "12-02 11:00", "12-02 14:00"),
        ("between 12 and 2pm", "12-02 12:00", "12-02 14:00"),
        ("from 8am to 11am on Dec 1", "12-01 08:00", "12-01 11:00"),
        ("12/1 after 8pm", "12-01 20:00", "12-02 00:00"),
        ("before 9am on December 2", "12-02 00:00", "12-02 09:00"),
        ("before noon", "12-02 00:00", "12-02 12:00"),
        ("at 14:30", "12-02 14:25", "12-02 14:35"),
        ("yesterday from 11pm to 2am", "12-01 23:00", "12-02 02:00"),
        ("two days ago", "11-30 00:00", "12-01 00:00"),
        ("3 days ago", "11-29 00:00", "11-30 00:00"),
        ("after midnight two days ago", "11-30 00:00", "12-01 00:00"),
        ("in November", "11-01 00:00", "12-01 00:00"),
        ("on 2026-11-28", "11-28 00:00", "11-29 00:00"),
        ("Monday through Wednesday", "11-30 00:00", "12-02 18:00"),
        ("a couple hours ago", "12-02 15:30", "12-02 16:30"),
        ("half an hour ago", "12-02 17:20", "12-02 17:40"),
        ("from 2-5pm", "12-02 14:00", "12-02 17:00"),
        ("between 10:30-11:30 am", "12-02 10:30", "12-02 11:30"),
        ("between 2:30-5:30 pm", "12-02 14:30", "12-02 17:30"),
        ("between 11:30 and 2pm", "12-02 11:30", "12-02 14:00"),
        ("between 0:30 and 2pm", "12-02 00:30", "12-02 14:00"),
        ("on 1st of December", "12-01 00:00", "12-02 00:00"),
        ("during Nov 28", "11-28 00:00", "11-29 00:00"),
        ("on Sept. 5, 2026", "09-05 00:00", "09-06 00:00"),
        ("on 28/11/2026", "11-28 00:00", "11-29 00:00"),
        ("on 28/11", "11-28 00:00", "11-29 00:00"),
        ("at 02:15:39 yesterday", "12-01 02:10", "12-01 02:20"),
        ("yesterday from 11-2am", "12-01 23:00", "12-02 02:00"),
        ("half a day ago", "12-02 05:30", "12-02 06:30"),
    ],
)
def test_visual_and_local_window(phrase, start, end):
    result = parse_time_window(f"Show me all events of deer {phrase}", NOW, TZ.key)
    assert result["visualQuery"] == "deer"
    assert (result["startTime"], result["endTime"]) == (ms("2026-" + start), ms("2026-" + end))


def test_since_rolls_back_when_clock_is_later_than_now():
    # At 15:00, "since 6pm" means since 18:00 yesterday, not 3 hours in the future.
    result = parse_time_window("bird of prey near chicken coop since 6pm", NOW_3PM, TZ.key)
    assert result["visualQuery"] == "bird of prey near chicken coop"
    assert (result["startTime"], result["endTime"]) == (
        ms("2026-12-01 18:00"),
        ms("2026-12-02 15:00"),
    )


def test_protected_visual_compounds_not_eaten_as_time():
    r1 = parse_time_window("night vision deer", NOW, TZ.key)
    assert r1 == {"visualQuery": "night vision deer"}

    r2 = parse_time_window("person in evening dress", NOW, TZ.key)
    assert r2 == {"visualQuery": "person in evening dress"}

    # Protected compound stays intact even when an actual date filter is also present.
    r3 = parse_time_window("night vision deer yesterday", NOW, TZ.key)
    assert r3["visualQuery"] == "night vision deer"
    assert (r3["startTime"], r3["endTime"]) == (ms("2026-12-01 00:00"), ms("2026-12-02 00:00"))

    # Unconsumed hyphenated tokens keep their original surface form verbatim.
    r4 = parse_time_window("person in t-shirt 2-5pm", NOW, TZ.key)
    assert r4 == {"visualQuery": "person in t-shirt 2-5pm"}

    # Leap day without explicit year rolls back to the most recent leap year.
    r5 = parse_time_window("deer on Feb 29", NOW, TZ.key)
    assert r5["visualQuery"] == "deer"
    assert (r5["startTime"], r5["endTime"]) == (
        ms("2024-02-29 00:00"),
        ms("2024-03-01 00:00"),
    )

    # Month shifts clamp day-of-month cleanly (e.g., March 31 - 1 month -> Feb 28).
    mar31 = ms("2026-03-31 12:00")
    r6 = parse_time_window("deer last month", mar31, TZ.key)
    assert r6["visualQuery"] == "deer"
    assert (r6["startTime"], r6["endTime"]) == (ms("2026-02-28 12:00"), mar31)

    # Possessive day/span names keep their time bounds and leave non-temporal possessives intact.
    r7 = parse_time_window("yesterday's deliveries", NOW, TZ.key)
    assert r7["visualQuery"] == "deliveries"
    assert (r7["startTime"], r7["endTime"]) == (ms("2026-12-01 00:00"), ms("2026-12-02 00:00"))

    r8 = parse_time_window("last night\u2019s delivery van", NOW, TZ.key)
    assert r8["visualQuery"] == "delivery van"
    assert r8["timeTag"] == "last_night"

    r9 = parse_time_window("person in May's yard", NOW, TZ.key)
    assert r9 == {"visualQuery": "person in May's yard"}

    # Clause punctuation stops compound-noun protection from joining across clauses.
    r10 = parse_time_window("person last night, lights off", NOW, TZ.key)
    assert r10["timeTag"] == "last_night"
    assert r10["visualQuery"] == "person lights off"


def test_dst_day_and_elapsed_duration():
    now = ms("2026-03-09 00:00")
    for phrase, hours in [("yesterday", 23), ("last 1 day", 24)]:
        window = parse_time_window(phrase, now, TZ.key)
        assert window["endTime"] - window["startTime"] == hours * 3600000


def test_all_ram_tag_normalizations_and_expansions_exist_in_vocab():
    vocab = RamTagVocabulary()
    dead: list[tuple[str, str]] = []
    for table in (_CANONICAL_NORMALIZATIONS, _DOMAIN_SEARCH_EXPANSIONS):
        for src, targets in table.items():
            for tgt in targets:
                if tgt not in vocab.tags:
                    dead.append((src, tgt))
    assert not dead, f"Dead ramTag targets not in ram_tags.txt: {dead}"


def test_longest_match_three_word_ram_tags():
    vocab = RamTagVocabulary()
    matches = vocab.match_exact_ngrams("person in black leather jacket")
    flat = {t for row in matches for t in row["tags"]}
    assert "black leather jacket" in flat
    assert "leather jacket" in flat
    assert "person" in flat


def test_extract_query_chunks():
    assert extract_query_chunks("bird of prey near chicken coop") == [
        "bird of prey",
        "chicken coop",
    ]
    assert extract_query_chunks("plumber walking up driveway") == ["plumber", "driveway"]
    assert extract_query_chunks("raccoon or hawk") == ["raccoon", "hawk"]
    assert extract_query_chunks("man getting out of red car") == ["man", "red car"]
    assert extract_query_chunks("person walking in front of the garage") == ["person", "garage"]
    assert extract_query_chunks("car parked next to a white fence") == ["car", "white fence"]
    assert extract_query_chunks("dog running out of the yard") == ["dog", "yard"]
    assert extract_query_chunks("person getting mail") == ["person getting mail"]
    assert extract_query_chunks("plumber and/or hawk") == ["plumber", "hawk"]
    assert extract_query_chunks('person "wearing a hat"') == ["person", "hat"]
    assert extract_query_chunks("raccoon (or hawk)") == ["raccoon", "hawk"]


async def test_nl_parse_wire_and_embedding_input():
    embed = SimpleNamespace(
        embed_text=AsyncMock(return_value=[0.25] * 768), model_name="clip", dimensions=768
    )
    svc = SearchService(
        SimpleNamespace(vehicles={"ABC": "Blueberry"}),
        SimpleNamespace(timezone=TZ.key),
        embed,
        RamTagVocabulary(),
        client_ssl_context=None,
        search_fingerprint=None,
        media_fingerprint="",
    )
    result = await svc._handle_nl_parse(
        {"querySentence": "Search for any Blueberry yesterday after 8pm"}
    )
    embed.embed_text.assert_awaited_once_with("Blueberry")
    assert result["objectTypes"] == ["vehicle"]
    assert {"matchedWord": "Blueberry", "tags": ["vehicle"]} in result["keyTags"]
    assert set(result) == {
        "keyTags",
        "txtEmbed",
        "model",
        "dim",
        "exact_match",
        "objectTypes",
        "startTime",
        "endTime",
        "timeTag",
    }
    result = await svc._handle_nl_parse({"querySentence": "find yesterday"})
    assert embed.embed_text.await_args.args == ("find yesterday",)
    assert not result["keyTags"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("USPS", {"truck", "van", "deliver", "box", "package"}),
        ("mail truck", {"truck", "van", "deliver", "box", "package"}),
        ("predators", {"coyote", "fox", "owl", "eagle", "raccoon", "wolf", "bear", "snake"}),
        ("rooster", {"chicken", "hen", "bird"}),
        ("ev", {"car", "vehicle"}),
        ("grey hoodie", {"gray", "sweatshirt"}),
    ],
)
def test_search_aliases(query, expected):
    vocab = RamTagVocabulary()
    tags = {t for row in vocab.match_query_tags(query) for t in row["tags"]}
    assert expected <= tags <= vocab.tags


class _SyntheticSemanticEmbedder:
    """Deterministic unit-norm 16-d embedder modeling realistic semantic clusters + anisotropy."""

    model_name = "clip-ViT-L-14"
    dimensions = 16
    quantization = "fp32"

    def __init__(self) -> None:
        self.batch_calls = 0
        # Shared positive offset simulates CLIP text-cone anisotropy (all vectors positively correlated).
        self._base = np.array([0.65] + [0.0] * 15, dtype=np.float32)
        self._axes: dict[str, int] = {
            "vehicle": 1,
            "truck": 1,
            "van": 1,
            "car": 1,
            "garbage": 1,
            "sedan": 1,
            "suv": 1,
            "tesla": 1,
            "person": 2,
            "plumber": 2,
            "worker": 2,
            "builder": 2,
            "hoodie": 2,
            "jacket": 2,
            "driver": 2,
            "carrier": 2,
            "animal": 3,
            "dog": 3,
            "retriever": 3,
            "bird": 3,
            "hawk": 3,
            "eagle": 3,
            "falcon": 3,
            "prey": 3,
            "deer": 3,
            "raccoon": 3,
            "package": 4,
            "box": 4,
            "cardboard": 4,
            "deliver": 4,
            "delivery": 4,
            "parcel": 4,
            "driveway": 5,
            "sidewalk": 5,
            "pavement": 5,
            "yard": 5,
            "fence": 5,
            "street": 5,
            "stroller": 6,
            "cart": 6,
            "wheelchair": 6,
            "dark": 7,
            "black": 7,
            "cartoon": 8,
        }

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        v = self._base.copy()
        # Give distinct phrases small deterministic orthogonal noise so std > 0.
        h = abs(hash(low))
        for tok in low.replace(",", " ").split():
            axis = self._axes.get(tok)
            if axis is not None:
                v[axis] += 0.9
        # Subtle deterministic jitter in unused dims 9..15.
        v[9 + (h % 7)] += 0.08
        if "a security camera photo of " in low:
            v[15] += 0.15
        v /= float(np.linalg.norm(v))
        return v.tolist()

    async def embed_text(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_texts_batch(self, texts, *, batch_size: int = 128) -> list[list[float]]:
        self.batch_calls += 1
        return [self._vec(t) for t in texts]


@pytest.mark.parametrize("cache_enabled", [True, False])
async def test_cold_semantic_index_builds_without_blocking_queries(
    tmp_path: Path, monkeypatch, caplog, cache_enabled: bool
):
    caplog.set_level(logging.INFO, logger="keystone.semantic_search")
    vocab = RamTagVocabulary(tags={"person", "dog", "jacket"})
    embedder = _SyntheticSemanticEmbedder()
    encode_batch = embedder.embed_texts_batch
    build_started = asyncio.Event()
    release_build = asyncio.Event()
    tag_batches = 0

    async def gated_encode(texts, *, batch_size):
        nonlocal tag_batches
        if set(texts) == vocab.tags:
            tag_batches += 1
            build_started.set()
            await release_build.wait()
        return await encode_batch(texts, batch_size=batch_size)

    monkeypatch.setattr(embedder, "embed_texts_batch", gated_encode)
    index = SemanticTagIndex(vocab, embedder, cache_dir=tmp_path if cache_enabled else None)
    try:
        first = await asyncio.wait_for(index.analyze_query("person"), timeout=2)
        await asyncio.wait_for(build_started.wait(), timeout=2)
        second = await asyncio.wait_for(index.analyze_query("person"), timeout=2)
        assert first.used_semantic_index is False
        assert first.key_tags == vocab.match_query_tags("person")
        assert second.used_semantic_index is False
        assert not index.ready
        assert not list(tmp_path.glob("*.npz"))
        assert sum("using lexical tag matching" in msg for msg in caplog.messages) == 1
    finally:
        release_build.set()

    async with asyncio.timeout(2):
        while not index.ready:
            await asyncio.sleep(0.005)
    assert len(list(tmp_path.glob("*.npz"))) == int(cache_enabled)
    assert (await index.analyze_query("person")).used_semantic_index is True
    assert tag_batches == 1


async def test_repeated_nl_parse_uses_ready_index_after_lexical_fallback(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="keystone.search")
    vocab = RamTagVocabulary(tags={"car", "red car"})
    embedder = _SyntheticSemanticEmbedder()
    encode = embedder.embed_texts_batch
    release_build = asyncio.Event()

    async def gated_encode(texts, *, batch_size):
        if set(texts) == vocab.tags:
            await release_build.wait()
        return await encode(texts, batch_size=batch_size)

    monkeypatch.setattr(embedder, "embed_texts_batch", gated_encode)
    svc = SearchService(
        Config(),
        SimpleNamespace(timezone=TZ.key),
        embedder,
        vocab,
        client_ssl_context=None,
        search_fingerprint=None,
        media_fingerprint="",
    )
    try:
        first_id, first = make_request("NL_PARSE", {"querySentence": "red car"})
        first_response = decode_message(await asyncio.wait_for(svc.handle_frame(first), timeout=2))
        assert first_response.header["id"] == first_id
        assert first_response.header["errorCode"] == 0
        assert not svc.semantic_index.ready

        release_build.set()
        async with asyncio.timeout(2):
            while not svc.semantic_index.ready:
                await asyncio.sleep(0.005)

        second_id, second = make_request("NL_PARSE", {"querySentence": "red car"})
        second_response = decode_message(await svc.handle_frame(second))
        assert second_response.header["id"] == second_id != first_id
        assert second_response.header["errorCode"] == 0
        assert svc.queries_served == 2
        logs = [message for message in caplog.messages if "NL_PARSE query=" in message]
        assert len(logs) == 2
        assert "semantic=False" in logs[0]
        assert "semantic=True" in logs[1]
    finally:
        release_build.set()
        await svc.stop()


async def test_background_semantic_build_retries_after_failure(tmp_path: Path, monkeypatch, caplog):
    vocab = RamTagVocabulary(tags={"person", "dog", "jacket"})
    embedder = _SyntheticSemanticEmbedder()
    encode_batch = embedder.embed_texts_batch
    tag_batches = 0

    async def fail_first_build(texts, *, batch_size):
        nonlocal tag_batches
        if set(texts) == vocab.tags:
            tag_batches += 1
            if tag_batches == 1:
                raise RuntimeError("tag encoding failed")
        return await encode_batch(texts, batch_size=batch_size)

    monkeypatch.setattr(embedder, "embed_texts_batch", fail_first_build)
    index = SemanticTagIndex(vocab, embedder, cache_dir=tmp_path)
    assert (await index.analyze_query("person")).used_semantic_index is False
    async with asyncio.timeout(2):
        while index.last_error is None:
            await asyncio.sleep(0.005)
    assert index.last_error == "RuntimeError: tag encoding failed"
    assert "Background semantic tag index build failed" in caplog.text
    assert not index.ready

    assert (await index.analyze_query("person")).used_semantic_index is False
    async with asyncio.timeout(2):
        while not index.ready:
            await asyncio.sleep(0.005)
    assert index.last_error is None
    assert tag_batches == 2
    assert (await index.analyze_query("person")).used_semantic_index is True


async def test_corrupt_semantic_cache_rebuilds_without_blocking_queries(tmp_path: Path):
    vocab = RamTagVocabulary(tags={"person", "dog", "jacket"})
    index = SemanticTagIndex(vocab, _SyntheticSemanticEmbedder(), cache_dir=tmp_path)
    cache_path = index._cache_path(sorted(vocab.tags))
    cache_path.write_bytes(b"not an npz")

    first = await asyncio.wait_for(index.analyze_query("person"), timeout=2)
    assert first.used_semantic_index is False
    async with asyncio.timeout(2):
        while not index.ready:
            await asyncio.sleep(0.005)
    assert (await index.analyze_query("person")).used_semantic_index is True


async def test_query_during_running_build_does_not_wait_for_prototypes(
    tmp_path: Path, monkeypatch
):
    vocab = RamTagVocabulary(tags={"person", "dog", "jacket"})
    embedder = _SyntheticSemanticEmbedder()
    encode_batch = embedder.embed_texts_batch
    prototypes_started = asyncio.Event()
    release = asyncio.Event()

    async def gated_encode(texts, *, batch_size):
        if batch_size == 64:  # object-type prototypes, encoded after the cache is saved
            prototypes_started.set()
            await release.wait()
        return await encode_batch(texts, batch_size=batch_size)

    monkeypatch.setattr(embedder, "embed_texts_batch", gated_encode)
    index = SemanticTagIndex(vocab, embedder, cache_dir=tmp_path)
    try:
        assert (await index.analyze_query("person")).used_semantic_index is False
        await asyncio.wait_for(prototypes_started.wait(), timeout=2)
        assert list(tmp_path.glob("*.npz"))
        during = await asyncio.wait_for(index.analyze_query("person"), timeout=2)
        assert during.used_semantic_index is False
    finally:
        release.set()
    async with asyncio.timeout(2):
        while not index.ready:
            await asyncio.sleep(0.005)


async def test_close_cancels_background_semantic_build(tmp_path: Path, monkeypatch):
    vocab = RamTagVocabulary(tags={"person", "dog", "jacket"})
    embedder = _SyntheticSemanticEmbedder()
    build_started = asyncio.Event()

    async def hanging_encode(texts, *, batch_size):
        build_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(embedder, "embed_texts_batch", hanging_encode)
    index = SemanticTagIndex(vocab, embedder, cache_dir=tmp_path)
    assert (await index.analyze_query("person")).used_semantic_index is False
    await asyncio.wait_for(build_started.wait(), timeout=2)
    await asyncio.wait_for(index.close(), timeout=2)
    assert index._prepare_task is None
    assert not index.ready


async def test_close_before_cold_build_starts_allows_new_build():
    vocab = RamTagVocabulary(tags={"person", "dog", "jacket"})
    index = SemanticTagIndex(vocab, _SyntheticSemanticEmbedder())
    assert not (await index.analyze_query("person")).used_semantic_index
    await index.close()
    assert index._prepare_task is None

    assert not (await index.analyze_query("person")).used_semantic_index
    assert index._prepare_task is not None
    await asyncio.wait_for(index._prepare_task, timeout=2)
    assert index.ready


async def test_search_serves_lexical_fallback_between_index_batches(tmp_path, monkeypatch):
    config = Config()
    config.embeddings.model_dir = str(tmp_path)
    vocab = RamTagVocabulary(tags={"person", "dog", *(f"label_{i}" for i in range(130))})
    embedder = _SyntheticSemanticEmbedder()
    encode = embedder.embed_texts_batch
    started = asyncio.Event()
    releases = [asyncio.Event(), asyncio.Event()]
    batch_sizes = []

    async def hold_index_batch(texts, *, batch_size):
        batch_sizes.append(len(texts))
        if len(batch_sizes) <= len(releases):
            started.set()
            await releases[len(batch_sizes) - 1].wait()
        return await encode(texts, batch_size=batch_size)

    monkeypatch.setattr(embedder, "embed_texts_batch", hold_index_batch)
    svc = SearchService(
        config, SimpleNamespace(timezone=TZ.key), embedder, vocab,
        client_ssl_context=None, search_fingerprint=None, media_fingerprint="",
    )
    second = None
    try:
        first = await asyncio.wait_for(svc._handle_nl_parse({"querySentence": "person"}), 2)
        assert first["keyTags"] == vocab.match_query_tags("person")
        await asyncio.wait_for(started.wait(), 2)
        assert batch_sizes == [128]

        second = asyncio.create_task(svc._handle_nl_parse({"querySentence": "dog"}))
        assert not (await asyncio.wait({second}, timeout=0.05))[0]
        releases[0].set()
        next_reply = await asyncio.wait_for(second, 2)
        assert next_reply["keyTags"] == vocab.match_query_tags("dog")
        assert not svc.semantic_index.ready
        releases[1].set()
        assert svc.semantic_index._prepare_task is not None
        await asyncio.wait_for(svc.semantic_index._prepare_task, 2)
        assert batch_sizes[:2] == [128, 4]
        assert svc.semantic_index.ready
    finally:
        for release in releases:
            release.set()
        if second is not None and not second.done():
            second.cancel()
            await asyncio.gather(second, return_exceptions=True)
        await svc.stop()


async def test_runtime_drains_semantic_index_thread_before_closing_embedder(tmp_path, monkeypatch):
    config = Config(state_dir=tmp_path)
    config.device.advertise_ip = "192.0.2.20"
    embedder = _SyntheticSemanticEmbedder()
    encode = embedder.embed_texts_batch
    release = Event()
    started = asyncio.Event()
    finished = asyncio.Event()
    close_observations = []
    loop = asyncio.get_running_loop()

    def run_batch():
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=5)
        loop.call_soon_threadsafe(finished.set)

    async def threaded_encode(texts, *, batch_size):
        await asyncio.to_thread(run_batch)
        return await encode(texts, batch_size=batch_size)

    async def close_embedder():
        close_observations.append(finished.is_set())

    monkeypatch.setattr(embedder, "embed_texts_batch", threaded_encode)
    monkeypatch.setattr(embedder, "close", close_embedder, raising=False)
    runtime = KeystoneRuntime(config, embedder=embedder, vision=SimpleNamespace(close=AsyncMock()))
    svc = SearchService(
        config, SimpleNamespace(timezone=TZ.key), embedder, RamTagVocabulary(tags={"dog"}),
        client_ssl_context=None, search_fingerprint=None, media_fingerprint="",
    )
    runtime.search = svc
    stopping = None
    try:
        await asyncio.wait_for(svc._handle_nl_parse({"querySentence": "dog"}), 2)
        await asyncio.wait_for(started.wait(), 2)
        stopping = asyncio.create_task(runtime.stop())
        assert not (await asyncio.wait({stopping}, timeout=0.05))[0]
        assert not close_observations
        release.set()
        await asyncio.wait_for(stopping, 2)
        assert close_observations == [True]
        assert svc.semantic_index._prepare_task is None
        assert not svc.semantic_index.ready
    finally:
        release.set()
        if stopping is None:
            await runtime.stop()
        else:
            await asyncio.gather(stopping, return_exceptions=True)
        if started.is_set():
            await asyncio.wait_for(finished.wait(), 2)


async def test_semantic_index_cache_and_zero_shot_retrieval(tmp_path: Path):
    # Include enough filler tags so z-score background statistics are well-conditioned.
    tags = {
        "truck", "black truck", "red truck", "van", "garbage", "vehicle",
        "person", "worker", "builder", "hoodie", "black hoodie", "jacket", "black leather jacket",
        "animal", "dog", "retriever", "bird", "eagle", "falcon", "deer", "raccoon",
        "package", "box", "cardboard box", "deliver",
        "pavement", "driveway", "cart", "wheelchair", "cartoon truck",
        *(f"filler_item_{i}" for i in range(60)),
    }
    vocab = RamTagVocabulary(tags=tags)
    embedder = _SyntheticSemanticEmbedder()

    index = SemanticTagIndex(vocab, embedder, cache_dir=tmp_path)
    assert await index.prepare() is True
    assert index.ready is True
    assert index.cache_hit is False
    # One call for vocab tags + one call for object prototypes.
    assert embedder.batch_calls == 2

    # Second instance with the same cache_dir must hit disk cache without re-embedding vocab.
    embedder2 = _SyntheticSemanticEmbedder()
    index2 = SemanticTagIndex(vocab, embedder2, cache_dir=tmp_path)

    # 1. Semantic retrieval finds "eagle"/"falcon"/"bird" for "hawk" and classifies "animal".
    res_hawk = await index2.analyze_query("hawk")
    assert index2.cache_hit is True
    assert embedder2.batch_calls == 2  # prototypes and query only
    hawk_tags = {t for row in res_hawk.key_tags for t in row["tags"]}
    assert res_hawk.used_semantic_index is True
    assert "eagle" in hawk_tags or "falcon" in hawk_tags or "bird" in hawk_tags
    assert "animal" in res_hawk.object_types
    assert hawk_tags <= vocab.tags

    # 2. Non-physical media tags ("cartoon truck") are filtered from semantic expansion.
    res_truck = await index2.analyze_query("garbage truck")
    truck_tags = {t for row in res_truck.key_tags for t in row["tags"]}
    assert "cartoon truck" not in truck_tags
    assert "truck" in truck_tags
    assert "vehicle" in res_truck.object_types
    # Without a color in the query, redundant "<color> truck" variants are suppressed when "truck" matched.
    assert "red truck" not in truck_tags
    assert "black truck" not in truck_tags

    # 3. With a shade word ("dark hoodie"), "black hoodie" IS preserved semantically!
    res_hoodie = await index2.analyze_query("dark hoodie")
    hoodie_tags = {t for row in res_hoodie.key_tags for t in row["tags"]}
    assert "black hoodie" in hoodie_tags
    assert "person" in res_hoodie.object_types

    # 4. Multi-chunk query ("plumber walking up driveway") classifies subject "person" despite "driveway".
    res_plumber = await index2.analyze_query("plumber walking up driveway")
    assert res_plumber.object_types == ["person"]
    plumber_tags = {t for row in res_plumber.key_tags for t in row["tags"]}
    assert "driveway" in plumber_tags
    assert "worker" in plumber_tags or "builder" in plumber_tags

    # 5. Scene-only / non-target query ("stroller on sidewalk") does NOT force a wrong objectType.
    res_stroller = await index2.analyze_query("stroller on sidewalk")
    assert res_stroller.object_types == []
    stroller_tags = {t for row in res_stroller.key_tags for t in row["tags"]}
    assert "pavement" in stroller_tags or "driveway" in stroller_tags

    # 6. Carrier-brand-only query intentionally leaves objectTypes empty.
    res_usps = await index2.analyze_query("USPS")
    assert res_usps.object_types == []

    # 7. Prompt ensembling produces a unit-normalized vector distinct from raw-only embedding.
    raw_only = await embedder2.embed_text("dark hoodie")
    assert pytest.approx(float(np.linalg.norm(res_hoodie.txt_embed)), abs=1e-5) == 1.0
    assert res_hoodie.txt_embed != raw_only
