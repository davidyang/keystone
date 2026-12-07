"""Zero-shot CLIP semantic tag index, object-type classifier, and query embedder.

Replaces brittle hand-maintained synonym tables and keyword lists with real semantic
retrieval over Protect's entire 5,375-tag RAM vocabulary (cached once as a ~8 MB
float16 matrix, queried in <1 ms via mean-centered cosine similarity).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .embedder import Embedder, l2_normalize
from .ram_tags import RamTagVocabulary
from .taxonomy import CARRIER_BRAND_ONLY_TOKENS
from .text_utils import tokenize_words

LOG = logging.getLogger(__name__)

_CACHE_VERSION = "v1"

type _IndexBatchEncoder = Callable[[list[str], int], Awaitable[list[list[float]]]]

# Split multi-concept queries on conjunctions, spatial prepositions, and action verbs
# while keeping phrases like "bird of prey" and "black leather jacket" intact.
_CONNECTOR_PHRASES: tuple[tuple[str, ...], ...] = (
    ("in", "front", "of"),
    ("next", "to"),
    ("getting", "out", "of"),
    ("getting", "into"),
    ("getting", "in"),
)
_CONNECTOR_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "and/or",
        "or",
        "near",
        "by",
        "behind",
        "beside",
        "around",
        "with",
        "without",
        "in",
        "on",
        "at",
        "from",
        "to",
        "into",
        "onto",
        "under",
        "over",
        "wearing",
        "carrying",
        "holding",
        "pushing",
        "pulling",
        "entering",
        "leaving",
        "exiting",
        "approaching",
        "passing",
        "visiting",
        "parked",
        "standing",
        "sitting",
    }
)
_MOTION_VERBS: frozenset[str] = frozenset({"walking", "running", "driving"})
_DIRECTIONAL_PARTICLES: frozenset[str] = frozenset(
    {"up", "down", "toward", "towards", "past", "across", "through"}
)
_LEADING_DETERMINERS: frozenset[str] = frozenset(
    {"a", "an", "the", "some", "any", "my", "our", "their", "his", "her"}
)

# Non-surveillance media/art/fantasy meta-tags excluded from *semantic* neighbor expansion
# (explicit user typing still matches them via exact n-gram lookup).
_NON_PHYSICAL_META_TOKENS = frozenset({
    "cartoon",
    "illustration",
    "clipart",
    "anime",
    "comic",
    "vector",
    "dinosaur",
    "monster",
    "emoji",
    "logo",
    "sketch",
    "painting",
    "drawing",
    "watercolor",
    "wallpaper",
    "silhouette",
    "tattoo",
    "manga",
    "figurine",
    "plush",
})
_NON_PHYSICAL_SUBSTRINGS = ("video game", "tv personality", "movie poster")

# Color / shade terms used to decide whether color-prefixed semantic tags are desirable.
_COLOR_PREFIXES = frozenset({
    "black", "white", "gray", "grey", "silver", "red", "blue", "green", "yellow",
    "brown", "orange", "purple", "pink", "gold", "golden", "tan", "beige", "maroon",
    "navy", "teal", "cyan", "cream", "ivory",
})
_SHADE_TERMS = _COLOR_PREFIXES | frozenset({"dark", "light", "bright", "pale", "neon"})

# Balanced, same-register noun-phrase prototypes for Protect's 4 objectTypes + generic scene.
_OBJECT_PROTOTYPES: dict[str, tuple[str, ...]] = {
    "person": (
        "person, man, woman, child, human",
        "worker, technician, plumber, electrician, gardener",
        "delivery driver, mail carrier, courier, pedestrian, visitor",
        "person wearing hoodie, jacket, shirt, hat, or backpack",
    ),
    "vehicle": (
        "car, sedan, suv, coupe, hatchback, electric vehicle",
        "truck, pickup truck, garbage truck, semi truck, commercial vehicle",
        "van, delivery van, minivan, bus, trailer",
        "motorcycle, bicycle, bike, scooter",
    ),
    "animal": (
        "animal, pet, dog, cat, puppy, kitten",
        "bird, hawk, eagle, falcon, owl, chicken, rooster, crow, duck",
        "wildlife, deer, raccoon, fox, coyote, bear, squirrel, rabbit, predator",
    ),
    "package": (
        "package, parcel, shipping box, cardboard box, mail envelope",
        "delivery box, courier package on porch",
    ),
    "other": (
        "empty driveway, sidewalk, street, yard, porch, lawn",
        "building, house, fence, garage, shed, tree, sky",
        "weather, lighting, shadow, rain, snow, sunset",
    ),
}
_PROTECT_OBJECT_ORDER = ("person", "vehicle", "animal", "package")


@dataclass(frozen=True)
class SemanticQueryAnalysis:
    txt_embed: list[float]
    key_tags: list[dict[str, Any]]
    object_types: list[str]
    used_semantic_index: bool


_CHUNK_EDGE_PUNCT = " ,.!?;:()[]{}\"'“”‘’"


def extract_query_chunks(query: str) -> list[str]:
    """Split a cleaned visual query into salient noun/concept chunks."""
    words = (query or "").split()
    if not words:
        return []
    lows = [w.strip(_CHUNK_EDGE_PUNCT).lower() for w in words]
    n = len(words)

    chunks: list[str] = []
    seen: set[str] = set()

    def flush(lo: int, hi: int) -> None:
        while lo < hi and lows[lo] in _LEADING_DETERMINERS:
            lo += 1
        if lo >= hi:
            return
        cleaned = " ".join(words[lo:hi]).strip(_CHUNK_EDGE_PUNCT)
        norm = " ".join(tokenize_words(cleaned))
        if len(norm) >= 2 and norm not in seen:
            seen.add(norm)
            chunks.append(cleaned)

    chunk_start = 0
    i = 0
    while i < n:
        step = 0
        for phrase in _CONNECTOR_PHRASES:
            end = i + len(phrase)
            if end <= n and all(lows[i + j] == phrase[j] for j in range(len(phrase))):
                step = len(phrase)
                break
        if not step:
            low = lows[i]
            if low in _MOTION_VERBS:
                step = 1
                if i + 2 < n and lows[i + 1] == "out" and lows[i + 2] == "of":
                    step = 3
                elif i + 1 < n and lows[i + 1] in _DIRECTIONAL_PARTICLES:
                    step = 2
            elif low in _CONNECTOR_WORDS:
                step = 1
        if step:
            flush(chunk_start, i)
            i += step
            chunk_start = i
        else:
            i += 1
    flush(chunk_start, n)
    return chunks


def _is_physical_tag(tag: str) -> bool:
    if any(sub in tag for sub in _NON_PHYSICAL_SUBSTRINGS):
        return False
    tokens = set(tokenize_words(tag))
    return tokens.isdisjoint(_NON_PHYSICAL_META_TOKENS)


def _is_redundant_color_variant(tag: str, matched_tags: set[str], query_has_color: bool) -> bool:
    """Avoid spamming '<color> <noun>' when the user didn't mention a color and '<noun>' already matched."""
    if query_has_color:
        return False
    parts = tag.split(" ", 1)
    return len(parts) == 2 and parts[0] in _COLOR_PREFIXES and parts[1] in matched_tags


def _is_carrier_brand_only(query: str) -> bool:
    tokens = tokenize_words(query or "")
    return bool(tokens) and all(tok in CARRIER_BRAND_ONLY_TOKENS for tok in tokens)


class SemanticTagIndex:
    """Precomputed CLIP text embedding index over Protect's 5,375 RAM tags."""

    def __init__(
        self,
        vocab: RamTagVocabulary,
        embedder: Embedder,
        *,
        cache_dir: Path | None = None,
    ) -> None:
        self.vocab = vocab
        self.embedder = embedder
        self.cache_dir = cache_dir
        self._lock = asyncio.Lock()
        self._prepare_task: asyncio.Task[None] | None = None

        self._tags: tuple[str, ...] = ()
        self._raw_mat: np.ndarray | None = None
        self._cen_mat: np.ndarray | None = None
        self._mean_vec: np.ndarray | None = None
        self._physical_mask: np.ndarray | None = None
        self._proto_vecs: dict[str, np.ndarray] = {}
        self._proto_mean: np.ndarray | None = None

        self.ready = False
        self.last_error: str | None = None
        self.cache_hit = False
        self.build_seconds: float | None = None

    @property
    def supports_semantic(self) -> bool:
        return callable(getattr(self.embedder, "embed_texts_batch", None))

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "supported": self.supports_semantic,
            "tagCount": len(self._tags),
            "cacheHit": self.cache_hit,
            "buildSeconds": round(self.build_seconds, 2) if self.build_seconds is not None else None,
            "lastError": self.last_error,
        }

    def _cache_path(self, sorted_tags: list[str]) -> Path | None:
        if self.cache_dir is None:
            return None
        hasher = hashlib.sha256()
        hasher.update(_CACHE_VERSION.encode("ascii"))
        hasher.update(b"\0")
        for attr, default in (
            ("model_name", "clip"),
            ("quantization", "fp32"),
            ("clip_model", ""),
            ("hf_repo", ""),
        ):
            hasher.update(str(getattr(self.embedder, attr, default)).encode("utf-8"))
            hasher.update(b"\0")
        for path_attr in ("_text_path", "_tokenizer_path"):
            model_path = getattr(self.embedder, path_attr, None)
            if isinstance(model_path, Path):
                try:
                    st = model_path.stat()
                except OSError:
                    pass
                else:
                    hasher.update(f"{path_attr}:{st.st_size}:{st.st_mtime_ns}".encode("ascii"))
                    hasher.update(b"\0")
        for tag in sorted_tags:
            hasher.update(tag.encode("utf-8"))
            hasher.update(b"\n")
        digest = hasher.hexdigest()[:16]
        return self.cache_dir / f"ram_tags_clip_{digest}.npz"

    def _load_cache_sync(self, path: Path, expected_tags: list[str]) -> np.ndarray | None:
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                saved_tags = data["tags"].tolist()
                raw = data["raw"]
            if saved_tags != expected_tags:
                return None
            if raw.ndim != 2 or raw.shape[0] != len(expected_tags) or raw.shape[1] != self.embedder.dimensions:
                return None
            arr = raw.astype(np.float32, copy=False)
            if not np.all(np.isfinite(arr)):
                return None
            return arr
        except Exception as exc:
            LOG.warning("Ignoring corrupt semantic tag cache %s: %s", path, exc)
            return None

    def _save_cache_sync(self, path: Path, sorted_tags: list[str], raw_mat: np.ndarray) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp.npz")
            np.savez(
                tmp,
                tags=np.asarray(sorted_tags, dtype=str),
                raw=raw_mat.astype(np.float16),
            )
            tmp.replace(path)
        except Exception as exc:
            LOG.warning("Could not persist semantic tag cache %s: %s", path, exc)

    def _finalize_matrices(self, sorted_tags: list[str], raw_mat: np.ndarray) -> None:
        norms = np.linalg.norm(raw_mat, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        normed = (raw_mat / norms).astype(np.float32, copy=False)
        mean_vec = normed.mean(axis=0).astype(np.float32)
        centered = normed - mean_vec
        c_norms = np.linalg.norm(centered, axis=1, keepdims=True)
        c_norms = np.where(c_norms > 0, c_norms, 1.0)
        cen_mat = (centered / c_norms).astype(np.float32, copy=False)

        self._tags = tuple(sorted_tags)
        self._raw_mat = normed
        self._mean_vec = mean_vec
        self._cen_mat = cen_mat
        self._physical_mask = np.asarray([_is_physical_tag(t) for t in sorted_tags], dtype=bool)

    async def _embed_index_texts(
        self, texts: list[str], batch_size: int, embed_batch: _IndexBatchEncoder | None
    ) -> list[list[float]]:
        if embed_batch is None:
            return await self.embedder.embed_texts_batch(texts, batch_size=batch_size)  # type: ignore[attr-defined]
        # Yield the search inference slot between batches so waiting requests can use it.
        vectors = []
        for offset in range(0, len(texts), batch_size):
            vectors.extend(await embed_batch(texts[offset : offset + batch_size], batch_size))
        return vectors

    async def _build_prototypes(self, embed_batch: _IndexBatchEncoder | None) -> None:
        all_prompts = [p for prompts in _OBJECT_PROTOTYPES.values() for p in prompts]
        vecs = await self._embed_index_texts(all_prompts, 64, embed_batch)
        arr = np.asarray(vecs, dtype=np.float32)
        proto_mean = arr.mean(axis=0)
        centered = arr - proto_mean
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        centered = centered / norms

        proto_vecs: dict[str, np.ndarray] = {}
        idx = 0
        for label, prompts in _OBJECT_PROTOTYPES.items():
            proto_vecs[label] = centered[idx : idx + len(prompts)]
            idx += len(prompts)
        self._proto_mean = proto_mean
        self._proto_vecs = proto_vecs

    async def prepare(
        self, *, build_if_missing: bool = True, embed_batch: _IndexBatchEncoder | None = None
    ) -> bool:
        """Load or build the cached CLIP embedding table for Protect's RAM vocabulary.

        With ``build_if_missing=False`` only a valid on-disk cache is loaded; returns False
        instead of embedding the whole vocabulary when there is none.
        Supply ``embed_batch`` when a caller shares inference slots with foreground requests.
        """
        if self.ready:
            return True
        if not self.supports_semantic:
            return False

        async with self._lock:
            if self.ready:
                return True
            started = time.monotonic()
            sorted_tags = sorted(self.vocab.tags)
            if not sorted_tags:
                return False
            cache_path = self._cache_path(sorted_tags)
            raw_mat: np.ndarray | None = None
            if cache_path is not None:
                raw_mat = await asyncio.to_thread(self._load_cache_sync, cache_path, sorted_tags)
                if raw_mat is not None:
                    self.cache_hit = True

            if raw_mat is None:
                if not build_if_missing:
                    return False
                LOG.info(
                    "Building CLIP semantic index for %d Protect RAM tags (one-time cache)...",
                    len(sorted_tags),
                )
                vecs = await self._embed_index_texts(sorted_tags, 128, embed_batch)
                raw_mat = np.asarray(vecs, dtype=np.float32)
                cache_path = self._cache_path(sorted_tags)
                if cache_path is not None:
                    await asyncio.to_thread(self._save_cache_sync, cache_path, sorted_tags, raw_mat)
                self.cache_hit = False

            self._finalize_matrices(sorted_tags, raw_mat)
            await self._build_prototypes(embed_batch)
            self.build_seconds = time.monotonic() - started
            self.last_error = None
            self.ready = True
            LOG.info(
                "Semantic Find Anything index ready: %d RAM tags (%s in %.2fs)",
                len(self._tags),
                "cache hit" if self.cache_hit else "built & cached",
                self.build_seconds,
            )
            return True

    def _ensure_prepare_task(self, embed_batch: _IndexBatchEncoder | None) -> None:
        if self._prepare_task is not None or self._lock.locked() or not self.vocab.tags:
            return
        self._prepare_task = asyncio.create_task(
            self._prepare_in_background(embed_batch), name="keystone-semantic-tag-build"
        )
        LOG.info("Semantic tag index is building in the background, using lexical tag matching")

    async def _prepare_in_background(self, embed_batch: _IndexBatchEncoder | None) -> None:
        try:
            await self.prepare(embed_batch=embed_batch)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            LOG.warning("Background semantic tag index build failed: %s", self.last_error)
        finally:
            self._prepare_task = None

    async def close(self) -> None:
        """Cancel a background index build so it cannot outlive the search service."""
        task = self._prepare_task
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            # A task cancelled before its coroutine starts cannot clear the reference itself.
            if self._prepare_task is task:
                self._prepare_task = None

    def _semantic_neighbors(
        self,
        q_raw: np.ndarray,
        *,
        phrase: str,
        already_matched: set[str],
        top_k: int = 4,
        exact_hit: bool = False,
    ) -> list[str]:
        assert self._raw_mat is not None
        assert self._cen_mat is not None
        assert self._mean_vec is not None
        assert self._physical_mask is not None

        q_cen = q_raw - self._mean_vec
        q_norm = float(np.linalg.norm(q_cen))
        if q_norm <= 0:
            return []
        q_cen = q_cen / q_norm

        cen_sims = self._cen_mat @ q_cen
        raw_sims = self._raw_mat @ q_raw
        # Mask out non-physical media/art meta-tags from semantic expansion.
        masked_cen = np.where(self._physical_mask, cen_sims, -1.0)

        mean_c = float(cen_sims.mean())
        std_c = float(cen_sims.std()) or 1.0

        # Inspect top candidates efficiently via argpartition.
        pool = min(24, len(self._tags))
        cand_idx = np.argpartition(-masked_cen, pool - 1)[:pool]
        cand_idx = cand_idx[np.argsort(-masked_cen[cand_idx])]

        top1_c = float(masked_cen[cand_idx[0]]) if len(cand_idx) else -1.0
        min_cen = 0.48 if exact_hit else max(0.24, top1_c * 0.72)
        min_raw = 0.76 if exact_hit else 0.66
        min_z = 3.6 if exact_hit else 3.0
        max_out = 2 if exact_hit else top_k

        query_tokens = set(tokenize_words(phrase))
        query_has_color = not query_tokens.isdisjoint(_SHADE_TERMS)

        picked: list[str] = []
        known = set(already_matched)
        for idx in cand_idx:
            tag = self._tags[int(idx)]
            if tag in known:
                continue
            sc_c = float(masked_cen[idx])
            sc_r = float(raw_sims[idx])
            z_c = (sc_c - mean_c) / std_c
            if sc_c < min_cen or sc_r < min_raw or z_c < min_z:
                continue
            if _is_redundant_color_variant(tag, known, query_has_color):
                continue
            picked.append(tag)
            known.add(tag)
            if len(picked) >= max_out:
                break
        return picked

    def _classify_object_types_from_vecs(
        self,
        query: str,
        chunk_vecs: list[tuple[str, np.ndarray]],
    ) -> list[str]:
        if _is_carrier_brand_only(query):
            return []
        assert self._proto_mean is not None

        detected: set[str] = set()
        for _chunk, vec in chunk_vecs:
            c = vec - self._proto_mean
            norm = float(np.linalg.norm(c))
            if norm <= 0:
                continue
            c = c / norm
            scores = {
                label: float(np.max(mat @ c))
                for label, mat in self._proto_vecs.items()
            }
            other_sc = scores["other"]
            ranked = sorted(
                ((label, scores[label]) for label in _PROTECT_OBJECT_ORDER),
                key=lambda kv: -kv[1],
            )
            top_label, top_sc = ranked[0]
            second_sc = ranked[1][1]
            margin_other = top_sc - other_sc
            margin_second = top_sc - second_sc

            # Strong absolute hit beating generic scene OR clear margin over both scene and runner-up
            # (catches color-modified subjects like "golden retriever", "red tesla", "night vision deer").
            if (top_sc >= 0.28 and margin_other >= 0.08) or (
                top_sc >= 0.14 and margin_other >= 0.10 and margin_second >= 0.08
            ):
                detected.add(top_label)

        # Preserve lexical certainty for explicit object nouns (e.g. "car", "person", "deer", "box").
        for kind in self.vocab.infer_object_types(query):
            detected.add(kind)

        return [kind for kind in _PROTECT_OBJECT_ORDER if kind in detected]

    async def analyze_query(
        self,
        tag_query: str,
        *,
        embed_query: str = "",
        max_entries: int = 8,
        background_embed_batch: _IndexBatchEncoder | None = None,
    ) -> SemanticQueryAnalysis:
        """Compute prompt-ensembled CLIP txtEmbed + semantic keyTags + zero-shot objectTypes.

        ``tag_query`` is used for tag and object-type inference (for example after household
        vehicle nicknames are handled separately); ``embed_query`` defaults to ``tag_query``
        and drives ``txtEmbed``.
        """
        clean_tag = " ".join((tag_query or "").split()).strip()
        clean_embed = " ".join((embed_query or "").split()).strip() or clean_tag

        can_semantic = self.ready
        if not can_semantic and self.supports_semantic:
            try:
                # Never wait on a running build; load a valid cache inline, else build in
                # the background and answer with lexical tag matching meanwhile.
                if self._prepare_task is None and not self._lock.locked():
                    can_semantic = await self.prepare(build_if_missing=False)
                    if not can_semantic:
                        self._ensure_prepare_task(background_embed_batch)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                LOG.warning(
                    "Semantic tag index unavailable (%s); falling back to lexical match",
                    self.last_error,
                )

        if not can_semantic:
            vec = await self.embedder.embed_text(clean_embed)
            return SemanticQueryAnalysis(
                txt_embed=vec,
                key_tags=self.vocab.match_query_tags(clean_tag, max_entries=max_entries),
                object_types=self.vocab.infer_object_types(clean_tag),
                used_semantic_index=False,
            )

        chunks = extract_query_chunks(clean_tag)
        batch_texts: list[str] = [clean_embed]
        use_ensemble = bool(clean_embed)
        if use_ensemble:
            batch_texts.append(f"a security camera photo of {clean_embed}")

        tag_full_idx: int | None = None
        if clean_tag:
            if clean_tag.lower() == clean_embed.lower():
                tag_full_idx = 0
            else:
                tag_full_idx = len(batch_texts)
                batch_texts.append(clean_tag)

        chunk_index: dict[str, int] = {}
        for chunk in chunks:
            low = chunk.lower()
            if low == clean_embed.lower():
                chunk_index[chunk] = 0
            elif tag_full_idx is not None and low == clean_tag.lower():
                chunk_index[chunk] = tag_full_idx
            elif chunk not in chunk_index:
                chunk_index[chunk] = len(batch_texts)
                batch_texts.append(chunk)

        encoded = await self.embedder.embed_texts_batch(batch_texts, batch_size=32)  # type: ignore[attr-defined]
        vecs = [np.asarray(v, dtype=np.float32) for v in encoded]

        # Domain-tuned prompt ensembling for CLIP image-text retrieval.
        if use_ensemble and len(vecs) >= 2:
            ensembled = 0.5 * vecs[0] + 0.5 * vecs[1]
            txt_embed = l2_normalize(ensembled.tolist(), self.embedder.dimensions)
        else:
            txt_embed = encoded[0]

        if not clean_tag:
            return SemanticQueryAnalysis(
                txt_embed=txt_embed,
                key_tags=[],
                object_types=[],
                used_semantic_index=True,
            )

        # 1. Longest-match exact n-grams (4->1 words) against Protect's 5,375 ramTags.
        exact_entries = self.vocab.match_exact_ngrams(clean_tag, max_entries=max_entries)
        entries: list[dict[str, Any]] = []
        seen_words: set[str] = set()
        all_matched_tags: set[str] = set()
        for entry in exact_entries:
            w = entry["matchedWord"]
            tags = [t for t in entry["tags"] if t in self.vocab.tags]
            if tags:
                entries.append({"matchedWord": w, "tags": tags})
                seen_words.add(w.lower())
                all_matched_tags.update(tags)

        # 2. Domain-specific expansions + zero-shot CLIP semantic retrieval per chunk.
        eval_chunks = chunks if chunks else [clean_tag]
        fallback_vec_idx = tag_full_idx if tag_full_idx is not None else 0
        for chunk in eval_chunks:
            if len(entries) >= max_entries:
                break
            chunk_low = " ".join(tokenize_words(chunk))
            if not chunk_low:
                continue
            chunk_vec = vecs[chunk_index.get(chunk, fallback_vec_idx)]
            chunk_exact = chunk_low in self.vocab.tags

            extra_tags: list[str] = []
            # Domain expansion for ambiguous home-security terms (e.g. "predator", carrier brands).
            for dom_tag in self.vocab.domain_expansion(chunk_low):
                if dom_tag not in all_matched_tags and dom_tag not in extra_tags:
                    extra_tags.append(dom_tag)
            for tok in chunk_low.split():
                for dom_tag in self.vocab.domain_expansion(tok):
                    if dom_tag not in all_matched_tags and dom_tag not in extra_tags:
                        extra_tags.append(dom_tag)

            # Semantic CLIP lookup across ALL 5,375 Protect ramTags (<1 ms).
            sem_tags = self._semantic_neighbors(
                chunk_vec,
                phrase=chunk,
                already_matched=all_matched_tags | set(extra_tags),
                top_k=4,
                exact_hit=chunk_exact,
            )
            for st in sem_tags:
                if st not in extra_tags:
                    extra_tags.append(st)

            if not extra_tags:
                continue

            attached = False
            for entry in entries:
                if entry["matchedWord"].lower() == chunk_low:
                    for t in extra_tags:
                        if t not in entry["tags"]:
                            entry["tags"].append(t)
                    attached = True
                    break
            if not attached:
                entries.append({"matchedWord": chunk_low, "tags": extra_tags})
                seen_words.add(chunk_low)
            all_matched_tags.update(extra_tags)

        # 3. Zero-shot CLIP objectTypes over salient chunks (+ full query when multi-chunk).
        obj_inputs: list[tuple[str, np.ndarray]] = [
            (chunk, vecs[chunk_index.get(chunk, fallback_vec_idx)]) for chunk in eval_chunks
        ]
        if len(eval_chunks) > 1:
            obj_inputs.append((clean_tag, vecs[fallback_vec_idx]))
        object_types = self._classify_object_types_from_vecs(clean_tag, obj_inputs)

        return SemanticQueryAnalysis(
            txt_embed=txt_embed,
            key_tags=entries[:max_entries],
            object_types=object_types,
            used_semantic_index=True,
        )
