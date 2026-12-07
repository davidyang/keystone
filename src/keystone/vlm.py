"""Structured Vision-Language Model client (Ollama, OpenAI-compatible, Anthropic)."""

from __future__ import annotations

import base64
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from itertools import pairwise
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import aiohttp
from PIL import Image, ImageDraw, ImageFont

from .brand import USER_AGENT
from .config import AccelerationConfig, VisionConfig
from .taxonomy import (
    AMBIGUOUS_VEHICLE_MAKES,
    PROTECT_VEHICLE_MAKES,
    VEHICLE_MAKE_SHORT_NAMES,
    VEHICLE_TYPE_WORDS,
)
from .text_utils import contains_token_sequence, fold_accents, tokenize_words

if TYPE_CHECKING:
    from .vlm_openvino import OpenVinoCaptioner

LOG = logging.getLogger(__name__)

_WORD_OR_STOP_RE = re.compile(r"[A-Za-z]+|[.!?]")
_UNAMBIGUOUS_VEHICLE_MAKES = PROTECT_VEHICLE_MAKES - AMBIGUOUS_VEHICLE_MAKES

VISION_FRAME_LAYOUTS = ("separate", "strip", "hybrid")
VISION_MULTIMODAL_CONTENT_ORDERS = ("text-first", "image-first")
VISION_STRUCTURED_OUTPUTS = ("json_object", "json_schema", "none")
SUBJECT_TYPES = ("person", "vehicle", "animal", "package")
VEHICLE_INTERACTIONS = ("none", "passing", "occupant")
_SUBJECT_SET = frozenset(SUBJECT_TYPES)
_VEHICLE_INTERACTION_SET = frozenset(VEHICLE_INTERACTIONS)


def normalize_frame_layout(value: str) -> str:
    """Return canonical vision.frame_layout ('separate' | 'strip' | 'hybrid') or raise."""
    key = str(value or "separate").strip().lower()
    if key not in VISION_FRAME_LAYOUTS:
        raise ValueError(
            f"vision.frame_layout must be one of {VISION_FRAME_LAYOUTS} (got {value!r})"
        )
    return key


def normalize_vision_option(option: str, value: str, choices: tuple[str, ...]) -> str:
    """Return the canonical value of vision.<option> from ``choices`` or raise."""
    key = value.strip().lower() if isinstance(value, str) else ""
    if key not in choices:
        raise ValueError(f"vision.{option} must be one of {choices} (got {value!r})")
    return key


NAME_RULES = (
    "Never guess, infer, or invent a person's name. Only if a 'Known people' line is provided may you "
    "refer to those listed people by name, and only for the "
    "person in the frames that the line refers to; describe everyone else generically.\n"
)

DEFAULT_SYSTEM_PROMPT = (
    "Analyze security camera frames. Return ONLY compact single-line JSON (no markdown).\n"
    "Multiple images or F1/F2/F3 panels are chronological frames (earliest to latest); compare positions for motion "
    "(driving past, turning in, pulling out, walking, parked). Only say parked if stationary across frames or unmistakable.\n"
    "Use layout hints for direction and related sightings to carry over details "
    "(vehicle make/model, carrier, clothing, species) when visually consistent.\n"
    "State only clearly visible details — vehicles: color, make only if badged, carrier (UPS, FedEx, Amazon, USPS), body type (no guessed models); "
    "people: clothing, accessories, action; animals: species, color.\n"
    f"{NAME_RULES}"
    'Schema: {"description":"<=22 word sentence","tags":["lowercase"],'
    '"subjects":["person"|"vehicle"|"animal"|"package"],'
    '"animals":["species"],"vehicle_interaction":"none"|"passing"|"occupant","attributes":{}}\n'
    "subjects: classes in description ([] if empty). animals: visible species ([] if none). "
    "vehicle_interaction: occupant (drives/sits in/enters/exits), passing (walks/stands near), else none.\n"
    "attributes (vehicle_color, vehicle_make, vehicle_type, clothing, accessories, carrier): omit empty keys."
)

_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "subjects": {
            "type": "array",
            "items": {"type": "string", "enum": list(SUBJECT_TYPES)},
        },
        "animals": {"type": "array", "items": {"type": "string"}},
        "vehicle_interaction": {
            "type": "string",
            "enum": list(VEHICLE_INTERACTIONS),
        },
        "attributes": {
            "type": "object",
            "properties": {
                "vehicle_color": {"type": "string"},
                "vehicle_make": {"type": "string"},
                "vehicle_type": {"type": "string"},
                "clothing": {"type": "string"},
                "accessories": {"type": "string"},
                "carrier": {"type": "string"},
            },
        },
    },
    "required": ["description", "tags"],
}

_SUMMARY_SYSTEM_PROMPT = (
    "Analyze a security camera frame. Return ONLY compact single-line JSON (no markdown or extra whitespace/newlines).\n"
    "Write one concrete sentence (<= 22 words) describing clearly visible details: "
    "vehicle color/make/type, person clothing/accessories/action, or animal species/color. "
    "Do not guess parked vs moving from a single still unless unmistakable. "
    "Use camera layout hints for direction and related-camera sightings to carry over specific details "
    "(vehicle make/model, carrier, clothing, species) when visually consistent.\n"
    f"{NAME_RULES}"
    'Schema: {"description":"..."}'
)

_SUMMARY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"description": {"type": "string"}},
    "required": ["description"],
}

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.IGNORECASE | re.DOTALL)


@dataclass
class VisionResult:
    description: str
    tags: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    subjects: list[str] | None = None
    animals: list[str] | None = None
    vehicle_interaction: str | None = None


def _clean_prompt_labels(labels: list[str] | None) -> list[str]:
    return [" ".join(str(label).split()) for label in (labels or []) if str(label).strip()]


def build_people_line(people: list[str] | None) -> str:
    """Render the verified-identity line injected into the user prompt ('' when none)."""
    cleaned = _clean_prompt_labels(people)
    if not cleaned:
        return ""
    return (
        "Known people: " + "; ".join(cleaned) + ". Use the name naturally as the subject "
        "(e.g. 'NAME walks to the door') for that person; do not name anyone else."
    )


def build_vehicles_line(vehicles: list[str] | None) -> str:
    """Render vehicle labels separately from verified person names."""
    cleaned = _clean_prompt_labels(vehicles)
    if not cleaned:
        return ""
    return (
        "Known vehicles: " + "; ".join(cleaned) + ". Use the label naturally for that vehicle only; "
        "do not name any person unless listed under 'Known people'."
    )


def build_focus_line(focus_objects: list[str] | None) -> str:
    """Guide the VLM toward non-vehicle trigger classes when no vehicle triggered the event."""
    kinds = {str(k).strip().lower() for k in (focus_objects or []) if str(k).strip()}
    if not kinds or "vehicle" in kinds:
        return ""
    if "person" in kinds:
        return (
            "Check the frames for a possible person, including in the background. "
            "If a person is visible, describe them and any visible action. "
            "If nobody is visible, describe the scene and omit person tags."
        )
    if "animal" in kinds:
        # Protect often flags only the animal when someone walks a dog; keep that person in the caption.
        return (
            "Detected subject: animal. Describe the animal(s) and their action, and also any person "
            "with them (list person in subjects); ignore stationary background vehicles or objects."
        )
    if "package" in kinds:
        return (
            "Detected subject: package. Focus your description on the package/delivery "
            "and any person handling it."
        )
    return ""


def prepare_image_jpeg(image_bytes: bytes, max_side: int = 960, quality: int = 85) -> bytes:
    """Resize an image to fit within max_side x max_side and encode as RGB JPEG."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = BytesIO()
        rgb.save(out, format="JPEG", quality=quality)
        return out.getvalue()


def _badge_font(tile_w: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    size = max(11, min(22, tile_w // 22))
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_frame_strip(
    images: Sequence[bytes],
    *,
    tile_width: int = 512,
    quality: int = 85,
    labels: Sequence[str] | None = None,
    gap: int = 2,
) -> bytes:
    """Tile chronological frames horizontally into one RGB JPEG with F1/F2/F3 corner badges."""
    if not images:
        raise ValueError("At least one image is required")
    max_tile_w = max(16, int(tile_width))
    tiles: list[Image.Image] = []
    for raw in images:
        with Image.open(BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w > max_tile_w:
                new_h = max(1, round(h * (max_tile_w / w)))
                rgb = rgb.resize((max_tile_w, new_h), Image.Resampling.LANCZOS)
            tiles.append(rgb)

    sep = max(0, int(gap))
    total_w = sum(t.width for t in tiles) + sep * max(0, len(tiles) - 1)
    total_h = max(t.height for t in tiles)
    canvas = Image.new("RGB", (total_w, total_h), (16, 16, 16))
    draw = ImageDraw.Draw(canvas)

    x_off = 0
    for idx, tile in enumerate(tiles):
        y_off = (total_h - tile.height) // 2
        canvas.paste(tile, (x_off, y_off))
        label = labels[idx] if labels and idx < len(labels) else f"F{idx + 1}"
        if label:
            font = _badge_font(tile.width)
            pad = max(2, min(6, tile.width // 64))
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            bx1 = x_off + pad
            by1 = y_off + pad
            bx2 = min(x_off + tile.width - 1, bx1 + tw + pad * 2)
            by2 = min(y_off + tile.height - 1, by1 + th + pad * 2)
            if bx2 > bx1 and by2 > by1:
                draw.rectangle((bx1, by1, bx2, by2), fill=(0, 0, 0))
                draw.text(
                    (bx1 + pad - bbox[0], by1 + pad - bbox[1]),
                    label,
                    fill=(255, 255, 255),
                    font=font,
                )
        x_off += tile.width + sep

    out = BytesIO()
    canvas.save(out, format="JPEG", quality=int(quality))
    return out.getvalue()


def _strip_think_and_fences(text: str) -> str:
    """Drop ``<think>`` blocks and Markdown code fences around a model answer."""
    return _FENCE_RE.sub("", _THINK_RE.sub("", text).strip()).strip()


def _ground_vehicle_makes(
    description: str, tags: list[str], attrs: dict[str, str], subjects: list[str] | None
) -> tuple[list[str], dict[str, str]]:
    """Drop vehicle makes the English description doesn't name, from tags and ``vehicle_make``.

    Small models fill tags and vehicle_make with plausible brands for unbadged cars
    (a "ford" tag on "A blue car drives past"). The sentence is the model's committed claim.
    """
    words = _make_words(description)
    named = set(words)
    tag_words = [set(_make_words(tag)) for tag in tags]
    vehicle_seen = (
        "vehicle" in (subjects or ())
        or any(key.startswith("vehicle_") and key != "vehicle_make" for key in attrs)
        or not VEHICLE_TYPE_WORDS.isdisjoint(named.union(*tag_words))
    )
    without_make = {k: v for k, v in attrs.items() if k != "vehicle_make"}
    if not vehicle_seen:  # "ram" on a sheep is not a make, and vehicle_make can't vouch for itself.
        return [
            tag for tag, ws in zip(tags, tag_words, strict=True) if ws & _UNAMBIGUOUS_VEHICLE_MAKES <= named
        ], without_make
    # A shared body type ("Ford SUV" on "silver SUV") is no support.
    make = _without_types(_make_words(attrs.get("vehicle_make", "")))
    if known := set(make) & PROTECT_VEHICLE_MAKES:
        # A known make must itself be named, and an ambiguous one as a name: "a Jaguar", not "a jaguar".
        supported = known <= named and known & AMBIGUOUS_VEHICLE_MAKES <= _proper_nouns(description)
    else:  # An unlisted make must be named in full: "Great Wall", not a brick wall.
        supported = contains_token_sequence(_without_types(words), make)
    if not supported:
        attrs = without_make
    # A rejected unlisted make takes its tags too: "great wall" is not one Protect tags.
    unnamed = set() if supported or known else set(make) - named
    return [
        tag
        for tag, ws in zip(tags, tag_words, strict=True)
        if ws & PROTECT_VEHICLE_MAKES <= named and ws.isdisjoint(unnamed)
    ], attrs


def _make_words(text: str) -> list[str]:
    """Words of ``text``, accents folded and make aliases spelled out ("Chevy" is "chevrolet").

    Protect writes two-word makes as one ("landrover"), so those pairs are added joined.
    """
    words = [VEHICLE_MAKE_SHORT_NAMES.get(word, word) for word in tokenize_words(fold_accents(text))]
    return words + [a + b for a, b in pairwise(words) if a + b in PROTECT_VEHICLE_MAKES]


def _proper_nouns(text: str) -> set[str]:
    """Words ``text`` capitalizes mid-sentence, lowercased: "jaguar" in "A Jaguar parks", not "Jaguar parks"."""
    nouns: set[str] = set()
    sentence_start = True
    for token in _WORD_OR_STOP_RE.findall(fold_accents(text)):
        if token in ".!?":
            sentence_start = True
            continue
        if not sentence_start and token[0].isupper():
            nouns.add(token.lower())
        sentence_start = False
    return nouns


def _without_types(words: list[str]) -> list[str]:
    return [word for word in words if word not in VEHICLE_TYPE_WORDS]


def parse_vision_output(raw_text: str, *, description_is_english: bool = True) -> VisionResult:
    """Parse structured JSON from VLM output, tolerating fenced JSON or plain text.

    Vehicle makes are checked against the description only when it is English.
    """
    raw = (raw_text or "").strip()
    if not raw:
        raise ValueError("Vision model returned empty output")

    cleaned = _FENCE_RE.sub("", raw).strip()
    try:
        direct = json.loads(cleaned)
    except ValueError:
        direct = None

    if isinstance(direct, dict):
        parsed: Any = direct
    else:
        cleaned = _strip_think_and_fences(raw)
        if not cleaned:
            raise ValueError("Vision model returned empty output")

        candidate = cleaned
        if not candidate.startswith("{"):
            start = candidate.find("{")
            end = candidate.rfind("}")
            if 0 <= start < end:
                candidate = candidate[start : end + 1]

        try:
            parsed = json.loads(candidate)
        except ValueError:
            # Graceful plain-text fallback
            summary = " ".join(cleaned.split())[:240]
            return VisionResult(description=summary)

        if not isinstance(parsed, dict):
            summary = " ".join(cleaned.split())[:240]
            return VisionResult(description=summary)

    desc = str(parsed.get("description") or "").strip()
    desc = " ".join(desc.split())[:300]
    raw_tags = parsed.get("tags") or []
    # "lowercase" is the schema's own placeholder value (the prompt's example literally shows
    # `"tags":["lowercase"]`), never a real descriptive tag. A model that echoes the schema back
    # instead of filling it in must not have that placeholder saved as a tag, nor used below as
    # the caption when description is also empty.
    tags = [
        str(t).strip().lower()
        for t in raw_tags
        if isinstance(t, str) and t.strip() and t.strip().lower() != "lowercase"
    ]
    raw_attrs = parsed.get("attributes")
    attrs = (
        {
            str(k): v.strip()
            for k, v in raw_attrs.items()
            if isinstance(v, str) and v.strip()
        }
        if isinstance(raw_attrs, dict)
        else {}
    )
    raw_subjects = parsed.get("subjects")
    subjects: list[str] | None = None
    if isinstance(raw_subjects, list):
        non_empty_entries = [
            item for item in raw_subjects if not (isinstance(item, str) and not item.strip())
        ]
        valid_subjects = list(
            dict.fromkeys(
                s
                for item in raw_subjects
                if isinstance(item, str)
                for s in (item.strip().lower(),)
                if s in _SUBJECT_SET
            )
        )
        # Only preserve an explicit empty list when the model actually returned no subjects;
        # unrecognized entries (e.g. ["deer"]) degrade to None so callers fall back safely.
        if valid_subjects or not non_empty_entries:
            subjects = valid_subjects
    raw_animals = parsed.get("animals")
    animals: list[str] | None = None
    if isinstance(raw_animals, list):
        animals = list(
            dict.fromkeys(
                a
                for item in raw_animals
                if isinstance(item, str)
                for a in (" ".join(item.strip().lower().split()),)
                if a
            )
        )
    raw_interaction = parsed.get("vehicle_interaction")
    vehicle_interaction: str | None = None
    if isinstance(raw_interaction, str):
        norm_interaction = raw_interaction.strip().lower()
        if norm_interaction in _VEHICLE_INTERACTION_SET:
            vehicle_interaction = norm_interaction
    if desc and description_is_english:
        tags, attrs = _ground_vehicle_makes(desc, tags, attrs, subjects)
    if not desc:
        desc = ", ".join(tags[:6]) if tags else "Motion detected in camera view."
    return VisionResult(
        description=desc,
        tags=tags,
        attributes=attrs,
        subjects=subjects,
        animals=animals,
        vehicle_interaction=vehicle_interaction,
    )


def _answer_cut_off(text: str) -> bool:
    """Whether a length-truncated answer is unusable: empty, or a JSON object that does not parse.

    Truncated plain text stays usable, so plain-text captions keep working.
    """
    answer = _strip_think_and_fences(text)
    if not answer.startswith("{"):
        return not answer
    try:
        return not isinstance(json.loads(answer), dict)
    except ValueError:
        return True


def _cut_off_kind(text: str, hit_limit: bool, reasoned: bool) -> str | None:
    """Classify an answer the token limit stopped: ``None`` when it is still usable,
    ``"reasoning"`` when the model was reasoning, otherwise ``"length"``."""
    if not hit_limit or not _answer_cut_off(text):
        return None
    return "reasoning" if reasoned or _THINK_RE.search(text) else "length"


def _openai_answer(data: dict[str, Any]) -> tuple[str, str | None]:
    """Return an OpenAI-style chat completion's answer text and its cut-off kind.

    Reasoning models report their thoughts in ``reasoning_content``/``reasoning``,
    as ``thinking`` content parts (e.g. Mistral Magistral), inline ``<think>`` tags,
    or as ``reasoning_tokens`` usage, all of which count against the token limit.
    """
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI-compatible provider returned no choices")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts = [part for part in content if isinstance(part, dict)]
        text = "".join(str(part.get("text") or "") for part in parts if part.get("type") == "text")
    else:
        parts = []
        text = str(content or "")
    usage_details = (data.get("usage") or {}).get("completion_tokens_details") or {}
    reasoned = (
        any(part.get("type") in {"thinking", "reasoning"} for part in parts)
        or bool(message.get("reasoning_content") or message.get("reasoning"))
        or bool(usage_details.get("reasoning_tokens"))
    )
    return text, _cut_off_kind(text, choice.get("finish_reason") == "length", reasoned)


def _ollama_answer(data: dict[str, Any]) -> tuple[str, str | None]:
    """Return an Ollama chat response's answer text and its cut-off kind."""
    message = data.get("message") or {}
    text = str(message.get("content") or "")
    return text, _cut_off_kind(text, data.get("done_reason") == "length", bool(message.get("thinking")))


def _anthropic_answer(data: dict[str, Any]) -> tuple[str, str | None]:
    """Return an Anthropic Messages response's answer text and its cut-off kind."""
    blocks = [block for block in data.get("content") or [] if isinstance(block, dict)]
    text = "\n".join(str(block.get("text") or "") for block in blocks if block.get("type") == "text")
    reasoned = any(block.get("type") in {"thinking", "redacted_thinking"} for block in blocks)
    return text, _cut_off_kind(text, data.get("stop_reason") == "max_tokens", reasoned)


def _use_max_completion_tokens(payload: dict[str, Any]) -> None:
    if "max_tokens" in payload:
        payload["max_completion_tokens"] = payload.pop("max_tokens")


# Request changes an OpenAI-compatible server can ask for with a 400/422, as
# (log text, change). Each change is safe to apply again to a payload it already changed. OpenAI reasoning models (o-series, GPT-5) reject ``max_tokens``
# in favour of ``max_completion_tokens`` and only accept the default ``temperature``;
# other servers may reject ``response_format`` without naming it.
_OPENAI_FIXES: dict[str, tuple[str, Callable[[dict[str, Any]], None]]] = {
    "max_completion_tokens": ("with max_completion_tokens", _use_max_completion_tokens),
    "default_temperature": ("with the default temperature", lambda payload: payload.pop("temperature", None)),
    "no_response_format": ("without response_format", lambda payload: payload.pop("response_format", None)),
}


def _openai_fix(body: str, payload: dict[str, Any]) -> str | None:
    """Pick the request change from ``_OPENAI_FIXES`` that a rejection body asks for."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        error = None
    if not isinstance(error, dict):
        error = {}
    param = error.get("param")
    if "max_tokens" in payload and (
        param == "max_tokens" or "max_completion_tokens" in str(error.get("message") or "")
    ):
        return "max_completion_tokens"
    if param == "temperature" and "temperature" in payload:
        return "default_temperature"
    if "response_format" in payload:
        return "no_response_format"
    return None


def _openai_chat_urls(base_url: str) -> tuple[str, str | None]:
    """Resolve the chat URL and, for a custom prefix, the legacy /v1 fallback."""
    base = urlsplit(base_url)._replace(fragment="")
    path = base.path.rstrip("/")
    chat_path = "/chat/completions"
    if path.endswith(chat_path):
        return base._replace(path=path).geturl(), None
    url = base._replace(path=f"{path or '/v1'}{chat_path}").geturl()
    if not path or path.endswith("/v1"):
        return url, None
    return url, base._replace(path=f"{path}/v1{chat_path}").geturl()


class CameraNotAllowedError(RuntimeError):
    """The vision allowlist excludes the requested camera."""


class VisionClient:
    """Async VLM client: Ollama, OpenAI-compatible and Anthropic APIs, or a built-in OpenVINO model."""

    def __init__(self, config: VisionConfig, *, acceleration: AccelerationConfig | None = None) -> None:
        self.config = config
        self.local: OpenVinoCaptioner | None = None
        if self.enabled and config.provider.lower() == "openvino":
            from .vlm_openvino import OpenVinoCaptioner

            self.local = OpenVinoCaptioner(config, acceleration)
        self.auth_error: str | None = None
        self._api_key = ""
        if self.enabled and config.provider.lower() in {"openai", "openai-compatible", "anthropic"}:
            self._api_key = config.resolved_api_key()
        self._session: aiohttp.ClientSession | None = None
        # Request changes each model's OpenAI-compatible server asked for, per response_format
        # sent (see _OPENAI_FIXES): a server can reject the event schema but accept the summary one.
        self._openai_fixes: dict[tuple[str, str], set[str]] = {}
        self._openai_last_url: str | None = None
        # A retry that reached the backend confirms it accepts the larger budget.
        self._reasoning_model: str | None = None

    @property
    def enabled(self) -> bool:
        return self.config.captions_enabled

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self._session = aiohttp.ClientSession(
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        if self.local is not None:
            self.local.close()

    def begin_shutdown(self) -> None:
        """Tell a built-in model load in its worker thread to stop at its next stage."""
        if self.local is not None:
            self.local.begin_shutdown()

    async def prepare(self) -> None:
        """Download and load the built-in model ahead of the first caption (no-op for remote providers)."""
        if self.local is not None:
            await self.local.prepare()

    @property
    def ready(self) -> bool:
        return self.enabled and not self.auth_error and (self.local is None or self.local.state == "ready")

    @property
    def last_error(self) -> str | None:
        return self.auth_error or (self.local.last_error if self.local is not None else None)

    async def describe(
        self,
        images: list[bytes],
        *,
        camera_id: str | None = None,
        frame_offsets_s: list[float] | None = None,
        hint: str = "",
        summary_only: bool = False,
        people: list[str] | None = None,
        vehicles: list[str] | None = None,
        focus_objects: list[str] | None = None,
    ) -> VisionResult:
        """Send 1..N JPEG frames to the configured VLM and return structured VisionResult.

        ``people`` lists verified person identities. ``vehicles`` lists vehicle labels,
        including plate reads. The prompt permits personal names only from ``people``.
        """
        if not self.enabled:
            raise RuntimeError("Vision provider is disabled")
        if not images:
            raise ValueError("At least one image is required")
        if not self.config.allows_camera(camera_id):
            raise CameraNotAllowedError(f"Camera {camera_id!r} is not allowed for vision")

        max_side = min(640, self.config.max_image_side) if summary_only else self.config.max_image_side
        max_frames = 1 if summary_only else self.config.max_frames
        max_tokens = min(100, self.config.max_tokens) if summary_only else self.config.max_tokens
        selected = images[:max_frames]
        layout = (
            "separate"
            if summary_only
            else normalize_frame_layout(getattr(self.config, "frame_layout", "separate"))
        )

        if summary_only:
            prepared = [prepare_image_jpeg(selected[0], max_side=max_side)]
            system_prompt = _SUMMARY_SYSTEM_PROMPT
            user_prompt = "Describe this security camera frame in one concise sentence."
            schema = _SUMMARY_JSON_SCHEMA
        else:
            system_prompt = self.config.custom_prompt.strip() or DEFAULT_SYSTEM_PROMPT
            schema = _JSON_SCHEMA
            n_frames = len(selected)
            has_offsets = bool(frame_offsets_s and len(frame_offsets_s) >= n_frames)

            def _offset_labels(prefix: str) -> str:
                assert frame_offsets_s is not None
                base_t = frame_offsets_s[0]
                return ", ".join(
                    f"{prefix}{idx + 1} at t={'0.0s' if idx == 0 else f'+{max(0.0, offset - base_t):.1f}s'}"
                    for idx, offset in enumerate(frame_offsets_s[:n_frames])
                )

            if n_frames >= 2 and layout == "strip":
                prepared = [make_frame_strip(selected, tile_width=min(512, max_side))]
                if has_offsets:
                    user_prompt = (
                        f"This horizontal strip shows {n_frames} chronological frames left-to-right "
                        f"({_offset_labels('F')}). Compare subject movement across panels and return "
                        "compact single-line JSON."
                    )
                else:
                    user_prompt = (
                        f"This horizontal strip shows {n_frames} chronological frames left-to-right "
                        f"(F1 to F{n_frames}, earliest to latest). Compare subject movement across "
                        "panels and return compact single-line JSON."
                    )
            elif n_frames >= 2 and layout == "hybrid":
                mid_idx = n_frames // 2
                prepared = [
                    make_frame_strip(selected, tile_width=min(448, max_side)),
                    prepare_image_jpeg(selected[mid_idx], max_side=max_side),
                ]
                if has_offsets:
                    user_prompt = (
                        f"Image 1 is a horizontal strip of {n_frames} chronological frames "
                        f"({_offset_labels('F')}) showing motion. Image 2 is the high-resolution "
                        f"keyframe (F{mid_idx + 1}) for fine detail. Compare movement across the "
                        "strip, read details from the keyframe, and return compact single-line JSON."
                    )
                else:
                    user_prompt = (
                        f"Image 1 is a horizontal strip of {n_frames} chronological frames "
                        f"(F1 to F{n_frames}, earliest to latest) showing motion. Image 2 is the "
                        f"high-resolution keyframe (F{mid_idx + 1}) for fine detail. Compare "
                        "movement across the strip, read details from the keyframe, and return "
                        "compact single-line JSON."
                    )
            else:
                prepared = [prepare_image_jpeg(img, max_side=max_side) for img in selected]
                if len(prepared) > 1:
                    if has_offsets:
                        user_prompt = (
                            f"These {len(prepared)} images are chronological frames from a security camera clip "
                            f"({_offset_labels('Frame ')}). Compare subject movement across frames and return the JSON object."
                        )
                    else:
                        user_prompt = (
                            f"These {len(prepared)} images are chronological frames from a security camera clip "
                            "(earliest to latest). Compare subject movement across frames and return the JSON object."
                        )
                else:
                    user_prompt = "Analyze this security camera event and return the JSON object."
        if language := self.config.localized_description_language:
            system_prompt += f"\nWrite the description value in {language}."
            if not summary_only:
                system_prompt += (
                    " Keep JSON keys, tags, subjects, animals, vehicle_interaction, "
                    "and attribute values in lowercase English."
                )
        people_line = build_people_line(people)
        if people_line:
            user_prompt += f"\n{people_line}"
        vehicles_line = build_vehicles_line(vehicles)
        if vehicles_line:
            user_prompt += f"\n{vehicles_line}"
        focus_line = build_focus_line(focus_objects)
        if focus_line:
            user_prompt += f"\n{focus_line}"
        if hint.strip():
            user_prompt += f"\nContext: {hint.strip()}"
        if language and not summary_only:
            user_prompt += (
                f"\nFirst describe the scene in one natural sentence in {language} for the viewer. "
                'Put that sentence in "description". Then switch to lowercase English '
                'for the search metadata, including "tags".'
            )

        provider = self.config.provider.lower()
        b64_images = [] if self.local is not None else [base64.b64encode(img).decode("ascii") for img in prepared]
        if provider == "ollama":
            raw_text = await self._call_ollama(
                system_prompt, user_prompt, b64_images, schema=schema, max_tokens=max_tokens
            )
        elif provider in {"openai", "openai-compatible"}:
            raw_text = await self._call_openai(
                system_prompt, user_prompt, b64_images, schema=schema, max_tokens=max_tokens
            )
        elif provider == "anthropic":
            raw_text = await self._call_anthropic(
                system_prompt, user_prompt, b64_images, max_tokens=max_tokens
            )
        elif self.local is not None:
            raw_text = await self.local.generate(
                system_prompt, user_prompt, prepared, schema=schema, max_tokens=max_tokens
            )
        else:
            raise ValueError(f"Unsupported vision provider: {self.config.provider!r}")

        return parse_vision_output(
            raw_text, description_is_english=not self.config.localized_description_language
        )

    async def _call_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        schema: dict[str, Any] = _JSON_SCHEMA,
        max_tokens: int | None = None,
    ) -> str:
        base = self.config.base_url.rstrip("/")
        url = f"{base}/chat" if base.endswith("/api") else f"{base}/api/chat"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt, "images": b64_images},
            ],
            "format": schema,
            "stream": False,
            "think": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "temperature": 0,
                "num_ctx": self.config.num_ctx,
            },
        }
        async def send(budget: int) -> tuple[str, str | None]:
            payload["options"]["num_predict"] = budget
            return _ollama_answer(await self._post_json("Ollama", url, payload))

        return await self._complete(send, max_tokens or self.config.max_tokens)

    async def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        schema: dict[str, Any] = _JSON_SCHEMA,
        max_tokens: int | None = None,
    ) -> str:
        url, fallback_url = _openai_chat_urls(self.config.base_url)
        text: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        images: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            for b64 in b64_images
        ]
        content = images + text if self.config.multimodal_content_order == "image-first" else text + images

        response_format: dict[str, Any] | None = None
        if self.config.structured_output == "json_object":
            response_format = {"type": "json_object"}
        elif self.config.structured_output == "json_schema":
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": "keystone_caption", "schema": schema},
            }

        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: dict[str, Any] = {
            "temperature": 0,
            "response_format": response_format,
            **self.config.extra_body,
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        payload.pop("stream", None)
        if payload["response_format"] is None:
            payload.pop("response_format")
        fix_key = (self.config.model, json.dumps(payload.get("response_format"), sort_keys=True))

        async def send(budget: int) -> tuple[str, str | None]:
            payload["max_tokens"] = budget
            for fix in self._openai_fixes.get(fix_key, ()):
                _OPENAI_FIXES[fix][1](payload)
            return _openai_answer(
                await self._post_openai(url, payload, headers, fix_key, fallback_url=fallback_url)
            )

        return await self._complete(send, max_tokens or self.config.max_tokens)

    async def _complete(
        self, send: Callable[[int], Awaitable[tuple[str, str | None]]], max_tokens: int
    ) -> str:
        """Send with ``max_tokens`` and return the answer, retrying once with
        vision.reasoning_max_tokens when the model spent the budget on reasoning."""
        reasoning_budget = self.config.reasoning_max_tokens
        if self.config.reasoning_first or self._reasoning_model == self.config.model:
            max_tokens = max(max_tokens, reasoning_budget)
        text, cut_off = await send(max_tokens)
        if cut_off == "reasoning" and max_tokens < reasoning_budget:
            LOG.warning(
                "Vision model %s spent max_tokens=%d on reasoning; retrying with %d",
                self.config.model,
                max_tokens,
                reasoning_budget,
            )
            max_tokens = reasoning_budget
            text, cut_off = await send(max_tokens)
            self._reasoning_model = self.config.model
        if cut_off == "reasoning":
            raise RuntimeError(
                f"Vision model {self.config.model} spent its max_tokens={max_tokens} budget on "
                "reasoning before finishing its answer; raise vision.reasoning_max_tokens, "
                "turn reasoning off for the model, or use a non-reasoning model"
            )
        if cut_off:
            raise RuntimeError(
                f"Vision model {self.config.model} spent its max_tokens={max_tokens} budget "
                "before finishing its answer; raise vision.max_tokens"
            )
        return text

    def _check_auth(self, label: str, status: int) -> None:
        if status in {401, 403}:
            # Some providers echo the rejected credential in the response body.
            hint = "check backend permissions" if label == "Ollama" else "check vision.api_key and backend permissions"
            self.auth_error = f"{label} HTTP {status}: {hint}"
            raise RuntimeError(self.auth_error)
        if status == 200:
            self.auth_error = None

    async def _post_json(
        self, label: str, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        session = await self._get_session()
        async with session.post(url, json=payload, headers=headers) as resp:
            self._check_auth(label, resp.status)
            if resp.status != 200:
                body = (await resp.text())[:300]
                raise RuntimeError(f"{label} HTTP {resp.status}: {body}")
            return await resp.json()

    async def _post_openai(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        fix_key: tuple[str, str],
        *,
        fallback_url: str | None,
    ) -> dict[str, Any]:
        session = await self._get_session()
        if fallback_url is not None and fallback_url == self._openai_last_url:
            url, fallback_url = fallback_url, url
        first_404: str | None = None
        fixes: list[str] = []
        while True:
            async with session.post(url, json=payload, headers=headers) as resp:
                self._check_auth("OpenAI-compatible", resp.status)
                if resp.status == 200:
                    data = await resp.json()
                    self._openai_last_url = url
                    self._openai_fixes.setdefault(fix_key, set()).update(fixes)
                    return data
                body = await resp.text()
                if resp.status == 404:
                    if fallback_url is not None:
                        first_404 = body
                        url, fallback_url = fallback_url, None
                        continue
                    if first_404 is not None:
                        body = first_404
                fix = _openai_fix(body, payload) if resp.status in {400, 422} else None
                if fix is None:
                    raise RuntimeError(f"OpenAI-compatible HTTP {resp.status}: {body[:300]}")

                log_text, apply_fix = _OPENAI_FIXES[fix]
                apply_fix(payload)
                fixes.append(fix)
                LOG.warning("OpenAI-compatible HTTP %d; retrying %s", resp.status, log_text)

    async def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        max_tokens: int | None = None,
    ) -> str:
        base = self.config.base_url.rstrip("/")
        url = f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
        content: list[dict[str, Any]] = []
        for b64 in b64_images:
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                }
            )
        content.append({"type": "text", "text": user_prompt})
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": self.config.model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": content}],
        }

        async def send(budget: int) -> tuple[str, str | None]:
            payload["max_tokens"] = budget
            return _anthropic_answer(await self._post_json("Anthropic", url, payload, headers))

        return await self._complete(send, max_tokens or self.config.max_tokens)
