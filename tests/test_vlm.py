"""Tests for VLM prompts, output parsing, frame layouts, and provider requests."""

from __future__ import annotations

import base64
import contextlib
import json
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from keystone.app import KeystoneRuntime
from keystone.config import Config, VisionConfig, load_config
from keystone.ram_tags import RamTagVocabulary
from keystone.taxonomy import (
    AMBIGUOUS_VEHICLE_MAKES,
    PROTECT_VEHICLE_MAKES,
    VEHICLE_MAKE_ALIASES,
    VEHICLE_MAKES,
)
from keystone.vlm import (
    _JSON_SCHEMA,
    _SUMMARY_JSON_SCHEMA,
    _SUMMARY_SYSTEM_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    NAME_RULES,
    VisionClient,
    _openai_chat_urls,
    build_vehicles_line,
    make_frame_strip,
    normalize_frame_layout,
    parse_vision_output,
)


def _jpeg(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _decode_b64_image(b64: str) -> Image.Image:
    raw = base64.b64decode(b64)
    img = Image.open(BytesIO(raw))
    img.load()
    return img


# ---------------------------------------------------------------------------
# Config & validation
# ---------------------------------------------------------------------------


def test_vision_frame_layout_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    assert cfg.vision.frame_layout == "separate"

    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\n"
        "device:\n  advertise_ip: 127.0.0.1\n"
        "vision:\n  frame_layout: hybrid\n",
        encoding="utf-8",
    )
    vision = load_config(yml).vision
    assert vision.frame_layout == "hybrid"
    assert vision.extra_body == {}

    monkeypatch.setenv("KEYSTONE_VISION_FRAME_LAYOUT", "strip")
    assert load_config(yml).vision.frame_layout == "strip"

    with pytest.raises(ValueError, match="vision.frame_layout"):
        normalize_frame_layout("collage")


def test_vision_allowed_cameras_config_and_env(tmp_path, monkeypatch):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        'vision:\n  allowed_cameras: [" AA-bb ", "", "aa:BB", 123456]\n', encoding="utf-8",
    )
    vision = load_config(yml, use_env=False).vision
    assert vision.allowed_cameras == ["AA-bb", "123456"]
    assert vision.allows_camera("  aa:BB ")
    assert vision.allows_camera("123456")
    assert not vision.allows_camera("other")
    assert not vision.allows_camera(None)
    assert not vision.allows_camera("  ")

    yml.write_text('vision:\n  allowed_cameras: " Cam-one, CamTwo, camone "\n', encoding="utf-8")
    assert load_config(yml, use_env=False).vision.allowed_cameras == ["Cam-one", "CamTwo"]
    monkeypatch.setenv("KEYSTONE_VISION_ALLOWED_CAMERAS", " Cam-three,,CAM:Four,cam-three ")
    assert load_config(yml).vision.allowed_cameras == ["Cam-three", "CAM:Four"]


@pytest.mark.parametrize("value", ["true", "123456", "[false]", "[1.5]", "[null]", "{camera: true}"])
def test_vision_allowed_cameras_rejects_invalid_entries(tmp_path, value):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(f"vision:\n  allowed_cameras: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"vision\.allowed_cameras"):
        load_config(yml, use_env=False)


def test_vision_allowed_cameras_defaults_and_separator_only_ids(tmp_path):
    yml = tmp_path / "cfg.yaml"
    yml.write_text("vision:\n  allowed_cameras: null\n", encoding="utf-8")
    vision = load_config(yml, use_env=False).vision
    assert vision.allowed_cameras == []
    assert vision.allows_camera(None)
    assert vision.allows_camera("any")

    yml.write_text('vision:\n  allowed_cameras: ["-:-"]\n', encoding="utf-8")
    vision = load_config(yml, use_env=False).vision
    assert not vision.allows_camera(" -:- ")
    assert not vision.allows_camera("")
    assert not vision.allows_camera("any")


def test_vision_extra_body_config(tmp_path: Path):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\n"
        "device:\n  advertise_ip: 192.0.2.10\n"
        "vision:\n  provider: openai-compatible\n  extra_body:\n"
        "    chat_template_kwargs: {enable_thinking: false}\n"
        "    reasoning_effort: none\n"
        "    response_format: null\n",
        encoding="utf-8",
    )
    assert load_config(yml).vision.extra_body == {
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "response_format": None,
    }


def test_vision_openai_request_options_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    defaults = VisionConfig()
    assert defaults.multimodal_content_order == "text-first"
    assert defaults.structured_output == "json_object"

    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        "device:\n  advertise_ip: 192.0.2.10\n"
        "vision:\n  multimodal_content_order: ' IMAGE-FIRST '\n"
        "  structured_output: ' JSON_SCHEMA '\n",
        encoding="utf-8",
    )
    vision = load_config(yml, use_env=False).vision
    assert vision.multimodal_content_order == "image-first"
    assert vision.structured_output == "json_schema"

    monkeypatch.setenv("KEYSTONE_VISION_MULTIMODAL_CONTENT_ORDER", " TEXT-FIRST ")
    monkeypatch.setenv("KEYSTONE_VISION_STRUCTURED_OUTPUT", " NONE ")
    vision = load_config(yml).vision
    assert vision.multimodal_content_order == "text-first"
    assert vision.structured_output == "none"


@pytest.mark.parametrize(
    ("option", "value"), [("multimodal_content_order", "sideways"), ("structured_output", "yaml")]
)
def test_vision_invalid_openai_request_option(tmp_path: Path, option: str, value: str):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"device:\n  advertise_ip: 192.0.2.10\nvision:\n  {option}: {value}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=rf"vision\.{option}"):
        load_config(yml, use_env=False)


def test_vision_language_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        "device:\n  advertise_ip: 192.0.2.10\nvision:\n  language: French\n",
        encoding="utf-8",
    )
    assert load_config(yml, use_env=False).vision.language == "French"

    monkeypatch.setenv("KEYSTONE_VISION_LANGUAGE", "Spanish")
    assert load_config(yml).vision.language == "Spanish"

    yml.write_text(
        "device:\n  advertise_ip: 192.0.2.10\nvision:\n  language: no\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="vision.language must be text"):
        load_config(yml, use_env=False)


@pytest.mark.parametrize("value", ["[]", "false", "0", "'invalid'", "null"])
def test_vision_extra_body_requires_mapping(tmp_path: Path, value: str):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(f"vision:\n  extra_body: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"vision\.extra_body must be a mapping"):
        load_config(yml)


# ---------------------------------------------------------------------------
# Compact system prompt & schema compatibility
# ---------------------------------------------------------------------------


def test_compact_prompt_rules_and_schema_compatibility():
    # Preserves NAME_RULES verbatim and core accuracy/motion rules
    assert NAME_RULES.strip() in DEFAULT_SYSTEM_PROMPT
    assert NAME_RULES.strip() in _SUMMARY_SYSTEM_PROMPT
    assert all("Alex" not in prompt for prompt in (NAME_RULES, DEFAULT_SYSTEM_PROMPT, _SUMMARY_SYSTEM_PROMPT))
    assert "chronological frames" in DEFAULT_SYSTEM_PROMPT
    assert "Model Y" not in DEFAULT_SYSTEM_PROMPT
    assert "compact single-line JSON" in DEFAULT_SYSTEM_PROMPT
    assert "omit empty keys" in DEFAULT_SYSTEM_PROMPT.lower()
    # Tighter than original (2042 chars / 308 words -> ~34% fewer chars, ~40% fewer words)
    assert len(DEFAULT_SYSTEM_PROMPT) < 1450
    assert len(DEFAULT_SYSTEM_PROMPT.split()) < 215

    # All 6 attributes remain optional in _JSON_SCHEMA (none required)
    attr_schema = _JSON_SCHEMA["properties"]["attributes"]
    assert set(attr_schema["properties"]) == {
        "vehicle_color",
        "vehicle_make",
        "vehicle_type",
        "clothing",
        "accessories",
        "carrier",
    }
    assert "required" not in attr_schema
    assert _JSON_SCHEMA["required"] == ["description", "tags"]

    # parse_vision_output accepts sparse attributes, empty {}, or omitted attributes
    sparse = parse_vision_output(
        '{"description":"Silver Ford truck pulling out.","tags":["silver","ford","truck"],'
        '"attributes":{"vehicle_color":"silver","vehicle_make":"Ford","vehicle_type":"pickup truck"}}'
    )
    assert sparse.description == "Silver Ford truck pulling out."
    assert sparse.attributes == {
        "vehicle_color": "silver",
        "vehicle_make": "Ford",
        "vehicle_type": "pickup truck",
    }

    # Car makes appear in the prompt only as a rule, never as examples a small model can copy.
    assert not any(make in DEFAULT_SYSTEM_PROMPT for make in ("Tesla", "Toyota", "Ford"))

    no_attrs = parse_vision_output('{"description":"Brown dog running.","tags":["dog"]}')
    assert no_attrs.attributes == {}

    empty_attrs = parse_vision_output(
        '{"description":"Brown dog running.","tags":["dog"],"attributes":{"vehicle_color":""}}'
    )
    assert empty_attrs.attributes == {}
    assert empty_attrs.subjects is None
    assert empty_attrs.animals is None
    assert empty_attrs.vehicle_interaction is None

    # Structured subjects, animals, and vehicle_interaction are parsed and validated
    structured = parse_vision_output(
        '{"description":"Deer crosses driveway.","tags":["deer"],'
        '"subjects":["animal","invalid","ANIMAL"],"animals":["Deer","  "],'
        '"vehicle_interaction":"none"}'
    )
    assert structured.subjects == ["animal"]
    assert structured.animals == ["deer"]
    assert structured.vehicle_interaction == "none"

    empty_scene = parse_vision_output(
        '{"description":"Quiet driveway.","tags":[],"subjects":[],"animals":[],"vehicle_interaction":"invalid"}'
    )
    assert empty_scene.subjects == []
    assert empty_scene.animals == []
    assert empty_scene.vehicle_interaction is None

    # Non-empty invalid subjects (e.g. ["deer"]) degrade to None instead of empty-scene []
    invalid_subjects = parse_vision_output(
        '{"description":"Deer on driveway.","tags":["deer"],"subjects":["deer"]}'
    )
    assert invalid_subjects.subjects is None


@pytest.mark.parametrize(
    ("description", "tags", "make", "kept_tags", "kept_make"),
    [
        # Issue #143: no make in the sentence, so the make tags and attribute are dropped.
        ("A blue car drives past parked cars.", ["blue", "car", "ford", "blue ford"], "Toyota", ["blue", "car"], None),
        # Named makes, including possessives and multi-word values, survive.
        ("A red Tesla's door opens.", ["red", "tesla", "car"], "Tesla", ["red", "tesla", "car"], "Tesla"),
        ("Silver Ford pickup pulls out.", ["ford", "pickup"], "Ford F-150", ["ford", "pickup"], "Ford F-150"),
        # A short name in the sentence grounds the full name, and the reverse.
        ("A Chevy truck drives past.", ["chevy", "chevrolet"], "Chevrolet", ["chevy", "chevrolet"], "Chevrolet"),
        ("A white Volkswagen van parks.", ["vw", "volkswagen"], "VW", ["vw", "volkswagen"], "VW"),
        # Only makes need support: other tags and unlisted words are left alone.
        ("A van parks.", ["white", "delivery", "ups"], None, ["white", "delivery", "ups"], None),
        # Every make Protect can tag is checked, with or without a vehicle_make.
        ("A black sedan waits.", ["sedan", "cadillac"], "Cadillac", ["sedan"], None),
        ("A blue car passes.", ["car", "cadillac"], None, ["car"], None),
        # Protect writes two-word makes as one word.
        ("A green Land Rover parks.", ["landrover"], "Land Rover", ["landrover"], "Land Rover"),
        ("A green SUV parks.", ["suv", "landrover"], "Land Rover", ["suv"], None),
        # A make that is also a word must be written as a name; the word alone is no make.
        ("A jaguar walks beside a blue car.", ["jaguar", "car"], "Jaguar", ["jaguar", "car"], None),
        ("A mini van and a smart car park.", ["van"], "Smart", ["van"], None),
        ("A green Jaguar sedan parks.", ["jaguar", "sedan"], "Jaguar", ["jaguar", "sedan"], "Jaguar"),
        ("A white RAM 1500 pickup idles.", ["ram", "pickup"], "Ram", ["ram", "pickup"], "Ram"),
        # An unrecognised make must be named in full, not share a word or two.
        ("A brick wall runs beside a blue car.", ["car", "great wall"], "Great Wall", ["car"], None),
        ("A blue car passes.", ["car"], "not a blue car", ["car"], None),
        ("A Great Wall pickup parks.", ["great wall"], "Great Wall", ["great wall"], "Great Wall"),
        # Accents fold, so "Škoda" names "Skoda" and the reverse.
        ("A white Škoda parks.", ["skoda"], "Skoda", ["skoda"], "Skoda"),
        ("A Citroen van parks.", ["citroën"], "Citroën", ["citroën"], "Citroën"),
        # A body type shared with the sentence doesn't support the make in front of it.
        ("A silver SUV passes.", ["suv"], "Ford SUV", ["suv"], None),
        ("A silver SUV passes.", ["suv"], "Polestar SUV", ["suv"], None),
    ],
)
def test_parse_drops_vehicle_makes_the_description_does_not_name(description, tags, make, kept_tags, kept_make):
    attributes = {"vehicle_color": "blue"} | ({"vehicle_make": make} if make else {})
    result = parse_vision_output(json.dumps({"description": description, "tags": tags, "attributes": attributes}))

    assert result.tags == kept_tags
    assert result.attributes.get("vehicle_make") == kept_make
    assert result.attributes["vehicle_color"] == "blue"


@pytest.mark.parametrize(
    ("description", "english", "kept_tags", "kept_make"),
    [
        # A localized description has no English words to check makes against; neither has an empty one.
        ("青い車が通り過ぎる。", False, ["ford", "car"], "Ford"),
        ("", True, ["ford", "car"], "Ford"),
        # Checked as English, it names no make.
        ("青い車が通り過ぎる。", True, ["car"], None),
    ],
)
def test_parse_keeps_makes_it_cannot_check(description, english, kept_tags, kept_make):
    answer = {"description": description, "tags": ["ford", "car"], "attributes": {"vehicle_make": "Ford"}}
    result = parse_vision_output(json.dumps(answer), description_is_english=english)

    assert result.tags == kept_tags
    assert result.attributes.get("vehicle_make") == kept_make


def test_parse_keeps_make_words_but_not_vehicle_make_without_a_vehicle():
    answer = {"description": "A ram grazes.", "tags": ["ram", "sheep"], "subjects": ["animal"]}
    result = parse_vision_output(json.dumps(answer | {"attributes": {"vehicle_make": "Ram"}}))

    # "ram" is a sheep here, and a vehicle_make on its own is no evidence of a vehicle.
    assert result.tags == ["ram", "sheep"]
    assert "vehicle_make" not in result.attributes

    # Unambiguous make tags are still dropped on non-vehicle scenes when unnamed in the caption,
    # while ambiguous words like "ram" on a sheep caption remain untouched.
    dog_answer = {
        "description": "A dog plays in the yard.",
        "tags": ["dog", "ford", "blue ford", "cadillac"],
        "subjects": ["animal"],
    }
    assert parse_vision_output(json.dumps(dog_answer)).tags == ["dog"]
    sheep_answer = {"description": "A sheep grazes.", "tags": ["ram", "sheep"], "subjects": ["animal"]}
    assert parse_vision_output(json.dumps(sheep_answer)).tags == ["ram", "sheep"]


def test_protect_vehicle_makes_are_protect_tags():
    vocab = RamTagVocabulary().tags
    assert not PROTECT_VEHICLE_MAKES - (VEHICLE_MAKES | VEHICLE_MAKE_ALIASES) - vocab
    assert AMBIGUOUS_VEHICLE_MAKES <= PROTECT_VEHICLE_MAKES


async def test_describe_keeps_makes_beside_a_localized_description(monkeypatch: pytest.MonkeyPatch):
    async def fake_ollama(self: VisionClient, *_args: Any, **_kwargs: Any) -> str:
        return json.dumps(
            {"description": "白いトヨタが駐車する。", "tags": ["toyota"], "attributes": {"vehicle_make": "Toyota"}}
        )

    monkeypatch.setattr(VisionClient, "_call_ollama", fake_ollama)
    result = await VisionClient(VisionConfig(language="Japanese")).describe([_jpeg((32, 32), (0, 0, 0))])

    assert result.tags == ["toyota"]
    assert result.attributes["vehicle_make"] == "Toyota"


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        '<think>{"description":"This is the draft."}</think>',
        "<think>First line.\nSecond line.</think>\n",
        "<THINK>First block.</ThInK><think>Another block.</think>\n",
    ],
)
@pytest.mark.parametrize("fenced", [False, True])
def test_parse_vision_output_with_optional_thinking(prefix: str, fenced: bool):
    answer = '{"description":"Dog crosses the driveway.","tags":["Dog"]}'
    if fenced:
        answer = f"```json\n{answer}\n```"
    result = parse_vision_output(prefix + answer)
    assert result.description == "Dog crosses the driveway."
    assert result.tags == ["dog"]


def test_parse_vision_output_plain_text_after_thinking():
    result = parse_vision_output("<think>Check the frames.</think>\nDog crosses\n the driveway.")
    assert result.description == "Dog crosses the driveway."
    assert result.tags == []


def test_parse_vision_output_preserves_literal_think_in_valid_json():
    result = parse_vision_output('{"description":"A sign reads <think>.","tags":["sign"]}')
    assert result.description == "A sign reads <think>."
    assert result.tags == ["sign"]


@pytest.mark.parametrize(
    "output",
    [
        " ",
        '<think>Partial thought.\n{"description":"Unfinished draft."}',
        "<think>Only reasoning.</think>\n",
        "```\n<think>Truncated inside a fence.",
    ],
)
def test_parse_vision_output_requires_content_after_stripping_thinking(output: str):
    with pytest.raises(ValueError, match="^Vision model returned empty output$"):
        parse_vision_output(output)


# ---------------------------------------------------------------------------
# make_frame_strip
# ---------------------------------------------------------------------------


def test_make_frame_strip_layout_and_badges():
    f1 = _jpeg((1280, 720), (220, 40, 40))  # red
    f2 = _jpeg((1280, 720), (40, 220, 40))  # green
    f3 = _jpeg((1280, 720), (40, 40, 220))  # blue

    strip_bytes = make_frame_strip([f1, f2, f3], tile_width=448, gap=2)
    with Image.open(BytesIO(strip_bytes)) as img:
        img.load()
        assert img.mode == "RGB"
        # 3 tiles of 448x252 + two 2px separators = 1348 x 252
        assert img.size == (448 * 3 + 4, 252)
        arr = np.asarray(img)
        # Center of each panel preserves its source frame color
        assert arr[126, 224, 0] > 180 and arr[126, 224, 1] < 80
        assert arr[126, 450 + 224, 1] > 180 and arr[126, 450 + 224, 0] < 80
        assert arr[126, 900 + 224, 2] > 180 and arr[126, 900 + 224, 0] < 80
        # Top-left corner of each panel has a dark/white badge contrasting with background
        badge_patch = arr[2:24, 2:34]
        assert int(badge_patch.min()) < 40 and int(badge_patch.max()) > 200

    # Small frames are not upscaled
    tiny_strip = make_frame_strip([_jpeg((64, 36), (100, 100, 100)), _jpeg((64, 36), (150, 150, 150))], tile_width=512)
    with Image.open(BytesIO(tiny_strip)) as small:
        assert small.size == (64 * 2 + 2, 36)

    with pytest.raises(ValueError):
        make_frame_strip([])


# ---------------------------------------------------------------------------
# VisionClient.describe across separate, strip, and hybrid layouts
# ---------------------------------------------------------------------------


async def test_vision_client_frame_layouts(monkeypatch: pytest.MonkeyPatch):
    f1 = _jpeg((1280, 720), (220, 40, 40))
    f2 = _jpeg((1280, 720), (40, 220, 40))  # middle keyframe (green)
    f3 = _jpeg((1280, 720), (40, 40, 220))
    offsets = [2.0, 3.0, 4.0]

    captured: list[dict[str, Any]] = []

    async def fake_ollama(
        self: VisionClient,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        schema: Any = None,
        max_tokens: int | None = None,
    ) -> str:
        captured.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "b64_images": b64_images,
                "schema": schema,
            }
        )
        return '{"description":"White SUV pulling into the driveway.","tags":["white","suv"]}'

    monkeypatch.setattr(VisionClient, "_call_ollama", fake_ollama)

    # 1. separate (default): 3 individual full-res JPEGs
    c_sep = VisionClient(VisionConfig(max_frames=3, max_image_side=960, frame_layout="separate"))
    await c_sep.describe([f1, f2, f3], frame_offsets_s=offsets)
    assert len(captured[-1]["b64_images"]) == 3
    assert _decode_b64_image(captured[-1]["b64_images"][0]).size == (960, 540)
    assert "Frame 1 at t=0.0s, Frame 2 at t=+1.0s, Frame 3 at t=+2.0s" in captured[-1]["user_prompt"]

    # 2. strip: 1 horizontal composite JPEG at tile_width=min(512, max_image_side)
    c_strip = VisionClient(VisionConfig(max_frames=3, max_image_side=960, frame_layout="strip"))
    await c_strip.describe([f1, f2, f3], frame_offsets_s=offsets)
    assert len(captured[-1]["b64_images"]) == 1
    strip_img = _decode_b64_image(captured[-1]["b64_images"][0])
    assert strip_img.size == (512 * 3 + 4, 288)
    assert "F1 at t=0.0s, F2 at t=+1.0s, F3 at t=+2.0s" in captured[-1]["user_prompt"]

    # 3. hybrid: 2 images — Image 1 = 448px motion strip, Image 2 = sharp 960px middle keyframe
    c_hyb = VisionClient(VisionConfig(max_frames=3, max_image_side=960, frame_layout="hybrid"))
    await c_hyb.describe([f1, f2, f3], frame_offsets_s=offsets)
    assert len(captured[-1]["b64_images"]) == 2
    hyb_strip = _decode_b64_image(captured[-1]["b64_images"][0])
    hyb_key = _decode_b64_image(captured[-1]["b64_images"][1])
    assert hyb_strip.size == (448 * 3 + 4, 252)
    assert hyb_key.size == (960, 540)
    # Keyframe must be the middle (green) frame
    center_rgb = np.asarray(hyb_key)[270, 480]
    assert center_rgb[1] > 180 and center_rgb[0] < 80 and center_rgb[2] < 80
    assert "Image 1 is a horizontal strip" in captured[-1]["user_prompt"]
    assert "Image 2 is the high-resolution keyframe (F2)" in captured[-1]["user_prompt"]

    # 4. Single frame with hybrid/strip sends 1 single full-res image (no duplicate)
    await c_hyb.describe([f2])
    assert len(captured[-1]["b64_images"]) == 1
    assert _decode_b64_image(captured[-1]["b64_images"][0]).size == (960, 540)

    # 5. summary_only ignores hybrid/strip and sends 1 <=640px frame
    await c_hyb.describe([f1, f2, f3], summary_only=True)
    assert len(captured[-1]["b64_images"]) == 1
    assert _decode_b64_image(captured[-1]["b64_images"][0]).size == (640, 360)


_DEFAULT_ANSWER = "<think>Check the frames.</think>Dog crosses the driveway."
Reply = int | dict[str, Any] | tuple[int, dict[str, Any]]


@contextlib.asynccontextmanager
async def _vision_server(
    provider: str, route: str, base_path: str, default_reply: dict[str, Any]
) -> AsyncIterator[tuple[VisionClient, list[Reply], list[dict[str, Any]]]]:
    # Queued replies: an HTTP error status, a body to return with 200, or (status, body).
    replies: list[Reply] = []
    payloads: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        payloads.append(await request.json())
        reply = replies.pop(0) if replies else 200
        if reply == 200:
            reply = default_reply
        if isinstance(reply, dict):
            return web.json_response(reply)
        if isinstance(reply, tuple):
            return web.json_response(reply[1], status=reply[0])
        return web.Response(status=reply, text="Request rejected")

    app = web.Application()
    app.router.add_post(route, handler)
    async with TestServer(app) as server:
        client = VisionClient(VisionConfig(provider=provider, base_url=str(server.make_url(base_path))))
        try:
            yield client, replies, payloads
        finally:
            await client.close()


_SERVERS = {
    "openai": (
        "openai-compatible",
        "/v1/chat/completions",
        "/v1",
        {"choices": [{"message": {"content": _DEFAULT_ANSWER}}]},
    ),
    "ollama": (
        "ollama",
        "/api/chat",
        "",
        {"message": {"content": _DEFAULT_ANSWER}, "done": True, "done_reason": "stop"},
    ),
    "anthropic": (
        "anthropic",
        "/v1/messages",
        "",
        {"content": [{"type": "text", "text": "Dog crosses the driveway."}], "stop_reason": "end_turn"},
    ),
}


@pytest.fixture
async def openai_server() -> AsyncIterator[tuple[VisionClient, list[Reply], list[dict[str, Any]]]]:
    async with _vision_server(*_SERVERS["openai"]) as server:
        yield server


@pytest.fixture
async def vision_server(request) -> AsyncIterator[tuple[VisionClient, list[Reply], list[dict[str, Any]]]]:
    async with _vision_server(*_SERVERS[request.param]) as server:
        yield server


@pytest.mark.parametrize(
    ("vehicles", "expected"),
    [
        (None, ""),
        ([], ""),
        (["  ", "\t"], ""),
        (
            ["  White   pickup ", " \t ", "Delivery\nvan"],
            "Known vehicles: White pickup; Delivery van. Use the label naturally for that vehicle only; "
            "do not name any person unless listed under 'Known people'.",
        ),
    ],
)
def test_build_vehicles_line(vehicles, expected):
    assert build_vehicles_line(vehicles) == expected


@pytest.mark.parametrize("vision_server", ["ollama"], indirect=True)
@pytest.mark.parametrize("summary_only", [False, True], ids=["caption", "summary"])
@pytest.mark.parametrize("people", [None, ["Maya (identified by face recognition)"]], ids=["vehicle-only", "mixed"])
async def test_vision_keeps_vehicle_labels_separate_from_people(vision_server, summary_only, people):
    client, _, payloads = vision_server
    await client.describe(
        [_jpeg((32, 32), (0, 0, 0))],
        summary_only=summary_only,
        people=people,
        vehicles=["White pickup (vehicle identified by license plate ABC123)"],
        focus_objects=["person"],
        hint="Loading bay",
    )

    lines = payloads[0]["messages"][1]["content"].splitlines()
    vehicle_line = (
        "Known vehicles: White pickup (vehicle identified by license plate ABC123). "
        "Use the label naturally for that vehicle only; do not name any person unless listed under 'Known people'."
    )
    assert [line for line in lines if line.startswith("Known vehicles:")] == [vehicle_line]
    vehicle_index = lines.index(vehicle_line)
    assert vehicle_index < lines.index("Context: Loading bay")
    assert lines[vehicle_index + 1].startswith("Check the frames for a possible person")
    people_lines = [line for line in lines if line.startswith("Known people:")]
    if people:
        assert people_lines == [
            "Known people: Maya (identified by face recognition). Use the name naturally as the subject "
            "(e.g. 'NAME walks to the door') for that person; do not name anyone else."
        ]
        assert lines[vehicle_index - 1] == people_lines[0]
    else:
        assert people_lines == []


@pytest.mark.parametrize("provider", ["ollama", "openai", "openai-compatible", "anthropic"])
async def test_vision_allowed_cameras_applies_before_image_preparation_and_request(provider):
    from keystone.vlm import CameraNotAllowedError

    server_key = "openai" if provider == "openai-compatible" else provider
    _, route, base_path, reply = _SERVERS[server_key]
    async with _vision_server(provider, route, base_path, reply) as (client, _, payloads):
        client.config.allowed_cameras = ["AA-BB"]
        with pytest.raises(CameraNotAllowedError):
            await client.describe([b"invalid jpeg"], camera_id="denied")
        with pytest.raises(CameraNotAllowedError):
            await client.describe([b"invalid jpeg"])
        with pytest.raises(ValueError, match="At least one image"):
            await client.describe([])
        assert payloads == []

        images = [_jpeg((32, 32), (0, 0, 0))]
        assert (await client.describe(images, camera_id=" aa:bb ")).description == "Dog crosses the driveway."
        client.config.allowed_cameras = []
        assert (await client.describe(images)).description == "Dog crosses the driveway."
        assert len(payloads) == 2


@pytest.mark.parametrize(
    ("custom_prompt", "summary_only", "base_prompt"),
    [
        pytest.param("", False, DEFAULT_SYSTEM_PROMPT, id="default"),
        pytest.param("  Custom camera instructions.  ", False, "Custom camera instructions.", id="custom"),
        pytest.param("Custom camera instructions.", True, _SUMMARY_SYSTEM_PROMPT, id="summary"),
    ],
)
@pytest.mark.parametrize(
    ("language", "localized"),
    [("", False), ("English", False), ("en", False), ("  ENGLISH\t", False), ("  French ", True)],
)
async def test_description_language_prompts(
    openai_server, custom_prompt, summary_only, base_prompt, language, localized,
):
    client, _, payloads = openai_server
    client.config.language = language
    client.config.custom_prompt = custom_prompt
    await client.describe([_jpeg((32, 32), (0, 0, 0))], hint="Loading bay", summary_only=summary_only)

    suffix = ""
    if localized:
        suffix = "\nWrite the description value in French."
        if not summary_only:
            suffix += (
                " Keep JSON keys, tags, subjects, animals, vehicle_interaction, "
                "and attribute values in lowercase English."
            )
    assert payloads[0]["messages"][0]["content"] == base_prompt + suffix
    user_text = payloads[0]["messages"][1]["content"][0]["text"]
    _, context, instruction = user_text.partition("\nContext: Loading bay")
    assert context
    if localized and not summary_only:
        assert "in French" in instruction and "lowercase English" in instruction
    else:
        assert instruction == ""


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://api.openai.com", "https://api.openai.com/v1/chat/completions"),
        ("http://192.0.2.10:1234/", "http://192.0.2.10:1234/v1/chat/completions"),
        ("https://example.org/v1", "https://example.org/v1/chat/completions"),
        ("https://example.org/v1/", "https://example.org/v1/chat/completions"),
        ("https://example.org/v2", "https://example.org/v2/chat/completions"),
        ("https://example.org/v4/", "https://example.org/v4/chat/completions"),
        ("https://example.org/api/openai", "https://example.org/api/openai/chat/completions"),
        ("https://example.org/proxy/v1", "https://example.org/proxy/v1/chat/completions"),
        ("https://example.org/chat/completions", "https://example.org/chat/completions"),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        (
            "https://example.org/api/openai/?api-version=2#fragment",
            "https://example.org/api/openai/chat/completions?api-version=2",
        ),
        (
            "https://example.org/api/openai/chat/completions/?api-version=2",
            "https://example.org/api/openai/chat/completions?api-version=2",
        ),
    ],
)
def test_openai_chat_url(base_url: str, expected: str):
    url, _ = _openai_chat_urls(base_url)
    assert url == expected


@pytest.mark.parametrize("provider", ["openai", "openai-compatible"])
@pytest.mark.parametrize("summary_only", [False, True])
async def test_openai_describe_uses_custom_api_path(provider, summary_only):
    _, _, _, reply = _SERVERS["openai"]
    async with _vision_server(
        provider, "/v1beta/openai/chat/completions", "/v1beta/openai/", reply
    ) as (client, _, payloads):
        result = await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=summary_only)

    assert result.description == "Dog crosses the driveway."
    assert len(payloads) == 1


@pytest.mark.parametrize(
    ("status", "legacy_status"), [(404, 200), (404, 404), (429, 200), (500, 200)]
)
async def test_openai_legacy_proxy_path_fallback(status, legacy_status):
    primary = "/proxy/chat/completions"
    legacy = "/proxy/v1/chat/completions"
    requests: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        requests.append(request.path_qs)
        response_status = status if request.path == primary else legacy_status
        if response_status == 200:
            return web.json_response(_SERVERS["openai"][-1])
        return web.Response(status=response_status, text=request.path)

    app = web.Application()
    app.router.add_post(primary, handler)
    app.router.add_post(legacy, handler)
    async with TestServer(app) as server:
        client = VisionClient(
            VisionConfig(
                provider="openai-compatible",
                base_url=str(server.make_url("/proxy?api-version=2")),
            )
        )
        images = [_jpeg((32, 32), (0, 0, 0))]
        try:
            if status == 404 and legacy_status == 200:
                assert (await client.describe(images)).description == "Dog crosses the driveway."
                await client.describe(images, summary_only=True)
                expected_paths = [primary, legacy, legacy]
            else:
                with pytest.raises(RuntimeError, match=f"HTTP {status}: {primary}"):
                    await client.describe(images)
                expected_paths = [primary, legacy] if status == 404 else [primary]
            assert requests == [f"{path}?api-version=2" for path in expected_paths]
        finally:
            await client.close()


@pytest.mark.parametrize("frame_count", [1, 3])
async def test_openai_image_first_preserves_frames_and_prompts(openai_server, frame_count):
    client, _, payloads = openai_server
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    images = [_jpeg((32, 32), color) for color in colors[:frame_count]]
    context = {
        "frame_offsets_s": [0.0, 1.25, 2.5][:frame_count],
        "hint": "Front door. Related sighting at Side Gate.",
        "people": ["Alex (identified by face recognition)"],
    }

    await client.describe(images, **context)
    client.config.multimodal_content_order = "image-first"
    await client.describe(images, **context)

    default, image_first = payloads
    assert image_first["messages"][0] == default["messages"][0]
    default_content = default["messages"][1]["content"]
    content = image_first["messages"][1]["content"]
    assert [part["type"] for part in content] == ["image_url"] * frame_count + ["text"]
    assert content == default_content[1:] + default_content[:1]
    assert image_first["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    ("summary_only", "schema"), [(False, _JSON_SCHEMA), (True, _SUMMARY_JSON_SCHEMA)]
)
async def test_openai_json_schema_matches_caption_type(openai_server, summary_only, schema):
    client, _, payloads = openai_server
    client.config.structured_output = "json_schema"

    await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=summary_only)

    (request,) = payloads
    assert request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "keystone_caption", "schema": schema},
    }


@pytest.mark.parametrize(
    ("mode", "extra_body", "expected"),
    [
        ("none", {}, None),
        ("json_schema", {"response_format": None}, None),
        ("json_schema", {"response_format": {"type": "text"}}, {"type": "text"}),
        ("none", {"response_format": {"type": "json_object"}}, {"type": "json_object"}),
    ],
)
async def test_openai_structured_output_and_extra_body_precedence(openai_server, mode, extra_body, expected):
    client, _, payloads = openai_server
    client.config.structured_output = mode
    client.config.extra_body = extra_body

    await client.describe([_jpeg((32, 32), (0, 0, 0))])

    (request,) = payloads
    if expected is None:
        assert "response_format" not in request
    else:
        assert request["response_format"] == expected


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("provider", ["openai", "openai-compatible"])
@pytest.mark.parametrize("structured_output", ["json_object", "json_schema"])
async def test_openai_retries_and_caches_response_format_rejection(
    openai_server, caplog, status, provider, structured_output
):
    client, statuses, payloads = openai_server
    client.config.provider = provider
    client.config.structured_output = structured_output
    statuses.append(status)
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images)).description == "Dog crosses the driveway."
    await client.describe(images, summary_only=True)

    first, retry, next_request, summary = payloads
    response_format = first.pop("response_format")
    assert response_format["type"] == structured_output
    if structured_output == "json_schema":
        assert response_format["json_schema"]["schema"] == _JSON_SCHEMA
        # The event schema's rejection says nothing about the summary schema.
        assert summary["response_format"]["json_schema"]["schema"] == _SUMMARY_JSON_SCHEMA
    else:
        assert response_format == {"type": "json_object"}
        assert "response_format" not in summary
    assert first == retry == next_request
    assert caplog.messages.count(
        f"OpenAI-compatible HTTP {status}; retrying without response_format"
    ) == 1


@pytest.mark.parametrize("status", [404, 429, 500])
async def test_openai_does_not_retry_other_statuses(openai_server, status):
    client, statuses, payloads = openai_server
    statuses.append(status)

    with pytest.raises(RuntimeError, match=f"OpenAI-compatible HTTP {status}: Request rejected"):
        await client._call_openai("System", "User", ["aW1hZ2U="])
    (request,) = payloads
    assert request["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("status", [401, 403])
async def test_vision_auth_failure_and_recovery(tmp_path, monkeypatch, status):
    monkeypatch.setenv("CAPTION_KEY", "example-token")
    monkeypatch.delenv("KEYSTONE_VISION_API_KEY", raising=False)
    path = tmp_path / "config.yaml"
    path.write_text(
        f"state_dir: {tmp_path}\n"
        "vision:\n  provider: openai-compatible\n  api_key: ${CAPTION_KEY}\n"
    )
    cfg = load_config(path)
    headers = []

    async def handler(request):
        headers.append(request.headers.get("Authorization"))
        if len(headers) == 1:
            return web.Response(status=status, text="rejected example-token")
        return web.json_response(_completion({"content": "A dog."}))

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    async with TestServer(app) as server:
        cfg.vision.base_url = str(server.make_url("/v1"))
        runtime = KeystoneRuntime(cfg)
        try:
            images = [_jpeg((32, 32), (0, 0, 0))]
            with pytest.raises(RuntimeError, match="check vision.api_key") as exc:
                await runtime.vision.describe(images)
            vision = runtime.get_status()["vision"]
            assert vision["ready"] is False
            assert vision["lastError"] == str(exc.value)
            assert "example-token" not in str(vision)
            assert cfg.vision.api_key == "${CAPTION_KEY}"
            await runtime.vision.describe(images)
            vision = runtime.get_status()["vision"]
            assert vision["ready"] is True
            assert vision["lastError"] is None
            assert headers == ["Bearer example-token"] * 2
        finally:
            await runtime.vision.close()
            runtime.history.close()


@pytest.mark.parametrize("vision_server", ["ollama"], indirect=True)
async def test_ollama_proxy_auth_failure_and_recovery(vision_server):
    client, replies, _ = vision_server
    replies.append(401)
    images = [_jpeg((32, 32), (0, 0, 0))]
    with pytest.raises(RuntimeError, match="Ollama HTTP 401") as exc:
        await client.describe(images)
    assert client.auth_error == str(exc.value)
    await client.describe(images)
    assert client.auth_error is None


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_vision_api_key_reference_fails_at_startup(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("CAPTION_KEY", raising=False)
    else:
        monkeypatch.setenv("CAPTION_KEY", value)
    with pytest.raises(ValueError, match=r"vision.api_key.*CAPTION_KEY"):
        VisionClient(VisionConfig(provider="openai-compatible", api_key="${CAPTION_KEY}"))


async def test_openai_raises_if_response_format_retry_is_rejected(openai_server):
    client, statuses, payloads = openai_server
    statuses.extend([400, 422, 200])

    with pytest.raises(RuntimeError, match="OpenAI-compatible HTTP 422: Request rejected"):
        await client._call_openai("System", "User", ["aW1hZ2U="])
    # A failed retry must not permanently disable response_format for later jobs.
    await client._call_openai("System", "User", ["aW1hZ2U="])
    first, retry, next_request = payloads
    assert "response_format" in first
    assert "response_format" not in retry
    assert next_request["response_format"] == {"type": "json_object"}


async def test_openai_merges_extra_body_and_protects_model_and_messages(openai_server):
    client, _, payloads = openai_server
    client.config.model = "vision-model"
    client.config.extra_body = {
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "temperature": 0.25,
        "model": "other-model",
        "messages": [],
        "max_tokens": 999,
        "stream": True,
        "response_format": {"type": "text"},
    }

    await client._call_openai("System", "User", ["aW1hZ2U="], max_tokens=100)

    (request,) = payloads
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["reasoning_effort"] == "none"
    assert request["temperature"] == 0.25
    assert request["response_format"] == {"type": "text"}
    assert request["model"] == "vision-model"
    assert request["max_tokens"] == 100
    assert "stream" not in request
    assert request["messages"] == [
        {"role": "system", "content": "System"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "User"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aW1hZ2U="}},
            ],
        },
    ]


async def test_openai_null_response_format_omits_field_without_retrying(openai_server):
    client, statuses, payloads = openai_server
    client.config.extra_body = {"response_format": None}
    statuses.append(400)

    with pytest.raises(RuntimeError, match="OpenAI-compatible HTTP 400: Request rejected"):
        await client._call_openai("System", "User", ["aW1hZ2U="])
    (request,) = payloads
    assert "response_format" not in request


def _completion(message: dict[str, Any], finish_reason: str = "stop", **extra: Any) -> dict[str, Any]:
    return {"choices": [{"message": message, "finish_reason": finish_reason}], **extra}


_REASONING_TRUNCATIONS = {
    "reasoning_content": _completion({"content": "", "reasoning_content": "The dog"}, "length"),
    "reasoning": _completion({"content": None, "reasoning": "The dog"}, "length"),
    "reasoning_tokens": _completion(
        {"content": ""},
        "length",
        usage={"completion_tokens": 220, "completion_tokens_details": {"reasoning_tokens": 220}},
    ),
    "thinking_part": _completion(
        {"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "The dog"}]}]},
        "length",
    ),
    "unclosed_think_tag": _completion({"content": "<think>The dog"}, "length"),
}


@pytest.mark.parametrize("truncation", list(_REASONING_TRUNCATIONS))
async def test_openai_retries_reasoning_truncation_with_reasoning_budget(
    openai_server, caplog, truncation
):
    client, replies, payloads = openai_server
    replies.append(_REASONING_TRUNCATIONS[truncation])
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images, summary_only=True)).description == "Dog crosses the driveway."
    client.config.model = "other-model"
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [payload["max_tokens"] for payload in payloads] == [220, 2048, 2048, 220]
    assert caplog.messages.count(
        "Vision model qwen3.5:9b spent max_tokens=220 on reasoning; retrying with 2048"
    ) == 1


async def test_openai_raises_clear_error_when_reasoning_exhausts_retry_budget(openai_server):
    client, replies, payloads = openai_server
    replies.extend([_REASONING_TRUNCATIONS["reasoning_content"]] * 2)

    with pytest.raises(RuntimeError, match="spent its max_tokens=2048 budget on reasoning"):
        await client.describe([_jpeg((32, 32), (0, 0, 0))])
    assert [payload["max_tokens"] for payload in payloads] == [220, 2048]


@pytest.mark.parametrize("summary_only", [True, False])
async def test_reasoning_first_uses_configured_budget_on_first_image(openai_server, summary_only):
    client, _, payloads = openai_server
    client.config.reasoning_first = True
    client.config.reasoning_max_tokens = 6144
    await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=summary_only)
    assert [p["max_tokens"] for p in payloads] == [6144]


async def test_openai_reasoning_retry_can_be_disabled(openai_server):
    client, replies, payloads = openai_server
    client.config.reasoning_max_tokens = 0
    replies.append(_REASONING_TRUNCATIONS["reasoning_content"])

    with pytest.raises(RuntimeError, match="spent its max_tokens=220 budget on reasoning"):
        await client.describe([_jpeg((32, 32), (0, 0, 0))])
    assert len(payloads) == 1


async def test_openai_does_not_retry_length_without_reasoning(openai_server):
    client, replies, payloads = openai_server
    replies.append(_completion({"content": "Dog crosses the"}, "length"))

    assert (await client.describe([_jpeg((32, 32), (0, 0, 0))])).description == "Dog crosses the"
    assert len(payloads) == 1


async def test_openai_keeps_complete_answer_despite_reasoning_length(openai_server):
    client, replies, payloads = openai_server
    replies.append(
        _completion({"content": '{"description":"Dog crosses."}', "reasoning_content": "A dog"}, "length")
    )

    assert (await client.describe([_jpeg((32, 32), (0, 0, 0))])).description == "Dog crosses."
    assert len(payloads) == 1


async def test_openai_rejected_reasoning_retry_keeps_original_budget(openai_server):
    client, replies, payloads = openai_server
    # The retry is rejected with and without response_format.
    replies.extend([_REASONING_TRUNCATIONS["reasoning_content"], 400, 400])
    images = [_jpeg((32, 32), (0, 0, 0))]

    with pytest.raises(RuntimeError, match="HTTP 400"):
        await client.describe(images)
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [payload["max_tokens"] for payload in payloads] == [220, 2048, 2048, 220]


async def test_openai_raises_when_reasoning_retry_cuts_off_json(openai_server):
    client, replies, payloads = openai_server
    replies.extend(
        [
            _REASONING_TRUNCATIONS["reasoning_content"],
            _completion({"content": '{"description":"Dog cr', "reasoning_content": "The dog"}, "length"),
        ]
    )
    images = [_jpeg((32, 32), (0, 0, 0))]

    with pytest.raises(RuntimeError, match="spent its max_tokens=2048 budget on reasoning"):
        await client.describe(images)
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [payload["max_tokens"] for payload in payloads] == [220, 2048, 2048]


async def test_openai_raises_when_answer_cuts_off_json_without_reasoning(openai_server):
    client, replies, payloads = openai_server
    replies.append(_completion({"content": '```json\n{"description":"Dog cr'}, "length"))

    with pytest.raises(RuntimeError, match="max_tokens=220 budget before finishing its answer"):
        await client.describe([_jpeg((32, 32), (0, 0, 0))])
    assert len(payloads) == 1


async def test_openai_reads_text_parts_and_skips_thinking_parts(openai_server):
    client, replies, payloads = openai_server
    replies.append(
        _completion(
            {
                "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "A dog?"}]},
                    {"type": "text", "text": "Dog crosses "},
                    {"type": "text", "text": "the driveway."},
                ]
            }
        )
    )

    assert (await client.describe([_jpeg((32, 32), (0, 0, 0))])).description == "Dog crosses the driveway."
    assert len(payloads) == 1


def _budget(payload: dict[str, Any]) -> int:
    for key in ("max_tokens", "max_completion_tokens"):
        if key in payload:
            return payload[key]
    return payload["options"]["num_predict"]


def _rejected(param: str, message: str) -> tuple[int, dict[str, Any]]:
    return 400, {"error": {"message": message, "type": "invalid_request_error", "param": param}}


_MAX_TOKENS_REJECTED = _rejected(
    "max_tokens",
    "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
)
_TEMPERATURE_REJECTED = _rejected(
    "temperature", "Unsupported value: 'temperature' does not support 0 with this model."
)


async def test_openai_adopts_parameters_reasoning_models_require(openai_server, caplog):
    client, replies, payloads = openai_server
    replies.extend([_MAX_TOKENS_REJECTED, _TEMPERATURE_REJECTED])
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images)).description == "Dog crosses the driveway."
    client.config.model = "other-model"
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [sorted(set(p) & {"max_tokens", "max_completion_tokens", "temperature"}) for p in payloads] == [
        ["max_tokens", "temperature"],
        ["max_completion_tokens", "temperature"],
        ["max_completion_tokens"],
        ["max_completion_tokens"],
        ["max_tokens", "temperature"],
    ]
    assert all(p["response_format"] == {"type": "json_object"} for p in payloads)
    assert caplog.messages.count("OpenAI-compatible HTTP 400; retrying with max_completion_tokens") == 1
    assert caplog.messages.count("OpenAI-compatible HTTP 400; retrying with the default temperature") == 1


async def test_openai_reasoning_retry_reapplies_learned_fixes(openai_server):
    client, replies, payloads = openai_server
    replies.extend(
        [_MAX_TOKENS_REJECTED, _TEMPERATURE_REJECTED, 400, _REASONING_TRUNCATIONS["reasoning_tokens"]]
    )

    assert (await client.describe([_jpeg((32, 32), (0, 0, 0))])).description == "Dog crosses the driveway."

    assert [(_budget(p), sorted(set(p) - {"model", "messages"})) for p in payloads] == [
        (220, ["max_tokens", "response_format", "temperature"]),
        (220, ["max_completion_tokens", "response_format", "temperature"]),
        (220, ["max_completion_tokens", "response_format"]),
        (220, ["max_completion_tokens"]),
        (2048, ["max_completion_tokens"]),
    ]


@pytest.mark.parametrize(
    ("vision_server", "cut_off"),
    [
        ("openai", lambda text: _completion({"content": text}, "length")),
        ("ollama", lambda text: {"message": {"content": text}, "done": True, "done_reason": "length"}),
        ("anthropic", lambda text: {"content": [{"type": "text", "text": text}], "stop_reason": "max_tokens"}),
    ],
    ids=["openai", "ollama", "anthropic"],
    indirect=["vision_server"],
)
async def test_cut_off_json_raises_and_cut_off_text_is_kept(vision_server, cut_off):
    client, replies, payloads = vision_server
    replies.extend([cut_off('{"description":"Dog cr'), cut_off("Dog crosses the")])
    images = [_jpeg((32, 32), (0, 0, 0))]

    with pytest.raises(RuntimeError, match="max_tokens=220 budget before finishing its answer"):
        await client.describe(images)
    assert (await client.describe(images)).description == "Dog crosses the"
    assert len(payloads) == 2


@pytest.mark.parametrize(
    ("vision_server", "reply"),
    [
        ("ollama", {"message": {"content": "", "thinking": "The dog"}, "done_reason": "length"}),
        ("ollama", {"message": {"content": "<think>The dog"}, "done_reason": "length"}),
        ("anthropic", {"content": [{"type": "thinking", "thinking": "The dog"}], "stop_reason": "max_tokens"}),
    ],
    ids=["ollama-thinking", "ollama-think-tag", "anthropic-thinking"],
    indirect=["vision_server"],
)
async def test_reasoning_cut_off_retries_on_every_provider(vision_server, reply):
    client, replies, payloads = vision_server
    replies.append(reply)
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [_budget(p) for p in payloads] == [220, 2048, 2048]
