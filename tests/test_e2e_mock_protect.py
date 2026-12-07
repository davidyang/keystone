"""End-to-end synthetic loopback test against a mock UniFi Protect 7.3.74 controller."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import ssl
import subprocess
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from keystone.app import KeystoneRuntime
from keystone.config import Config
from keystone.embedder import CLIP_DIM, CLIP_MODEL_NAME
from keystone.tls import (
    build_server_ssl_context,
    cert_fingerprint_sha256,
    ensure_device_certificate,
)
from keystone.ucp4 import decode_message, make_request, make_response
from keystone.vlm import VisionResult


class _FakeEmbedder:
    model_name = CLIP_MODEL_NAME
    dimensions = CLIP_DIM
    active_provider = "fake-clip"

    async def prepare(self) -> None:
        return None

    async def embed_text(self, text: str) -> list[float]:
        # Deterministic L2-normalized 768-dim vector
        base = [0.0] * CLIP_DIM
        base[0] = 0.6
        base[1] = 0.8
        return base

    async def embed_image_crops(self, image_bytes: bytes, regions):
        return [[0.6, 0.8] + [0.0] * (CLIP_DIM - 2) for _ in regions]

    async def close(self) -> None:
        return None


class _FakeVision:
    enabled = True

    def __init__(self) -> None:
        self.calls: list[tuple[int, bool, list[float] | None, str, list[str] | None]] = []

    async def describe(
        self,
        images,
        *,
        camera_id=None,
        frame_offsets_s=None,
        hint="",
        summary_only=False,
        people=None,
        vehicles=None,
        focus_objects=None,
    ):
        assert len(images) >= 1
        assert images[0].startswith(b"\xff\xd8\xff")
        self.calls.append((len(images), summary_only, frame_offsets_s, hint, vehicles))
        return VisionResult(
            description="Red Tesla Model Y parked in the driveway.",
            tags=[] if summary_only else ["red", "tesla", "suv", "driveway"],
            attributes=(
                {}
                if summary_only
                else {"vehicle_color": "red", "vehicle_make": "Tesla", "vehicle_type": "SUV"}
            ),
        )

    async def close(self) -> None:
        return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_sample_mp4(tmp_path: Path) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg is required for e2e MP4 test")
    out = tmp_path / "sample.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=red:s=320x180:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out.read_bytes()


async def test_full_protect_lifecycle_adopt_caption_search_webhook(tmp_path: Path):
    mp4_bytes = _make_sample_mp4(tmp_path)

    # Create mock Protect TLS cert
    ctrl_dir = tmp_path / "controller"
    ctrl_cert, ctrl_key = ensure_device_certificate(ctrl_dir, "021122334455", "127.0.0.1")
    ctrl_ssl = build_server_ssl_context(ctrl_cert, ctrl_key)
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    ctrl_der = x509.load_pem_x509_certificate(ctrl_cert.read_bytes()).public_bytes(
        serialization.Encoding.DER
    )
    ctrl_fp = cert_fingerprint_sha256(ctrl_der)

    control_port = _free_port()
    search_port = _free_port()
    media_port = _free_port()
    mgmt_port = _free_port()
    webhook_port = _free_port()

    received_ram: list[dict] = []
    received_on_demand: list[dict] = []
    received_webhooks: list[dict] = []
    ram_event = asyncio.Event()
    on_demand_event = asyncio.Event()
    webhook_event = asyncio.Event()
    search_ready = asyncio.Event()
    control_ws_holder: dict[str, web.WebSocketResponse] = {}
    search_ws_holder: dict[str, web.WebSocketResponse] = {}
    control_ready = asyncio.Event()

    # Mock Protect Control WSS (:7442) — simulates Protect 7.3 device-service (no ucp4 subprotocol)
    async def ws_control(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if request.headers.get("x-token") == "test-adopt-token" or request.headers.get("x-adopted") == "true":
            control_ws_holder["ws"] = ws
            async for frame in ws:
                if frame.type == aiohttp.WSMsgType.BINARY:
                    msg = decode_message(frame.data)
                    if msg.header.get("action") == "timeSync":
                        t0 = msg.body["t0"]
                        await ws.send_bytes(
                            make_response(msg.header["id"], {"t0": t0, "t1": t0 + 1, "t2": t0 + 2})
                        )
                        control_ready.set()
                    elif msg.header.get("type") == "response":
                        control_ws_holder[f"resp:{msg.header['id']}"] = msg  # type: ignore[assignment]
        else:
            await ws.close(code=1008, message=b"Not adopted yet")
        return ws

    # Mock Protect Search WSS (:7443)
    async def ws_search(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("ucp4",))
        await ws.prepare(request)
        search_ws_holder["ws"] = ws
        search_ready.set()
        async for frame in ws:
            if frame.type == aiohttp.WSMsgType.BINARY:
                msg = decode_message(frame.data)
                if msg.header.get("type") == "response":
                    search_ws_holder[f"resp:{msg.header['id']}"] = msg  # type: ignore[assignment]
        return ws

    # Mock Protect Media & Callback HTTPS (:7444)
    async def media_export(request: web.Request) -> web.Response:
        assert request.query.get("format") == "mp4"
        return web.Response(body=mp4_bytes, content_type="video/mp4")

    async def ram_callback(request: web.Request) -> web.Response:
        reader = await request.multipart()
        parts: dict[str, bytes] = {}
        while True:
            part = await reader.next()
            if part is None:
                break
            parts[part.name] = await part.read()
        assert "ram" in parts
        received_ram.append(json.loads(parts["ram"].decode("utf-8")))
        ram_event.set()
        return web.json_response({"ok": True})

    async def camera_upload(request: web.Request) -> web.Response:
        # Protect 7.3.74 uses strict header equality === "application/json"
        assert request.headers.get("Content-Type") == "application/json"
        received_on_demand.append(await request.json())
        on_demand_event.set()
        return web.json_response({"success": True})

    # Mock Webhook receiver
    async def webhook_rx(request: web.Request) -> web.Response:
        received_webhooks.append(await request.json())
        webhook_event.set()
        return web.json_response({"ok": True})

    ctrl_app = web.Application()
    ctrl_app.router.add_get("/", ws_control)
    srch_app = web.Application()
    srch_app.router.add_get("/wss/nl-search/v1", ws_search)
    media_app = web.Application()
    media_app.router.add_get("/internal/aiprocessors/video/export", media_export)
    media_app.router.add_post("/internal/aiprocessors/recognize-anything", ram_callback)
    media_app.router.add_post("/internal/camera-upload/{token}", camera_upload)
    hook_app = web.Application()
    hook_app.router.add_post("/hook", webhook_rx)

    runners = []
    for app, port, use_ssl in (
        (ctrl_app, control_port, ctrl_ssl),
        (srch_app, search_port, ctrl_ssl),
        (media_app, media_port, ctrl_ssl),
        (hook_app, webhook_port, None),
    ):
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port, ssl_context=use_ssl).start()
        runners.append(runner)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = control_port
    cfg.controller.search_port = search_port
    cfg.controller.media_port = media_port
    cfg.controller.control_fingerprint = ctrl_fp
    cfg.controller.search_fingerprint = ctrl_fp
    cfg.device.bind_host = "127.0.0.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.device.mgmt_port = mgmt_port
    cfg.device.discovery_enabled = False
    cfg.notifier.webhook_url = f"http://127.0.0.1:{webhook_port}/hook"
    cfg.web.bind_host = "127.0.0.1"
    cfg.web.port = _free_port()
    from keystone.config import CameraContextConfig

    cfg.cameras = {
        "cam_yard_1": CameraContextConfig(
            name="Yard",
            hint="House on the left; uphill driveway exits toward the gate.",
        ),
        "cam_gate_2": CameraContextConfig(
            name="Gate",
            hint="Bottom leads to house; top is the street.",
        ),
    }

    runtime = KeystoneRuntime(cfg, embedder=_FakeEmbedder(), vision=_FakeVision())
    await runtime.start()

    try:
        # 1. Adopt via HTTPS POST /api/adopt
        insecure_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        insecure_ctx.check_hostname = False
        insecure_ctx.verify_mode = ssl.CERT_NONE
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=insecure_ctx)) as sess:
            async with sess.get(f"https://127.0.0.1:{mgmt_port}/api/info") as r:
                assert r.status == 200
                info = await r.json()
                assert info["type"] == "UP-AI-KEY"
                assert info["featureFlags"]["supportAiSummary"]["enabled"] is True

            async with sess.post(
                f"https://127.0.0.1:{mgmt_port}/api/adopt",
                json={
                    "username": "ubnt",
                    "password": "ubnt",
                    "protocol": "wss",
                    "mode": 0,
                    "token": "test-adopt-token",
                    "hosts": [f"127.0.0.1:{control_port}"],
                },
            ) as r:
                assert r.status == 200

        # 2. Wait for adoption timeSync + Find Anything search WSS handshake
        await asyncio.wait_for(control_ready.wait(), timeout=10)
        await asyncio.wait_for(search_ready.wait(), timeout=10)
        assert runtime.store.adopted is True

        # 3. Dispatch recognizeKeyFrames from mock Protect
        ws = control_ws_holder["ws"]
        req_id, frame = make_request(
            "recognizeKeyFrames",
            {
                "camera": "cam_yard_1",
                "event": "evt_12345",
                "ramType": "video",
                "postVLM": True,
                "channel": 0,
                "type": "rotating",
                "mute": True,
                "format": "ubv",
                "createEvent": False,
                "start": 1000,
                "end": 3000,
                "keyMoments": [1500],
                "reqUrl": "/internal/aiprocessors/video/export?camera=cam_yard_1&start=1000&end=3000&format=ubv&mute=true",
                "resUrl": "/internal/aiprocessors/recognize-anything",
                "thumbnailMeta": [
                    {
                        "ts": 1500,
                        "roi": [
                            {"trackerId": 42, "coord": [100, 100, 500, 400], "objectType": "vehicle", "confidence": 0.95}
                        ],
                    }
                ],
            },
        )
        await ws.send_bytes(frame)

        # Wait for full RAM callback + rich webhook
        await asyncio.wait_for(ram_event.wait(), timeout=15)
        await asyncio.wait_for(webhook_event.wait(), timeout=10)

        ram = received_ram[0]
        assert ram["cameraId"] == "cam_yard_1"
        assert ram["eventId"] == "evt_12345"
        assert "Red Tesla Model Y" in ram["description"]
        assert ram["keyMomentsTags"][0]["keyMomentMs"] == 1500
        assert runtime.vision.calls[0][0] == 3
        assert runtime.vision.calls[0][1] is False
        assert runtime.vision.calls[0][4] == []
        assert "Camera layout (Yard): House on the left; uphill driveway exits toward the gate." in runtime.vision.calls[0][3]
        assert len(ram["thumbnailTags"]) == 1
        assert ram["thumbnailTags"][0]["trackerID"] == 42
        assert len(ram["thumbnailTags"][0]["imgEmbed"]) == CLIP_DIM
        tags_sent = {t["tag"] for t in ram["thumbnailTags"][0]["tags"]}
        assert {"vehicle", "red", "tesla", "suv"} <= tags_sent

        assert received_webhooks[0]["description"] == "Red Tesla Model Y parked in the driveway."
        assert "tesla" in received_webhooks[0]["tags"]

        # 4. Run Find Anything NL_PARSE query over :7443
        sws = search_ws_holder["ws"]
        s_req_id, s_frame = make_request(
            "NL_PARSE",
            {"querySentence": "red tesla today", "model": CLIP_MODEL_NAME},
        )
        await sws.send_bytes(s_frame)
        for _ in range(40):
            if f"resp:{s_req_id}" in search_ws_holder:
                break
            await asyncio.sleep(0.05)
        s_resp = search_ws_holder[f"resp:{s_req_id}"]
        assert s_resp.header["errorCode"] == 0
        assert len(s_resp.body["txtEmbed"]) == CLIP_DIM
        assert s_resp.body["objectTypes"] == ["vehicle"]
        assert s_resp.body["timeTag"] == "today"
        q_tags = {t for entry in s_resp.body["keyTags"] for t in entry["tags"]}
        assert {"red", "tesla"} <= q_tags

        # 5. Dispatch on-demand AI Summary on a second camera within 90s — verifies both
        # per-camera layout hint AND CLIP-verified cross-camera context flow into on-demand too.
        _, od_frame = make_request(
            "RequestAI",
            {
                "targetUri": ":7968/on_demand_inference",
                "timeoutMs": 15000,
                "resUrl": f"https://127.0.0.1:{media_port}/internal/camera-upload/testtoken123",
                "payload": {
                    "cameraId": "cam_gate_2",
                    "eventId": "evt_ondemand_1",
                    "videoUrl": "/internal/aiprocessors/video/export?camera=cam_gate_2&channel=0&type=rotating&mute=true&format=ubv&createEvent=false&event=evt_ondemand_1&start=15000&end=18000",
                    "timestamp": 16500,
                },
            },
        )
        await ws.send_bytes(od_frame)
        await asyncio.wait_for(on_demand_event.wait(), timeout=15)
        assert received_on_demand[0] == {"description": "Red Tesla Model Y parked in the driveway."}
        assert "Camera layout (Gate): Bottom leads to house; top is the street." in runtime.vision.calls[1][3]
        assert 'Related sighting on Yard' in runtime.vision.calls[1][3]

        assert runtime.worker is not None
        await asyncio.wait_for(runtime.worker._queue.join(), timeout=5)

        # Recreate the entire runtime with the same state directory. No new jobs
        # have arrived, so these records can only come from the previous run.
        await runtime.stop()
        runtime = KeystoneRuntime(cfg, embedder=_FakeEmbedder(), vision=_FakeVision())
        await runtime.start()
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{cfg.web.port}/api/history?range=1h") as response:
                assert response.status == 200
                history = await response.json()
        captions = {item.get("eventId"): item for item in history["items"] if item["kind"] == "caption"}
        assert captions["evt_12345"]["description"] == received_webhooks[0]["description"]
        assert captions["evt_12345"]["timestamp"] > 0
        assert captions["evt_ondemand_1"]["cameraName"] == "Gate"
    finally:
        await runtime.stop()
        for runner in runners:
            await runner.cleanup()


async def test_runtime_drains_search_when_adoption_finishes_during_shutdown(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.bind_host = "127.0.0.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.device.mgmt_port = 0
    cfg.device.discovery_enabled = False
    cfg.device.mgmt_use_tls = False
    cfg.web.enabled = False
    cfg.aiport.enabled = False
    opened = asyncio.Event()
    active_searches = 0

    async def hold_control(service):
        await asyncio.Future()

    async def hold_search(service):
        nonlocal active_searches
        active_searches += 1
        opened.set()
        try:
            await asyncio.Future()
        finally:
            active_searches -= 1

    monkeypatch.setattr("keystone.app.load_or_pin_fingerprint", lambda *args, **kwargs: ("ab" * 32, True))
    monkeypatch.setattr("keystone.app.ControlService._run_loop", hold_control)
    monkeypatch.setattr("keystone.app.SearchService._connect_once", hold_search)
    embedder = _FakeEmbedder()
    runtime = KeystoneRuntime(cfg, embedder=embedder, vision=_FakeVision())
    await runtime.start()
    control, search = runtime.control, runtime.search
    assert control is not None and search is not None
    original_stop = control.stop
    queued_callback = control.on_adopted
    real_search_start = search.start
    real_search_stop = search.stop
    shutdown_starts = []
    control_drained_before_search = []
    embedder_closed_with_search = []
    runtime.store.state["management"] = {"token": "test-adopt-token"}
    control._pending_token = "test-adopt-token"
    control._time_sync_id = "test-adopt-time-sync"

    async def adopt_while_stopping():
        await control._handle_response({"id": "test-adopt-time-sync", "errorCode": 0}, {})
        if queued_callback is not None:
            await queued_callback()
        await original_stop()

    async def track_search_start():
        shutdown_starts.append(True)
        await real_search_start()

    async def track_search_stop():
        control_drained_before_search.append(control._task is None)
        await real_search_stop()

    async def close_embedder():
        embedder_closed_with_search.append(
            active_searches > 0 or search._task is not None or control._task is not None
        )

    monkeypatch.setattr(search, "start", track_search_start)
    monkeypatch.setattr(search, "stop", track_search_stop)
    monkeypatch.setattr(control, "stop", adopt_while_stopping)
    monkeypatch.setattr(embedder, "close", close_embedder)
    try:
        await asyncio.wait_for(runtime.stop(), 3)
        assert embedder_closed_with_search == [False]
        assert shutdown_starts == []
        assert control_drained_before_search == [True]
        assert runtime.store.adopted
        assert active_searches == 0
    finally:
        await search.stop()

    # A new runtime should still connect using the adoption persisted during shutdown.
    opened.clear()
    restarted = KeystoneRuntime(cfg, embedder=_FakeEmbedder(), vision=_FakeVision())
    await restarted.start()
    try:
        await asyncio.wait_for(opened.wait(), 2)
        assert active_searches == 1
    finally:
        await restarted.stop()
    assert active_searches == 0
