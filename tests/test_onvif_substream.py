"""Tests for ONVIF sub-stream discovery and AI Port substream relay routing."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from aiohttp import web

from keystone.aiport import AiPortService, PairedCameraState
from keystone.config import Config
from keystone.onvif_substream import (
    OnvifProfile,
    OnvifSubstream,
    discover_onvif_substream,
    select_substream_profiles,
)


class _DummyDetector:
    provider = "CPUExecutionProvider"


def test_select_substream_profiles_prefers_best_h264_up_to_720p():
    profiles = [
        OnvifProfile("p1", "H264", 3840, 2160, 15, 8192),
        OnvifProfile("p_hevc", "H265", 1280, 720, 15, 512),
        OnvifProfile("p2", "H264", 1280, 720, 10, 1024),
        OnvifProfile("p3", "H264", 640, 360, 10, 384),
        OnvifProfile("p_mjpeg", "JPEG", 640, 480, 5, 500),
    ]
    selected = select_substream_profiles(profiles, main_width=3840)
    assert [p.token for p in selected] == ["p2", "p3"]


def test_select_substream_profiles_falls_back_to_1080p_if_no_720p():
    profiles = [
        OnvifProfile("p1", "H264", 3840, 2160, 15, 8192),
        OnvifProfile("p2", "H264", 1920, 1080, 15, 2048),
    ]
    selected = select_substream_profiles(profiles, main_width=3840)
    assert [p.token for p in selected] == ["p2"]


def test_select_substream_profiles_empty_when_no_smaller_h264():
    profiles = [
        OnvifProfile("p1", "H264", 1920, 1080, 25, 4096),
        OnvifProfile("p2", "H265", 640, 360, 10, 256),
    ]
    assert select_substream_profiles(profiles, main_width=1920) == []


async def test_discover_onvif_substream_http_digest_and_xaddr_rewrite():
    realm = "cam-realm"
    nonce = "deadbeef1234"
    expected_user = "camuser"
    expected_pass = "s3cr3t!"
    seen_auth: list[str] = []

    def _check_digest(auth: str, uri: str) -> bool:
        if not auth.startswith("Digest "):
            return False
        ha1 = hashlib.md5(f"{expected_user}:{realm}:{expected_pass}".encode()).hexdigest()
        ha2 = hashlib.md5(f"POST:{uri}".encode()).hexdigest()
        # Extract cnonce and response
        import re

        m_cnonce = re.search(r'cnonce="([^"]+)"', auth)
        m_resp = re.search(r'response="([^"]+)"', auth)
        if not m_cnonce or not m_resp:
            return False
        expected = hashlib.md5(
            f"{ha1}:{nonce}:00000001:{m_cnonce.group(1)}:auth:{ha2}".encode()
        ).hexdigest()
        return m_resp.group(1) == expected

    async def handle_device(request: web.Request) -> web.Response:
        # Deliberately return a bogus internal IP in XAddr to test host rewriting.
        xml = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            "<s:Body><GetCapabilitiesResponse><Capabilities>"
            f"<Media><XAddr>http://198.51.100.99:{request.url.port}/onvif/media</XAddr></Media>"
            "</Capabilities></GetCapabilitiesResponse></s:Body></s:Envelope>"
        )
        return web.Response(text=xml, content_type="application/soap+xml")

    async def handle_media(request: web.Request) -> web.Response:
        auth = request.headers.get("Authorization", "")
        if not _check_digest(auth, request.path):
            return web.Response(
                status=401,
                headers={"WWW-Authenticate": f'Digest realm="{realm}", nonce="{nonce}", qop="auth"'},
            )
        seen_auth.append(auth)
        body = await request.text()
        if "GetProfiles" in body:
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetProfilesResponse>"
                '<Profiles token="media_profile1"><VideoEncoderConfiguration>'
                "<Encoding>H264</Encoding><Resolution><Width>3840</Width><Height>2160</Height></Resolution>"
                "<RateControl><FrameRateLimit>15</FrameRateLimit><BitrateLimit>8192</BitrateLimit></RateControl>"
                "</VideoEncoderConfiguration></Profiles>"
                '<Profiles token="media_profile2"><VideoEncoderConfiguration>'
                "<Encoding>H264</Encoding><Resolution><Width>1280</Width><Height>720</Height></Resolution>"
                "<RateControl><FrameRateLimit>10</FrameRateLimit><BitrateLimit>1024</BitrateLimit></RateControl>"
                "</VideoEncoderConfiguration></Profiles>"
                '<Profiles token="media_profile3"><VideoEncoderConfiguration>'
                "<Encoding>H264</Encoding><Resolution><Width>640</Width><Height>360</Height></Resolution>"
                "<RateControl><FrameRateLimit>10</FrameRateLimit><BitrateLimit>384</BitrateLimit></RateControl>"
                "</VideoEncoderConfiguration></Profiles>"
                "</GetProfilesResponse></s:Body></s:Envelope>"
            )
            return web.Response(text=xml, content_type="application/soap+xml")
        if "media_profile2" in body:
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetStreamUriResponse><MediaUri>"
                "<Uri>rtsp://198.51.100.99/media/video2</Uri>"
                "</MediaUri></GetStreamUriResponse></s:Body></s:Envelope>"
            )
            return web.Response(text=xml, content_type="application/soap+xml")
        return web.Response(status=400)

    app = web.Application()
    app.router.add_post("/onvif/device_service", handle_device)
    app.router.add_post("/onvif/media", handle_media)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        sub = await discover_onvif_substream(
            f"rtsp://{expected_user}:s3cr3t%21@127.0.0.1:554/media/video1",
            main_width=3840,
            ports=(port,),
        )
        assert sub is not None
        assert sub.profile_token == "media_profile2"
        assert (sub.width, sub.height, sub.fps, sub.bitrate_kbps) == (1280, 720, 10, 1024)
        assert sub.url == f"rtsp://{expected_user}:s3cr3t%21@127.0.0.1:554/media/video2"
        assert len(seen_auth) == 2
    finally:
        await runner.cleanup()


async def test_discover_onvif_substream_wsse_fallback():
    seen_wsse: list[bool] = []

    async def handle_device(request: web.Request) -> web.Response:
        body = await request.text()
        if "GetSystemDateAndTime" in body:
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetSystemDateAndTimeResponse><SystemDateAndTime><UTCDateTime>"
                "<Time><Hour>12</Hour><Minute>30</Minute><Second>0</Second></Time>"
                "<Date><Year>2026</Year><Month>6</Month><Day>15</Day></Date>"
                "</UTCDateTime></SystemDateAndTime></GetSystemDateAndTimeResponse></s:Body></s:Envelope>"
            )
            return web.Response(text=xml, content_type="application/soap+xml")
        xml = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            "<s:Body><GetCapabilitiesResponse><Capabilities>"
            f"<Media><XAddr>http://127.0.0.1:{request.url.port}/onvif/media</XAddr></Media>"
            "</Capabilities></GetCapabilitiesResponse></s:Body></s:Envelope>"
        )
        return web.Response(text=xml, content_type="application/soap+xml")

    async def handle_media(request: web.Request) -> web.Response:
        body = await request.text()
        has_wsse = "PasswordDigest" in body and "2026-06-15T12:30:00Z" in body
        seen_wsse.append(has_wsse)
        if not has_wsse:
            return web.Response(status=400, text="NotAuthorized")
        if "GetProfiles" in body:
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetProfilesResponse>"
                '<Profiles token="main"><VideoEncoderConfiguration>'
                "<Encoding>H264</Encoding><Resolution><Width>2560</Width><Height>1440</Height></Resolution>"
                "</VideoEncoderConfiguration></Profiles>"
                '<Profiles token="sub"><VideoEncoderConfiguration>'
                "<Encoding>H264</Encoding><Resolution><Width>640</Width><Height>360</Height></Resolution>"
                "<RateControl><FrameRateLimit>15</FrameRateLimit><BitrateLimit>512</BitrateLimit></RateControl>"
                "</VideoEncoderConfiguration></Profiles>"
                "</GetProfilesResponse></s:Body></s:Envelope>"
            )
            return web.Response(text=xml, content_type="application/soap+xml")
        xml = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            "<s:Body><GetStreamUriResponse><MediaUri>"
            "<Uri>rtsp://127.0.0.1/h264Preview_01_sub</Uri>"
            "</MediaUri></GetStreamUriResponse></s:Body></s:Envelope>"
        )
        return web.Response(text=xml, content_type="application/soap+xml")

    app = web.Application()
    app.router.add_post("/onvif/device_service", handle_device)
    app.router.add_post("/onvif/media", handle_media)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        sub = await discover_onvif_substream(
            "rtsp://admin:pass@127.0.0.1/h264Preview_01_main",
            main_width=2560,
            ports=(port,),
        )
        assert sub is not None
        assert sub.url == "rtsp://admin:pass@127.0.0.1/h264Preview_01_sub"
        assert (sub.width, sub.height) == (640, 360)
        assert seen_wsse == [False, True, True]
    finally:
        await runner.cleanup()


async def test_aiport_routes_video2_video3_to_discovered_substream_and_migrates(
    tmp_path: Path, monkeypatch
):
    """Late ONVIF substream discovery migrates video2/video3 off the main relay cleanly."""
    gate = asyncio.Event()

    async def fake_discover(stream_url: str, *, main_width: int = 0) -> OnvifSubstream | None:
        await gate.wait()
        return OnvifSubstream(
            url=stream_url.replace("video1", "video2"),
            profile_token="media_profile2",
            width=1280,
            height=720,
            fps=10,
            bitrate_kbps=1024,
        )

    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", fake_discover)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda self, cam: None)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_DummyDetector())  # type: ignore[arg-type]

    try:
        await svc._handle_onvif_stream_control(
            {
                "deviceID": "CAM_SUB",
                "streamUrl": "rtsp://127.0.0.1/media/video1",
                "width": 3840,
                "height": 2160,
                "fps": 15,
                "audio": True,
            }
        )
        cam = svc._cameras["CAM_SUB"]
        assert cam.substream_task is not None

        # Protect opens all 3 channels before substream discovery completes -> start on main relay.
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_SUB",
                "video": {
                    "video1": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "s_high"},
                        }
                    },
                    "video2": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "s_med"},
                        }
                    },
                    "video3": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "s_low"},
                        }
                    },
                },
            }
        )
        assert cam.relay is not None
        assert set(cam.relay.active_channels) == {"video1", "video2", "video3"}
        assert cam.substream_relay is None

        # Let discovery finish -> video2 and video3 migrate to substream_relay.
        gate.set()
        await cam.substream_task
        assert cam.substream_relay is not None
        assert cam.substream_relay.rtsp_url == "rtsp://127.0.0.1/media/video2"
        assert cam.relay.active_channels == ["video1"]
        assert set(cam.substream_relay.active_channels) == {"video2", "video3"}

        # Status merges both relays' channels and bytesSent.
        cam.relay.running = True
        cam.relay.bytes_sent = 1000
        cam.substream_relay.running = True
        cam.substream_relay.bytes_sent = 250
        st = svc.status()["pairedCameras"][0]
        assert st["relayRunning"] is True
        assert st["substreamActive"] is True
        assert st["bytesSent"] == 1250
        assert set(st["channels"].keys()) == {"video1", "video2", "video3"}

        # Closing video2 leaves video3 on substream_relay; closing video3 stops substream_relay only.
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_SUB",
                "video": {"video2": {"avSerializer": {"destinations": ["file:///dev/null"]}}},
            }
        )
        assert cam.substream_relay is not None
        assert cam.substream_relay.active_channels == ["video3"]

        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_SUB",
                "video": {"video3": {"avSerializer": {"destinations": ["file:///dev/null"]}}},
            }
        )
        assert cam.substream_relay is None
        assert cam.relay is not None
        assert cam.relay.active_channels == ["video1"]
    finally:
        await svc._stop_camera_pipelines(svc._cameras["CAM_SUB"])


async def test_ui_stream_control_skips_onvif_substream_discovery(tmp_path: Path, monkeypatch):
    called = False

    async def fake_discover(stream_url: str, *, main_width: int = 0):
        nonlocal called
        called = True
        return None

    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", fake_discover)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda self, cam: None)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_DummyDetector())  # type: ignore[arg-type]

    try:
        await svc._handle_ui_stream_control(
            {
                "deviceID": "CAM_UI",
                "ip": "127.0.0.1",
                "port": 7447,
                "uri": "token123",
                "width": 1920,
                "height": 1080,
                "fps": 25,
            }
        )
        cam = svc._cameras["CAM_UI"]
        assert cam.substream_task is None
        assert not called
    finally:
        await svc._stop_camera_pipelines(svc._cameras["CAM_UI"])


async def test_substream_discovery_disabled_in_config(tmp_path: Path, monkeypatch):
    called = False

    async def fake_discover(stream_url: str, *, main_width: int = 0):
        nonlocal called
        called = True
        return None

    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", fake_discover)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda self, cam: None)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.substream_discovery = False
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_DummyDetector())  # type: ignore[arg-type]

    try:
        await svc._handle_onvif_stream_control(
            {
                "deviceID": "CAM_OFF",
                "streamUrl": "rtsp://127.0.0.1/media/video1",
                "width": 3840,
                "height": 2160,
                "fps": 15,
            }
        )
        cam = svc._cameras["CAM_OFF"]
        assert isinstance(cam, PairedCameraState)
        assert cam.substream_task is None
        assert not called
    finally:
        await svc._stop_camera_pipelines(svc._cameras["CAM_OFF"])
