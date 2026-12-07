"""Tests for ONVIF sub-stream discovery and AI Port substream relay routing."""

from __future__ import annotations

import asyncio
import hashlib
import re
import urllib.parse
from pathlib import Path

from aiohttp import web

from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_flv import FlvStreamRelay, build_flv_tag
from keystone.config import Config
from keystone.onvif_substream import (
    _MAX_SOAP_RESPONSE_BYTES,
    OnvifProfile,
    OnvifSubstream,
    _build_rtsp_url,
    _normalize_endpoint_url,
    _same_stream_target,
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


def test_url_helpers_enforce_tls_ports_params_and_credential_boundaries():
    # Implicit https:// defaults to 443, not fallback port 80; malformed port returns None.
    assert _normalize_endpoint_url("https://198.51.100.9/onvif/media", "192.0.2.10", 80) == (
        "https://192.0.2.10:443/onvif/media"
    )
    assert _normalize_endpoint_url("http://198.51.100.9:badport/onvif/media", "192.0.2.10", 80) is None
    assert _normalize_endpoint_url(
        "http://198.51.100.9/onvif/media", "192.0.2.10", 443, require_https=True
    ) is None

    # rtsps:// must never downgrade to plaintext rtsp://.
    main_rtsps = urllib.parse.urlparse("rtsps://admin:pw@192.0.2.10:7441/main")
    assert _build_rtsp_url("rtsp://192.0.2.10:554/sub", main_rtsps) is None
    assert _build_rtsp_url("rtsps://192.0.2.10:7441/sub", main_rtsps) == (
        "rtsps://admin:pw@192.0.2.10:7441/sub"
    )

    # Credentials are NOT inherited across different RTSP ports.
    main_rtsp = urllib.parse.urlparse("rtsp://admin:pw@192.0.2.10:554/main")
    assert _build_rtsp_url("rtsp://192.0.2.10:8554/sub", main_rtsp) == (
        "rtsp://192.0.2.10:8554/sub"
    )
    assert _build_rtsp_url("rtsp://192.0.2.10:bad/sub", main_rtsp) is None

    # _same_stream_target distinguishes URL params and effective ports.
    assert not _same_stream_target("rtsp://192.0.2.10/cam;mode=main", "rtsp://192.0.2.10/cam;mode=sub")
    assert not _same_stream_target("rtsp://192.0.2.10:554/cam", "rtsp://192.0.2.10:8554/cam")
    assert _same_stream_target("rtsp://192.0.2.10/cam", "rtsp://192.0.2.10:554/cam")


async def test_discover_onvif_substream_http_digest_nc_and_xaddr_rewrite():
    realm = "cam-realm"
    nonce = "deadbeef1234"
    expected_user = "camuser"
    expected_pass = "s3cr3t!"
    seen_ncs: list[str] = []

    def _check_digest(auth: str, uri: str) -> bool:
        if not auth.startswith("Digest "):
            return False
        ha1 = hashlib.md5(f"{expected_user}:{realm}:{expected_pass}".encode()).hexdigest()
        ha2 = hashlib.md5(f"POST:{uri}".encode()).hexdigest()
        m_nc = re.search(r"nc=([0-9a-f]+)", auth)
        m_cnonce = re.search(r'cnonce="([^"]+)"', auth)
        m_resp = re.search(r'response="([^"]+)"', auth)
        if not m_nc or not m_cnonce or not m_resp:
            return False
        expected = hashlib.md5(
            f"{ha1}:{nonce}:{m_nc.group(1)}:{m_cnonce.group(1)}:auth:{ha2}".encode()
        ).hexdigest()
        if m_resp.group(1) != expected:
            return False
        seen_ncs.append(m_nc.group(1))
        return True

    async def handle_device(request: web.Request) -> web.Response:
        body = await request.text()
        if "GetServices" in body:
            return web.Response(status=400, text="not supported")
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
            # Return both Basic and Digest challenges to verify Digest is preferred.
            resp = web.Response(status=401)
            resp.headers.add("WWW-Authenticate", f'Basic realm="{realm}"')
            resp.headers.add("WWW-Authenticate", f'Digest realm="{realm}", nonce="{nonce}", qop="auth"')
            return resp
        body = await request.text()
        if "GetProfiles" in body:
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetProfilesResponse>"
                '<Profiles token="media_profile1"><VideoSourceConfiguration><SourceToken>src0</SourceToken></VideoSourceConfiguration>'
                "<VideoEncoderConfiguration><Encoding>H264</Encoding><Resolution><Width>3840</Width><Height>2160</Height></Resolution>"
                "<RateControl><FrameRateLimit>15</FrameRateLimit><BitrateLimit>8192</BitrateLimit></RateControl>"
                "</VideoEncoderConfiguration></Profiles>"
                '<Profiles token="media_profile2"><VideoSourceConfiguration><SourceToken>src0</SourceToken></VideoSourceConfiguration>'
                "<VideoEncoderConfiguration><Encoding>H264</Encoding><Resolution><Width>1280</Width><Height>720</Height></Resolution>"
                "<RateControl><FrameRateLimit>10</FrameRateLimit><BitrateLimit>1024</BitrateLimit></RateControl>"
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
        # Reused nonce must increment nc monotonically.
        assert seen_ncs == ["00000001", "00000002"]
    finally:
        await runner.cleanup()


async def test_discover_onvif_substream_wsse_fallback_and_no_basic_leak():
    seen_wsse: list[bool] = []
    seen_basic = False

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
        nonlocal seen_basic
        if request.headers.get("Authorization", "").lower().startswith("basic "):
            seen_basic = True
        body = await request.text()
        has_wsse = "PasswordDigest" in body and "2026-06-15T12:30:00Z" in body
        seen_wsse.append(has_wsse)
        if not has_wsse:
            # Offer Basic-only 401 -> must NOT send plaintext Basic auth; must fall back to WSSE.
            return web.Response(status=401, headers={"WWW-Authenticate": 'Basic realm="cam"'})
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
        assert not seen_basic
        assert sub.url == "rtsp://admin:pass@127.0.0.1/h264Preview_01_sub"
        assert (sub.width, sub.height) == (640, 360)
        assert seen_wsse == [False, True, True]
    finally:
        await runner.cleanup()


async def test_discover_onvif_substream_media2_and_port_fallback():
    """Non-ONVIF HTML/404/redirect on first port continues to second port; Media2 GetServices works."""
    redirect_followed = False

    async def handle_non_onvif(request: web.Request) -> web.Response:
        return web.Response(status=307, headers={"Location": f"http://127.0.0.1:{request.url.port}/trap"})

    async def handle_trap(request: web.Request) -> web.Response:
        nonlocal redirect_followed
        redirect_followed = True
        return web.Response(status=200, text="trapped")

    async def handle_device_m2(request: web.Request) -> web.Response:
        body = await request.text()
        if "GetServices" in body:
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetServicesResponse><Service>"
                "<Namespace>http://www.onvif.org/ver20/media/wsdl</Namespace>"
                f"<XAddr>http://127.0.0.1:{request.url.port}/onvif/media2_service</XAddr>"
                "</Service></GetServicesResponse></s:Body></s:Envelope>"
            )
            return web.Response(text=xml, content_type="application/soap+xml")
        return web.Response(status=404)

    async def handle_media2(request: web.Request) -> web.Response:
        body = await request.text()
        if "GetProfiles" in body:
            # Per ONVIF Media2 §5.1.2, require Type elements before returning configs.
            assert "<Type>VideoSource</Type>" in body and "<Type>VideoEncoder</Type>" in body
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetProfilesResponse>"
                '<Profiles token="m2_main"><Configurations>'
                '<VideoSource token="vs1"><SourceToken>src1</SourceToken></VideoSource>'
                '<VideoEncoder><Encoding>H264</Encoding><Resolution><Width>3840</Width><Height>2160</Height></Resolution>'
                "<RateControl><FrameRateLimit>20</FrameRateLimit><BitrateLimit>6000</BitrateLimit></RateControl></VideoEncoder>"
                "</Configurations></Profiles>"
                '<Profiles token="m2_sub"><Configurations>'
                '<VideoSource token="vs1"><SourceToken>src1</SourceToken></VideoSource>'
                '<VideoEncoder><Encoding>H264</Encoding><Resolution><Width>1280</Width><Height>720</Height></Resolution>'
                "<RateControl><FrameRateLimit>12</FrameRateLimit><BitrateLimit>1000</BitrateLimit></RateControl></VideoEncoder>"
                "</Configurations></Profiles>"
                "</GetProfilesResponse></s:Body></s:Envelope>"
            )
            return web.Response(text=xml, content_type="application/soap+xml")
        if "GetStreamUri" in body and "<Protocol>RTSP</Protocol>" in body and "m2_sub" in body:
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetStreamUriResponse>"
                "<Uri>rtsp://127.0.0.1/stream_sub</Uri>"
                "</GetStreamUriResponse></s:Body></s:Envelope>"
            )
            return web.Response(text=xml, content_type="application/soap+xml")
        return web.Response(status=400)

    app1 = web.Application()
    app1.router.add_post("/onvif/device_service", handle_non_onvif)
    app1.router.add_post("/trap", handle_trap)
    r1 = web.AppRunner(app1)
    await r1.setup()
    s1 = web.TCPSite(r1, "127.0.0.1", 0)
    await s1.start()
    port1 = s1._server.sockets[0].getsockname()[1]

    app2 = web.Application()
    app2.router.add_post("/onvif/device_service", handle_device_m2)
    app2.router.add_post("/onvif/media2_service", handle_media2)
    r2 = web.AppRunner(app2)
    await r2.setup()
    s2 = web.TCPSite(r2, "127.0.0.1", 0)
    await s2.start()
    port2 = s2._server.sockets[0].getsockname()[1]

    try:
        sub = await discover_onvif_substream(
            "rtsp://admin:pw@127.0.0.1/stream_main",
            main_width=3840,
            ports=(port1, port2),
        )
        assert not redirect_followed
        assert sub is not None
        assert sub.profile_token == "m2_sub"
        assert sub.url == "rtsp://admin:pw@127.0.0.1/stream_sub"
        assert (sub.width, sub.height, sub.fps) == (1280, 720, 12)
    finally:
        await r1.cleanup()
        await r2.cleanup()


async def test_discover_onvif_substream_multisource_matches_only_paired_camera():
    """Multi-channel ONVIF NVR/dual-lens camera must match source token and refuse ambiguous matches."""
    uris = {
        "camA_main": "rtsp://127.0.0.1/ch1/main",
        "camA_sub": "rtsp://127.0.0.1/ch1/sub",
        "camB_main": "rtsp://127.0.0.1/ch2/main",
        "camB_sub": "rtsp://127.0.0.1/ch2/sub",
    }

    async def handle_device(request: web.Request) -> web.Response:
        xml = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            "<s:Body><GetServicesResponse><Service>"
            "<Namespace>http://www.onvif.org/ver10/media/wsdl</Namespace>"
            f"<XAddr>http://127.0.0.1:{request.url.port}/onvif/media</XAddr>"
            "</Service></GetServicesResponse></s:Body></s:Envelope>"
        )
        return web.Response(text=xml, content_type="application/soap+xml")

    async def handle_media(request: web.Request) -> web.Response:
        body = await request.text()
        if "GetProfiles" in body:
            # Give camB a higher-ranked 720p sub than camA's 640x360 sub to prove source filtering works.
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetProfilesResponse>"
                '<Profiles token="camA_main"><VideoSourceConfiguration><SourceToken>srcA</SourceToken></VideoSourceConfiguration>'
                "<VideoEncoderConfiguration><Encoding>H264</Encoding><Resolution><Width>3840</Width><Height>2160</Height></Resolution></VideoEncoderConfiguration></Profiles>"
                '<Profiles token="camA_sub"><VideoSourceConfiguration><SourceToken>srcA</SourceToken></VideoSourceConfiguration>'
                "<VideoEncoderConfiguration><Encoding>H264</Encoding><Resolution><Width>640</Width><Height>360</Height></Resolution></VideoEncoderConfiguration></Profiles>"
                '<Profiles token="camB_main"><VideoSourceConfiguration><SourceToken>srcB</SourceToken></VideoSourceConfiguration>'
                "<VideoEncoderConfiguration><Encoding>H264</Encoding><Resolution><Width>3840</Width><Height>2160</Height></Resolution></VideoEncoderConfiguration></Profiles>"
                '<Profiles token="camB_sub"><VideoSourceConfiguration><SourceToken>srcB</SourceToken></VideoSourceConfiguration>'
                "<VideoEncoderConfiguration><Encoding>H264</Encoding><Resolution><Width>1280</Width><Height>720</Height></Resolution></VideoEncoderConfiguration></Profiles>"
                "</GetProfilesResponse></s:Body></s:Envelope>"
            )
            return web.Response(text=xml, content_type="application/soap+xml")
        for tok, uri in uris.items():
            if f">{tok}<" in body:
                xml = (
                    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                    f"<s:Body><GetStreamUriResponse><MediaUri><Uri>{uri}</Uri></MediaUri></GetStreamUriResponse></s:Body></s:Envelope>"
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
        sub_a = await discover_onvif_substream(
            "rtsp://admin:pw@127.0.0.1/ch1/main", main_width=3840, ports=(port,)
        )
        assert sub_a is not None
        assert sub_a.profile_token == "camA_sub"
        assert sub_a.url == "rtsp://admin:pw@127.0.0.1/ch1/sub"

        # Unmatched paired URL on multi-source device -> must return None (never guess).
        sub_unknown = await discover_onvif_substream(
            "rtsp://admin:pw@127.0.0.1/ch9/main", main_width=3840, ports=(port,)
        )
        assert sub_unknown is None
    finally:
        await runner.cleanup()


async def test_discover_onvif_substream_caps_oversized_soap_response():
    async def handle_device(request: web.Request) -> web.Response:
        xml = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            "<s:Body><GetServicesResponse><Service>"
            "<Namespace>http://www.onvif.org/ver10/media/wsdl</Namespace>"
            f"<XAddr>http://127.0.0.1:{request.url.port}/onvif/media</XAddr>"
            "</Service></GetServicesResponse></s:Body></s:Envelope>"
        )
        return web.Response(text=xml, content_type="application/soap+xml")

    async def handle_huge_media(request: web.Request) -> web.Response:
        # Valid ONVIF XML padded past the 512 KiB cap so parsing would succeed without the cap.
        padding = "x" * (_MAX_SOAP_RESPONSE_BYTES + 1024)
        xml = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            f"<s:Body><!-- {padding} --><GetProfilesResponse>"
            '<Profiles token="p1"><VideoEncoderConfiguration>'
            "<Encoding>H264</Encoding><Resolution><Width>3840</Width><Height>2160</Height></Resolution>"
            "</VideoEncoderConfiguration></Profiles>"
            '<Profiles token="p2"><VideoEncoderConfiguration>'
            "<Encoding>H264</Encoding><Resolution><Width>1280</Width><Height>720</Height></Resolution>"
            "</VideoEncoderConfiguration></Profiles>"
            "</GetProfilesResponse></s:Body></s:Envelope>"
        )
        return web.Response(text=xml, content_type="application/soap+xml")

    app = web.Application()
    app.router.add_post("/onvif/device_service", handle_device)
    app.router.add_post("/onvif/media", handle_huge_media)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        sub = await discover_onvif_substream(
            "rtsp://127.0.0.1/main", main_width=3840, ports=(port,)
        )
        assert sub is None
    finally:
        await runner.cleanup()


async def test_discover_onvif_substream_reads_multi_chunk_soap_response():
    """Chunked SOAP responses spanning multiple TCP writes must be read to EOF before XML parsing."""

    async def handle_device(request: web.Request) -> web.StreamResponse:
        xml = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            "<s:Body><GetServicesResponse><Service>"
            "<Namespace>http://www.onvif.org/ver10/media/wsdl</Namespace>"
            f"<XAddr>http://127.0.0.1:{request.url.port}/onvif/media</XAddr>"
            "</Service></GetServicesResponse></s:Body></s:Envelope>"
        )
        return web.Response(text=xml, content_type="application/soap+xml")

    async def handle_media(request: web.Request) -> web.StreamResponse:
        body = await request.text()
        if "GetProfiles" in body:
            xml = (
                '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
                "<s:Body><GetProfilesResponse>"
                '<Profiles token="p1"><VideoEncoderConfiguration>'
                "<Encoding>H264</Encoding><Resolution><Width>3840</Width><Height>2160</Height></Resolution>"
                "</VideoEncoderConfiguration></Profiles>"
                '<Profiles token="p2"><VideoEncoderConfiguration>'
                "<Encoding>H264</Encoding><Resolution><Width>1280</Width><Height>720</Height></Resolution>"
                "</VideoEncoderConfiguration></Profiles>"
                "</GetProfilesResponse></s:Body></s:Envelope>"
            )
            resp = web.StreamResponse(status=200, headers={"Content-Type": "application/soap+xml"})
            await resp.prepare(request)
            mid = len(xml) // 2
            await resp.write(xml[:mid].encode())
            await asyncio.sleep(0.02)
            await resp.write(xml[mid:].encode())
            await resp.write_eof()
            return resp
        xml = (
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            "<s:Body><GetStreamUriResponse><MediaUri>"
            "<Uri>rtsp://127.0.0.1/sub</Uri>"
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
            "rtsp://127.0.0.1/main", main_width=3840, ports=(port,)
        )
        assert sub is not None
        assert sub.url == "rtsp://127.0.0.1/sub"
    finally:
        await runner.cleanup()


async def test_aiport_routes_video2_video3_after_probe_and_falls_back_on_runtime_failure(
    tmp_path: Path, monkeypatch
):
    """Substream only takes over after readiness probe; runtime unavailability restores cam.relay."""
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

    async def fake_ready(self: FlvStreamRelay, *, timeout: float = 15.0, max_failures: int = 2) -> bool:
        return True

    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", fake_discover)
    monkeypatch.setattr(FlvStreamRelay, "wait_until_ready", fake_ready)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda self, cam: None)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.camera_clock = "ALL"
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

        # Open all 3 channels before discovery completes -> start on main relay.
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

        # Let discovery + readiness probe finish -> video2/video3 migrate to substream_relay.
        gate.set()
        await cam.substream_task
        assert cam.substream_ready is True
        assert cam.substream_relay is not None
        assert cam.substream_relay._camera_clock_enabled is False
        assert cam.substream_relay.rtsp_url == "rtsp://127.0.0.1/media/video2"
        assert cam.relay.active_channels == ["video1"]
        assert set(cam.substream_relay.active_channels) == {"video2", "video3"}

        # Status merges channels and keeps bytesSent monotonic across substream stop/fallback.
        cam.relay.running = True
        cam.relay.bytes_sent = 1000
        cam.substream_relay.running = True
        cam.substream_relay.bytes_sent = 250
        st = svc.status()["pairedCameras"][0]
        assert (st["relayRunning"], st["substreamActive"], st["bytesSent"]) == (True, True, 1250)

        # Simulate runtime substream failure -> on_unavailable restores video2/video3 to cam.relay.
        assert cam.substream_relay._on_unavailable is not None
        cam.substream_relay._on_unavailable()
        assert cam.substream_fallback_task is not None
        await cam.substream_fallback_task
        assert cam.substream_relay is None
        assert cam.substream_ready is False
        assert cam.substream_url == ""
        assert set(cam.relay.active_channels) == {"video1", "video2", "video3"}
        # Cumulative substream bytes preserved so dashboard total never drops.
        assert svc.status()["pairedCameras"][0]["bytesSent"] == 1250
    finally:
        await svc._stop_camera_pipelines(svc._cameras["CAM_SUB"])


async def test_aiport_keeps_main_relay_when_substream_probe_fails(tmp_path: Path, monkeypatch):
    """If the discovered substream fails readiness probe, video2/video3 never leave cam.relay."""

    async def fake_discover(stream_url: str, *, main_width: int = 0) -> OnvifSubstream | None:
        return OnvifSubstream(
            url=stream_url.replace("video1", "video2"),
            profile_token="media_profile2",
            width=1280,
            height=720,
            fps=10,
            bitrate_kbps=1024,
        )

    async def fake_fail_ready(
        self: FlvStreamRelay, *, timeout: float = 15.0, max_failures: int = 2
    ) -> bool:
        self.last_error = "500 ServerInternal"
        return False

    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", fake_discover)
    monkeypatch.setattr(FlvStreamRelay, "wait_until_ready", fake_fail_ready)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda self, cam: None)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_DummyDetector())  # type: ignore[arg-type]

    try:
        await svc._handle_onvif_stream_control(
            {
                "deviceID": "CAM_FAIL",
                "streamUrl": "rtsp://127.0.0.1/media/video1",
                "width": 3840,
                "height": 2160,
                "fps": 15,
            }
        )
        cam = svc._cameras["CAM_FAIL"]
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_FAIL",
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
                },
            }
        )
        assert cam.substream_task is not None
        await cam.substream_task
        assert cam.substream_ready is False
        assert cam.substream_url == ""
        assert cam.substream_relay is None
        assert cam.relay is not None
        assert set(cam.relay.active_channels) == {"video1", "video2"}
    finally:
        await svc._stop_camera_pipelines(svc._cameras["CAM_FAIL"])


async def test_ui_stream_control_always_skips_onvif_substream_discovery(tmp_path: Path, monkeypatch):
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
        # Even if UiStreamControl carries streamUrl without ip/port/uri, skip ONVIF discovery.
        await svc._handle_ui_stream_control(
            {
                "deviceID": "CAM_UI",
                "streamUrl": "rtsp://127.0.0.1:7447/token123",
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


async def test_substream_discovery_yaml_string_coercion(tmp_path: Path, monkeypatch):
    called = False

    async def fake_discover(stream_url: str, *, main_width: int = 0):
        nonlocal called
        called = True
        return None

    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", fake_discover)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda self, cam: None)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.substream_discovery = "false"  # type: ignore[assignment]
    cfg.resolve_defaults()
    assert cfg.aiport.substream_discovery is False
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


async def test_flv_relay_wait_until_ready_fails_fast_and_fires_on_unavailable(tmp_path: Path):
    """A failing substream relay fails wait_until_ready quickly and invokes on_unavailable."""
    import stat
    import sys

    fake_ffmpeg = tmp_path / "fail_ffmpeg.py"
    fake_ffmpeg.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stderr.write('500 ServerInternal\\n')\nsys.exit(1)\n",
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IXUSR)

    unavailable_fired = asyncio.Event()
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="CAM_ERR",
        rtsp_url="rtsp://127.0.0.1/bad_sub",
        max_consecutive_failures=2,
        on_unavailable=unavailable_fired.set,
    )
    try:
        ready = await relay.wait_until_ready(timeout=5.0, max_failures=2)
        assert ready is False
        await asyncio.wait_for(unavailable_fired.wait(), timeout=2.0)
        assert relay.running is False
    finally:
        await relay.stop()


async def test_substream_probe_handoff_survives_change_video_settings_and_banks_bytes(
    tmp_path: Path, monkeypatch
):
    """Probe guard survives concurrent ChangeVideoSettings and closing video2/video3 keeps bytesSent monotonic."""
    probe_entered = asyncio.Event()
    release_probe = asyncio.Event()
    seen_timeouts: list[float] = []

    async def fake_discover(stream_url: str, *, main_width: int = 0) -> OnvifSubstream | None:
        return OnvifSubstream(
            url=stream_url.replace("video1", "video2"),
            profile_token="media_profile2",
            width=1280,
            height=720,
            fps=10,
            bitrate_kbps=1024,
        )

    async def fake_ready(
        self: FlvStreamRelay, *, timeout: float = 15.0, max_failures: int = 2
    ) -> bool:
        seen_timeouts.append(timeout)
        probe_entered.set()
        await release_probe.wait()
        return True

    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", fake_discover)
    monkeypatch.setattr(FlvStreamRelay, "wait_until_ready", fake_ready)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda self, cam: None)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.flv_audio_header_timeout = 20.0
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_DummyDetector())  # type: ignore[arg-type]

    try:
        await svc._handle_onvif_stream_control(
            {
                "deviceID": "CAM_HANDOFF",
                "streamUrl": "rtsp://127.0.0.1/media/video1",
                "width": 3840,
                "height": 2160,
                "fps": 15,
                "audio": True,
            }
        )
        cam = svc._cameras["CAM_HANDOFF"]
        assert cam.substream_task is not None

        # Wait until probe_relay is created and inside wait_until_ready(), then hold _cameras_lock
        # while wait_until_ready() returns True and run ChangeVideoSettings with 0 substream sinks.
        # hold_probe() must keep has_local_consumers True so ChangeVideoSettings does not tear down
        # probe_relay mid-handoff.
        await asyncio.wait_for(probe_entered.wait(), timeout=2.0)
        async with svc._cameras_lock:
            release_probe.set()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert cam.substream_relay is not None
            assert cam.substream_relay.has_local_consumers is True
            probe_relay = cam.substream_relay
            await svc._handle_change_video_settings(
                {
                    "deviceID": "CAM_HANDOFF",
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
            assert cam.substream_relay is probe_relay

        await cam.substream_task
        assert seen_timeouts == [25.0]
        assert cam.substream_ready is True
        assert cam.substream_relay is probe_relay
        assert cam.substream_relay.has_local_consumers is False
        assert set(cam.substream_relay.active_channels) == {"video2", "video3"}
        assert cam.relay is not None
        assert cam.relay.active_channels == ["video1"]

        # Closing video2 then video3 via /dev/null must bank substream bytes before remove_channel zeroes them.
        cam.relay.bytes_sent = 1000
        cam.substream_relay.bytes_sent = 400
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_HANDOFF",
                "video": {"video2": {"avSerializer": {"destinations": ["file:///dev/null"]}}},
            }
        )
        assert svc.status()["pairedCameras"][0]["bytesSent"] == 1400
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_HANDOFF",
                "video": {"video3": {"avSerializer": {"destinations": ["file:///dev/null"]}}},
            }
        )
        assert cam.substream_relay is None
        assert cam.substream_bytes_sent == 400
        assert svc.status()["pairedCameras"][0]["bytesSent"] == 1400
    finally:
        await svc._stop_camera_pipelines(svc._cameras["CAM_HANDOFF"])


async def test_flv_relay_audio_only_reconnects_still_trigger_on_unavailable(tmp_path: Path):
    """Audio-only FLV tags without AVC video must not reset consecutive failures."""
    import stat
    import sys

    aac_seq = build_flv_tag(0x08, b"\xaf\x00\x12\x10", 0, extended=False)
    aac_frame = build_flv_tag(0x08, b"\xaf\x01\xde\xad", 20, extended=False)
    fake_ffmpeg = tmp_path / "audio_only_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import sys",
                f"data = b'FLV\\x01\\x05\\x00\\x00\\x00\\x09\\x00\\x00\\x00\\x00' + {aac_seq!r} + {aac_frame!r}",
                "sys.stdout.buffer.write(data)",
                "sys.stdout.buffer.flush()",
                "sys.exit(1)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IXUSR)

    unavailable_fired = asyncio.Event()
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="CAM_AUDIO_ONLY",
        rtsp_url="rtsp://127.0.0.1/audio_only_sub",
        max_consecutive_failures=2,
        on_unavailable=unavailable_fired.set,
    )
    try:
        ready = await relay.wait_until_ready(timeout=5.0, max_failures=2)
        assert ready is False
        assert relay._stream_established is False
        await asyncio.wait_for(unavailable_fired.wait(), timeout=2.0)
        assert relay.unavailable is True
    finally:
        await relay.stop()
