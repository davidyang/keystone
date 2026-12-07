"""ONVIF sub-stream discovery for AI Port Medium/Low Protect channels.

Queries the camera's ONVIF Media service (``GetProfiles`` + ``GetStreamUri``) using the
host and credentials already present in the paired main RTSP URL so Protect's ``video2``
(Medium/live grid) and ``video3`` (Low) channels can relay a native lower-resolution H.264
sub-stream instead of duplicating the full main stream three times.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from xml.sax.saxutils import escape as _xml_escape

import aiohttp

_SOAP_ENV_NS = "http://www.w3.org/2003/05/soap-envelope"
_TDS_NS = "http://www.onvif.org/ver10/device/wsdl"
_TRT_NS = "http://www.onvif.org/ver10/media/wsdl"
_TR2_NS = "http://www.onvif.org/ver20/media/wsdl"
_TT_NS = "http://www.onvif.org/ver10/schema"

_SUBSTREAM_PREFERRED_MAX_WIDTH = 1280
_DEFAULT_ONVIF_PORTS = (80, 8000, 8080)
_DIGEST_PARAM_RE = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|([^,\s]+))')


@dataclass(frozen=True)
class OnvifProfile:
    token: str
    encoding: str
    width: int
    height: int
    fps: int
    bitrate_kbps: int


@dataclass(frozen=True)
class OnvifSubstream:
    url: str
    profile_token: str
    width: int
    height: int
    fps: int
    bitrate_kbps: int


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _soap_envelope(body: str, header: str = "") -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<s:Envelope xmlns:s="{_SOAP_ENV_NS}">{header}<s:Body>{body}</s:Body></s:Envelope>'
    ).encode()


def _wsse_header(username: str, password: str, created: str) -> str:
    nonce = os.urandom(16)
    digest = base64.b64encode(
        hashlib.sha1(nonce + created.encode("utf-8") + password.encode("utf-8")).digest()
    ).decode("ascii")
    nonce_b64 = base64.b64encode(nonce).decode("ascii")
    return (
        '<s:Header><wsse:Security '
        'xmlns:wsse="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd" '
        'xmlns:wsu="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-utility-1.0.xsd">'
        f"<wsse:UsernameToken><wsse:Username>{_xml_escape(username)}</wsse:Username>"
        '<wsse:Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">'
        f"{digest}</wsse:Password>"
        '<wsse:Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">'
        f"{nonce_b64}</wsse:Nonce>"
        f"<wsu:Created>{created}</wsu:Created>"
        "</wsse:UsernameToken></wsse:Security></s:Header>"
    )


def _build_digest_auth(
    www_authenticate: str,
    *,
    method: str,
    uri: str,
    username: str,
    password: str,
) -> str | None:
    if not www_authenticate.lower().startswith("digest "):
        return None
    params = {
        m.group(1).lower(): (m.group(2) if m.group(2) is not None else m.group(3))
        for m in _DIGEST_PARAM_RE.finditer(www_authenticate[7:])
    }
    realm = params.get("realm")
    nonce = params.get("nonce")
    if realm is None or nonce is None:
        return None

    algo = params.get("algorithm", "MD5").upper()
    if algo in ("MD5", "MD5-SESS"):
        hasher = hashlib.md5
    elif algo in ("SHA-256", "SHA256", "SHA-256-SESS"):
        hasher = hashlib.sha256
    else:
        return None

    def h(value: str) -> str:
        return hasher(value.encode("utf-8")).hexdigest()

    cnonce = os.urandom(8).hex()
    nc = "00000001"
    ha1 = h(f"{username}:{realm}:{password}")
    if algo.endswith("-SESS"):
        ha1 = h(f"{ha1}:{nonce}:{cnonce}")
    ha2 = h(f"{method}:{uri}")

    qop_raw = params.get("qop", "")
    qop_opts = [opt.strip() for opt in qop_raw.split(",") if opt.strip()]
    if "auth" in qop_opts:
        response = h(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}")
        qop_part = f', qop=auth, nc={nc}, cnonce="{cnonce}"'
    elif not qop_opts:
        response = h(f"{ha1}:{nonce}:{ha2}")
        qop_part = ""
    else:
        return None

    opaque = params.get("opaque")
    opaque_part = f', opaque="{opaque}"' if opaque else ""
    algo_part = f", algorithm={algo}" if "algorithm" in params else ""
    return (
        f'Digest username="{username}", realm="{realm}", nonce="{nonce}", '
        f'uri="{uri}", response="{response}"{qop_part}{opaque_part}{algo_part}'
    )


def _parse_media_xaddr(xml_text: str) -> str | None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter():
        if _local_name(el.tag) == "Media":
            for child in el:
                if _local_name(child.tag) == "XAddr" and child.text:
                    return child.text.strip()
    return None


def _parse_system_utc(xml_text: str) -> str | None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter():
        if _local_name(el.tag) != "UTCDateTime":
            continue
        fields: dict[str, int] = {}
        for child in el.iter():
            name = _local_name(child.tag)
            if name in ("Year", "Month", "Day", "Hour", "Minute", "Second") and child.text:
                try:
                    fields[name] = int(child.text.strip())
                except ValueError:
                    return None
        if len(fields) == 6 and fields["Year"] >= 2000:
            return (
                f"{fields['Year']:04d}-{fields['Month']:02d}-{fields['Day']:02d}"
                f"T{fields['Hour']:02d}:{fields['Minute']:02d}:{fields['Second']:02d}Z"
            )
    return None


def _parse_profiles(xml_text: str) -> list[OnvifProfile]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    profiles: list[OnvifProfile] = []
    for el in root.iter():
        if _local_name(el.tag) != "Profiles":
            continue
        token = el.attrib.get("token", "").strip()
        if not token:
            continue

        vec = next(
            (sub for sub in el.iter() if _local_name(sub.tag) in ("VideoEncoderConfiguration", "VideoEncoder")),
            None,
        )
        if vec is None:
            continue

        encoding = ""
        width = height = fps = bitrate = 0
        for item in vec.iter():
            name = _local_name(item.tag)
            text = (item.text or "").strip()
            if not text:
                continue
            if name == "Encoding" and not encoding:
                encoding = text
            elif name == "Width" and not width:
                try:
                    width = int(text)
                except ValueError:
                    pass
            elif name == "Height" and not height:
                try:
                    height = int(text)
                except ValueError:
                    pass
            elif name == "FrameRateLimit" and not fps:
                try:
                    fps = int(float(text))
                except ValueError:
                    pass
            elif name == "BitrateLimit" and not bitrate:
                try:
                    bitrate = int(float(text))
                except ValueError:
                    pass

        if encoding and width > 0 and height > 0:
            profiles.append(
                OnvifProfile(
                    token=token,
                    encoding=encoding,
                    width=width,
                    height=height,
                    fps=fps,
                    bitrate_kbps=bitrate,
                )
            )
    return profiles


def _parse_stream_uri(xml_text: str) -> str | None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter():
        if _local_name(el.tag) == "Uri" and el.text:
            return el.text.strip()
    return None


def select_substream_profiles(
    profiles: list[OnvifProfile], *, main_width: int = 0
) -> list[OnvifProfile]:
    """Return H.264 substream candidates ordered from best to fallback.

    Prefers the highest-resolution H.264 profile strictly smaller than ``main_width`` and
    at most 1280px wide (e.g. 1280x720 over 640x360 on a 4K camera). If all sub-profiles
    are wider than 1280px (e.g. 1080p substream on a 4K camera), falls back to the smallest
    H.264 profile still strictly smaller than ``main_width``.
    """
    h264 = [p for p in profiles if p.encoding.upper() in ("H264", "H.264")]
    if not h264:
        return []

    ceiling = main_width if main_width > 0 else max(p.width for p in h264)
    smaller = [p for p in h264 if 0 < p.width < ceiling]
    if not smaller:
        return []

    preferred = [p for p in smaller if p.width <= _SUBSTREAM_PREFERRED_MAX_WIDTH]
    oversized = [p for p in smaller if p.width > _SUBSTREAM_PREFERRED_MAX_WIDTH]

    preferred.sort(key=lambda p: (-p.width, -p.height, p.bitrate_kbps or 10**9))
    oversized.sort(key=lambda p: (p.width, p.height, p.bitrate_kbps or 10**9))
    return [*preferred, *oversized]


def _normalize_endpoint_url(xaddr: str, camera_host: str, fallback_port: int) -> str:
    parsed = urllib.parse.urlparse(xaddr)
    scheme = parsed.scheme if parsed.scheme in ("http", "https") else "http"
    port = parsed.port or fallback_port
    host = f"[{camera_host}]" if ":" in camera_host else camera_host
    path = parsed.path or "/onvif/media"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{scheme}://{host}:{port}{path}{query}"


def _build_rtsp_url(raw_uri: str, main_parsed: urllib.parse.ParseResult) -> str | None:
    parsed = urllib.parse.urlparse(raw_uri)
    if parsed.scheme not in ("rtsp", "rtsps") or not main_parsed.hostname:
        return None
    host = main_parsed.hostname
    host_fmt = f"[{host}]" if ":" in host else host
    port = parsed.port or main_parsed.port
    port_part = f":{port}" if port else ""

    if parsed.username is not None:
        userinfo = f"{parsed.username}:{parsed.password or ''}@"
    elif main_parsed.username is not None:
        userinfo = f"{main_parsed.username}:{main_parsed.password or ''}@"
    else:
        userinfo = ""

    return urllib.parse.urlunparse(
        (
            parsed.scheme,
            f"{userinfo}{host_fmt}{port_part}",
            parsed.path,
            parsed.params,
            parsed.query,
            "",
        )
    )


def _same_stream_target(url_a: str, url_b: str) -> bool:
    a = urllib.parse.urlparse(url_a)
    b = urllib.parse.urlparse(url_b)
    return (a.path or "/") == (b.path or "/") and a.query == b.query


async def _post_soap(
    session: aiohttp.ClientSession,
    url: str,
    body: str,
    *,
    username: str,
    password: str,
    timeout: float,
    wsse_created: str | None = None,
) -> tuple[int, str]:
    header = _wsse_header(username, password, wsse_created) if (wsse_created and username) else ""
    payload = _soap_envelope(body, header=header)
    headers = {"Content-Type": "application/soap+xml; charset=utf-8"}
    req_timeout = aiohttp.ClientTimeout(total=timeout)

    async with session.post(url, data=payload, headers=headers, timeout=req_timeout) as resp:
        text = await resp.text(errors="replace")
        if resp.status != 401 or not username:
            return resp.status, text
        www_auth = resp.headers.get("WWW-Authenticate", "")

    parsed = urllib.parse.urlparse(url)
    req_uri = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    auth_hdr = _build_digest_auth(
        www_auth, method="POST", uri=req_uri, username=username, password=password
    )
    if auth_hdr:
        retry_headers = {**headers, "Authorization": auth_hdr}
        async with session.post(
            url, data=payload, headers=retry_headers, timeout=req_timeout
        ) as resp:
            return resp.status, await resp.text(errors="replace")

    if www_auth.lower().startswith("basic "):
        basic = aiohttp.BasicAuth(username, password)
        async with session.post(
            url, data=payload, headers=headers, auth=basic, timeout=req_timeout
        ) as resp:
            return resp.status, await resp.text(errors="replace")

    return 401, text


async def _authenticated_soap(
    session: aiohttp.ClientSession,
    url: str,
    body: str,
    *,
    device_url: str,
    username: str,
    password: str,
    timeout: float,
    wsse_created: str | None,
) -> tuple[int, str, str | None]:
    # Try HTTP Digest/Basic without WSSE first (some cameras reject WSSE with 400).
    if wsse_created is None:
        status, text = await _post_soap(
            session, url, body, username=username, password=password, timeout=timeout
        )
        if status == 200 or not username or status not in (400, 401, 403, 500):
            return status, text, None
        # Fall back to WSSE PasswordDigest using camera UTC when valid, else host UTC.
        cam_utc: str | None = None
        try:
            dt_status, dt_xml = await _post_soap(
                session,
                device_url,
                f'<GetSystemDateAndTime xmlns="{_TDS_NS}"/>',
                username="",
                password="",
                timeout=min(timeout, 2.0),
            )
            if dt_status == 200:
                cam_utc = _parse_system_utc(dt_xml)
        except (OSError, aiohttp.ClientError, TimeoutError):
            cam_utc = None
        wsse_created = cam_utc or datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

    status, text = await _post_soap(
        session,
        url,
        body,
        username=username,
        password=password,
        timeout=timeout,
        wsse_created=wsse_created,
    )
    return status, text, wsse_created


async def discover_onvif_substream(
    stream_url: str,
    *,
    main_width: int = 0,
    timeout: float = 3.0,
    ports: tuple[int, ...] = _DEFAULT_ONVIF_PORTS,
    session: aiohttp.ClientSession | None = None,
) -> OnvifSubstream | None:
    """Discover a lower-resolution H.264 RTSP sub-stream from an ONVIF camera.

    Returns ``None`` on any network, auth, or profile-selection miss so callers can fall
    back cleanly to fanning out the main stream.
    """
    parsed = urllib.parse.urlparse(stream_url)
    if parsed.scheme not in ("rtsp", "rtsps") or not parsed.hostname:
        return None

    host = parsed.hostname
    host_fmt = f"[{host}]" if ":" in host else host
    username = urllib.parse.unquote(parsed.username or "")
    password = urllib.parse.unquote(parsed.password or "")

    owns_session = session is None
    if session is None:
        session = aiohttp.ClientSession()

    try:
        media_url: str | None = None
        device_url: str | None = None
        wsse_created: str | None = None

        for port in ports:
            cand_device = f"http://{host_fmt}:{port}/onvif/device_service"
            try:
                status, xml_text = await _post_soap(
                    session,
                    cand_device,
                    f'<GetCapabilities xmlns="{_TDS_NS}"><Category>Media</Category></GetCapabilities>',
                    username=username,
                    password=password,
                    timeout=min(timeout, 2.0),
                )
            except (OSError, aiohttp.ClientError, TimeoutError):
                continue

            device_url = cand_device
            if status == 200:
                xaddr = _parse_media_xaddr(xml_text)
                if xaddr:
                    media_url = _normalize_endpoint_url(xaddr, host, port)
            if media_url is None:
                media_url = f"http://{host_fmt}:{port}/onvif/media"
            break

        if media_url is None or device_url is None:
            return None

        # Query ONVIF Media v1 first, then Media2 if v1 returns no profiles.
        media_ns = _TRT_NS
        profiles: list[OnvifProfile] = []
        for endpoint, ns in ((media_url, _TRT_NS), (media_url, _TR2_NS)):
            try:
                status, xml_text, wsse_created = await _authenticated_soap(
                    session,
                    endpoint,
                    f'<GetProfiles xmlns="{ns}"/>',
                    device_url=device_url,
                    username=username,
                    password=password,
                    timeout=timeout,
                    wsse_created=wsse_created,
                )
            except (OSError, aiohttp.ClientError, TimeoutError):
                continue
            if status == 200:
                found = _parse_profiles(xml_text)
                if found:
                    profiles = found
                    media_ns = ns
                    break

        candidates = select_substream_profiles(profiles, main_width=main_width)
        for profile in candidates:
            if media_ns == _TRT_NS:
                uri_body = (
                    f'<GetStreamUri xmlns="{_TRT_NS}">'
                    f'<StreamSetup><Stream xmlns="{_TT_NS}">RTP-Unicast</Stream>'
                    f'<Transport xmlns="{_TT_NS}"><Protocol>RTSP</Protocol></Transport>'
                    f"</StreamSetup>"
                    f"<ProfileToken>{_xml_escape(profile.token)}</ProfileToken>"
                    f"</GetStreamUri>"
                )
            else:
                uri_body = (
                    f'<GetStreamUri xmlns="{_TR2_NS}">'
                    "<Protocol>RTSP</Protocol>"
                    f"<ProfileToken>{_xml_escape(profile.token)}</ProfileToken>"
                    "</GetStreamUri>"
                )
            try:
                status, uri_xml, wsse_created = await _authenticated_soap(
                    session,
                    media_url,
                    uri_body,
                    device_url=device_url,
                    username=username,
                    password=password,
                    timeout=timeout,
                    wsse_created=wsse_created,
                )
            except (OSError, aiohttp.ClientError, TimeoutError):
                continue
            if status != 200:
                continue
            raw_uri = _parse_stream_uri(uri_xml)
            if not raw_uri:
                continue
            sub_url = _build_rtsp_url(raw_uri, parsed)
            if not sub_url or _same_stream_target(sub_url, stream_url):
                continue
            return OnvifSubstream(
                url=sub_url,
                profile_token=profile.token,
                width=profile.width,
                height=profile.height,
                fps=profile.fps,
                bitrate_kbps=profile.bitrate_kbps,
            )
        return None
    finally:
        if owns_session:
            await session.close()
