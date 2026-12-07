"""Natural-language temporal parser for Find Anything search queries.

Tokenizes each query once, marks protected visual compounds (such as "night vision"
or "evening dress") non-destructively, and extracts calendar spans, rolling durations,
day ranges, day anchors, clock ranges/bounds, and dayparts directly over token spans
using pure stdlib ``datetime`` arithmetic.
"""

from __future__ import annotations

import calendar
import re
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .languages import SearchLanguage, protected_spans

_WORD_NUMBERS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "couple": 2,
    "few": 3,
}

_WEEKDAYS: dict[str, int] = {name.lower(): i for i, name in enumerate(calendar.day_name)}
_MONTHS: dict[str, int] = {
    **{
        name.lower(): i
        for names in (calendar.month_name, calendar.month_abbr)
        for i, name in enumerate(names)
        if i
    },
    "sept": 9,
}

# Visual / non-temporal compounds whose tokens must never be consumed as time expressions.
_PROTECTED_COMPOUNDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "night": (
        ("time", "mode"),
        ("vision",),
        ("sky",),
        ("light",),
        ("lights",),
        ("owl",),
        ("mode",),
        ("shirt",),
        ("gown",),
        ("dress",),
        ("stand",),
        ("club",),
        ("life",),
        ("mare",),
    ),
    "evening": (
        ("dress",),
        ("gown",),
        ("wear",),
        ("bag",),
        ("coat",),
        ("suit",),
        ("shoes",),
    ),
    "morning": (("glory",), ("star",), ("dew",), ("coat",)),
    "day": (("light",), ("bed",), ("care",), ("pack",), ("dream",)),
    "sun": (("set", "strip"), ("glasses",), ("hat",), ("flower",), ("roof",), ("screen",)),
    "may": (("flower",), ("pole",), ("be",), ("have",)),
    "march": (("hare",), ("ing",)),
}

_COMMAND_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("show", "me"),
    ("search", "for"),
    ("look", "for"),
    ("get", "me"),
    ("find",),
    ("list",),
)
_EXISTENTIAL_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("were", "there"),
    ("was", "there"),
    ("are", "there"),
    ("is", "there"),
)
_TRAILING_TEMPORAL_PREPS = frozenset(
    {"on", "from", "at", "in", "during", "over", "since", "before", "after", "between"}
)

_UNIT_MAP: dict[str, str] = {
    "min": "minute",
    "minute": "minute",
    "hr": "hour",
    "hour": "hour",
    "day": "day",
    "week": "week",
    "month": "month",
}

_DAYPARTS: dict[str, tuple[int, int]] = {
    "morning": (5, 12),
    "afternoon": (12, 18),
    "evening": (18, 24),
    "night": (18, 24),
    "tonight": (18, 24),
}

_SPAN_PHRASES: tuple[tuple[str, ...], ...] = (
    ("this", "past", "weekend"),
    ("this", "weekend"),
    ("last", "weekend"),
    ("past", "weekend"),
    ("this", "week"),
    ("last", "week"),
    ("past", "week"),
    ("last", "night"),
    ("earlier", "today"),
    ("weekend",),
)
_SPAN_PREPS = frozenset({"during", "over", "on", "in"})
_ROLLING_PREPS = frozenset({"in", "over", "during", "for", "within"})
_DAY_RANGE_CONNECTORS = frozenset({"through", "thru", "to", "and"})
_SINGLE_DAY_PREPS = frozenset({"on", "from", "since", "during"})
_CLOCK_RANGE_CONNECTORS = frozenset({"and", "to", "through", "thru", "-"})
_CLOCK_BOUNDS = frozenset({"since", "after", "before", "until", "till", "around", "at"})
# Localized aliases opt into composition with an @ prefix. Keep the native
# grammar and unmarked aliases from other profiles on their established paths.
_DATE_CUTOFFS = {"@since": "since", "@after": "after", "@before": "before", "@until": "until"}
_WEEKDAY_MODS: tuple[tuple[str, ...], ...] = (
    ("this", "past"),
    ("this",),
    ("last",),
    ("past",),
)

_LEAD_PUNCT = '([{"\''
_TRAIL_PUNCT = ')]}"\',.!?;:'
_CLAUSE_BREAK_TRAIL = (",", ";", ".", "!", "?", ":", ")", "]", "}")
_CLAUSE_BREAK_LEAD = ("(", "[", "{", '"', "'")
_POSSESSIVE_SUFFIXES = ("'s", "\u2019s")
_POSSESSIVE_TEMPORAL_WORDS = frozenset(
    {"today", "yesterday", "week", "weekend", *_WEEKDAYS, *_DAYPARTS}
)


@dataclass(frozen=True)
class _Token:
    raw: str
    norm: str


def _is_digits(text: str, min_len: int = 1, max_len: int | None = None) -> bool:
    if len(text) < min_len or (max_len is not None and len(text) > max_len):
        return False
    return text.isascii() and text.isdigit()


def _normalize_token(raw: str) -> str:
    norm = raw.lstrip(_LEAD_PUNCT).rstrip(_TRAIL_PUNCT).lower()
    if norm.endswith(_POSSESSIVE_SUFFIXES):
        stem = norm[:-2]
        if stem in _POSSESSIVE_TEMPORAL_WORDS:
            return stem
    return norm


def _tokenize(query: str) -> list[_Token]:
    return [_Token(raw, _normalize_token(raw)) for raw in (query or "").split()]


def _localized_tokens(
    query: str, original: list[_Token], language: SearchLanguage, names: tuple[str, ...]
) -> tuple[list[_Token], list[range]]:
    """Apply language aliases without losing the source words of unconsumed spans."""
    literals = iter(protected_spans(query, names, language))
    literal = next(literals, None)
    starts: dict[int, int] = {}
    ends: dict[int, int] = {}
    offset = 0
    for i, (word, token) in enumerate(zip(re.finditer(r"\S+", query), original, strict=True)):
        while literal is not None and literal.end() <= word.start():
            literal = next(literals, None)
        protected = literal is not None and literal.start() < word.end()
        norm = token.norm if not protected and token.norm else "\0"
        original[i] = _Token(token.raw, norm)
        starts[offset] = i
        offset += len(norm)
        ends[offset] = i + 1
        offset += 1

    source = " ".join(token.norm for token in original)
    aliases = {
        starts[lo]: (ends[hi], replacement)
        for lo, hi, replacement in language.temporal_aliases(source)
    }
    tokens: list[_Token] = []
    sources: list[range] = []
    i = 0
    while i < len(original):
        if i in aliases:
            end, replacement = aliases[i]
            translated = _tokenize(replacement)
            tokens.extend(translated)
            sources.extend([range(i, end)] * len(translated))
        else:
            end = i + 1
            tokens.append(original[i])
            sources.append(range(i, end))
        i = end
    return tokens, sources


def _local_epoch_ms(value: datetime, *, end: bool) -> int:
    """Resolve repeated and skipped local wall times at the edges of an interval."""
    wall = value.replace(tzinfo=None)
    stamp = int(value.replace(fold=0).timestamp() * 1000)
    other = int(value.replace(fold=1).timestamp() * 1000)
    if stamp == other:
        return stamp

    def local_wall(epoch_ms: int) -> datetime:
        return datetime.fromtimestamp(epoch_ms / 1000, value.tzinfo).replace(tzinfo=None)

    first, last = sorted((stamp, other))
    if local_wall(first) == wall:
        return last if end else first
    # In a forward gap, snap both edges to the first real instant after the gap.
    return first + bisect_left(range(first, last + 1), wall, key=local_wall)


def _mark_protected(tokens: list[_Token]) -> list[bool]:
    protected = [False] * len(tokens)
    n = len(tokens)
    for i, tok in enumerate(tokens):
        followers = _PROTECTED_COMPOUNDS.get(tok.norm)
        if not followers or tok.raw.endswith(_CLAUSE_BREAK_TRAIL):
            continue
        for seq in followers:
            end = i + 1 + len(seq)
            if end > n:
                continue
            if all(tokens[i + 1 + j].norm == seq[j] for j in range(len(seq))) and not any(
                tokens[k].raw.endswith(_CLAUSE_BREAK_TRAIL) for k in range(i, end - 1)
            ) and not any(
                tokens[k].raw.startswith(_CLAUSE_BREAK_LEAD) for k in range(i + 1, end)
            ):
                for k in range(i, end):
                    protected[k] = True
                break
    return protected


def _span_free(blocked: list[bool], lo: int, hi: int) -> bool:
    return 0 <= lo < hi <= len(blocked) and not any(blocked[lo:hi])


def _matches_seq(tokens: list[_Token], blocked: list[bool], idx: int, seq: tuple[str, ...]) -> bool:
    end = idx + len(seq)
    return _span_free(blocked, idx, end) and all(
        tokens[idx + j].norm == seq[j] for j in range(len(seq))
    )


def _canonical_unit(norm: str) -> str | None:
    if not norm:
        return None
    base = norm[:-1] if norm.endswith("s") else norm
    return _UNIT_MAP.get(base)


def _parse_hm_parts(core: str, *, max_hour: int, min_hour: int) -> tuple[int, int] | None:
    if ":" in core:
        parts = core.split(":")
        if len(parts) not in (2, 3):
            return None
        if not _is_digits(parts[0], 1, 2) or not _is_digits(parts[1], 2, 2):
            return None
        if len(parts) == 3 and (not _is_digits(parts[2], 2, 2) or int(parts[2]) > 59):
            return None
        h, m = int(parts[0]), int(parts[1])
        return (h, m) if min_hour <= h <= max_hour and 0 <= m <= 59 else None
    if not _is_digits(core, 1, 2):
        return None
    h = int(core)
    return (h, 0) if min_hour <= h <= max_hour else None


def _parse_single_clock(norm: str, *, allow_bare: bool = False) -> tuple[int, int, str | None] | None:
    """Parse a single normalized clock token into ``(hour, minute, meridiem)``."""
    if norm in {"noon", "midday"}:
        return 12, 0, "pm"
    if norm == "midnight":
        return 0, 0, "am"
    compact = norm.replace(".", "")
    if compact.endswith(("am", "pm")):
        mer = compact[-2:]
        hm = _parse_hm_parts(compact[:-2], max_hour=12, min_hour=1)
        if hm is None:
            return None
        return hm[0] % 12 + (12 if mer == "pm" else 0), hm[1], mer
    if ":" in norm:
        hm = _parse_hm_parts(norm, max_hour=23, min_hour=0)
        return (hm[0], hm[1], None) if hm is not None else None
    if allow_bare:
        hm = _parse_hm_parts(norm, max_hour=12, min_hour=1)
        return (hm[0], 0, None) if hm is not None else None
    return None


def _parse_clock_with_opt_meridiem(
    core_norm: str,
    tokens: list[_Token],
    blocked: list[bool],
    mer_idx: int,
    *,
    allow_bare: bool = False,
) -> tuple[int, int, str | None, int] | None:
    """Parse ``core_norm`` plus an optional trailing ``am``/``pm`` token at ``mer_idx``."""
    if _span_free(blocked, mer_idx, mer_idx + 1):
        nxt_mer = tokens[mer_idx].norm.replace(".", "")
        if nxt_mer in {"am", "pm"}:
            hm = _parse_hm_parts(core_norm, max_hour=12, min_hour=1)
            if hm is not None:
                return hm[0] % 12 + (12 if nxt_mer == "pm" else 0), hm[1], nxt_mer, mer_idx + 1
    parsed = _parse_single_clock(core_norm, allow_bare=allow_bare)
    if parsed is None:
        return None
    return parsed[0], parsed[1], parsed[2], mer_idx


def _parse_clock_at(
    tokens: list[_Token],
    blocked: list[bool],
    idx: int,
    *,
    allow_bare: bool = False,
) -> tuple[int, int, str | None, int] | None:
    """Parse a clock expression at ``idx`` -> ``(hour, minute, meridiem, end_idx)``."""
    if not _span_free(blocked, idx, idx + 1):
        return None
    return _parse_clock_with_opt_meridiem(
        tokens[idx].norm, tokens, blocked, idx + 1, allow_bare=allow_bare
    )


def _parse_qty_at(
    tokens: list[_Token], blocked: list[bool], idx: int
) -> tuple[float, int] | None:
    """Parse an English or numeric quantity at ``idx`` -> ``(amount, end_idx)``."""
    for phrase, val in (
        (("a", "couple", "of"), 2.0),
        (("a", "couple"), 2.0),
        (("a", "few"), 3.0),
        (("half", "an"), 0.5),
        (("half", "a"), 0.5),
        (("a", "half"), 0.5),
    ):
        if _matches_seq(tokens, blocked, idx, phrase):
            return val, idx + len(phrase)
    if not _span_free(blocked, idx, idx + 1):
        return None
    norm = tokens[idx].norm
    if norm in _WORD_NUMBERS:
        return float(_WORD_NUMBERS[norm]), idx + 1
    if _is_digits(norm, 1, 6):
        return float(max(1, int(norm))), idx + 1
    return None


def _parse_day_of_month(norm: str) -> int | None:
    core = norm
    for suffix in ("st", "nd", "rd", "th"):
        if core.endswith(suffix):
            core = core[: -len(suffix)]
            break
    if not _is_digits(core, 1, 2):
        return None
    val = int(core)
    return val if 1 <= val <= 31 else None


def _parse_year(norm: str) -> int | None:
    if _is_digits(norm, 4, 4):
        yr = int(norm)
        if 1900 <= yr <= 2100:
            return yr
    return None


def _resolve_month_day(month: int, day: int, today: datetime) -> datetime | None:
    year = today.year - (1 if (month, day) > (today.month, today.day) else 0)
    if month == 2 and day == 29:
        for y in range(year, year - 8, -1):
            try:
                return today.replace(year=y, month=month, day=day)
            except ValueError:
                continue
        return None
    try:
        return today.replace(year=year, month=month, day=day)
    except ValueError:
        return None


def _resolve_month_day_with_opt_year(
    m_num: int,
    d_num: int,
    tokens: list[_Token],
    blocked: list[bool],
    yr_idx: int,
    today: datetime,
) -> tuple[datetime, str, int, int | None] | None:
    yr = _parse_year(tokens[yr_idx].norm) if _span_free(blocked, yr_idx, yr_idx + 1) else None
    if yr is not None:
        try:
            day = datetime(yr, m_num, d_num, tzinfo=today.tzinfo)
        except ValueError:
            return None
        return day, day.date().isoformat(), yr_idx + 1, None
    resolved = _resolve_month_day(m_num, d_num, today)
    if resolved is None:
        return None
    return resolved, resolved.date().isoformat(), yr_idx, None


def _shift_months(dt: datetime, delta_months: int) -> datetime:
    total = (dt.year * 12 + (dt.month - 1)) + delta_months
    year, month0 = divmod(total, 12)
    if year < 1:
        return datetime(1, 1, 1, tzinfo=dt.tzinfo)
    month = month0 + 1
    day = min(dt.day, calendar.monthrange(year, month)[1])
    return dt.replace(year=year, month=month, day=day)


def _parse_day_at(
    tokens: list[_Token],
    blocked: list[bool],
    idx: int,
    today: datetime,
) -> tuple[datetime, str, int, int | None] | None:
    """Parse a single day expression at ``idx`` -> ``(day_midnight, tag, end_idx, bare_wd)``."""
    if not _span_free(blocked, idx, idx + 1):
        return None
    norm = tokens[idx].norm

    if norm == "today":
        return today, "today", idx + 1, None
    if norm == "yesterday":
        return today - timedelta(days=1), "yesterday", idx + 1, None

    # Optional weekday modifier + full weekday name ("last tuesday", "this past monday", "friday").
    for mod in _WEEKDAY_MODS:
        if _matches_seq(tokens, blocked, idx, mod):
            wd_idx = idx + len(mod)
            if _span_free(blocked, wd_idx, wd_idx + 1) and tokens[wd_idx].norm in _WEEKDAYS:
                wd_name = tokens[wd_idx].norm
                target_wd = _WEEKDAYS[wd_name]
                delta = (today.weekday() - target_wd) % 7
                is_past_mod = mod != ("this",)
                if delta == 0 and is_past_mod:
                    delta = 7
                tag = f"last_{wd_name}" if is_past_mod else wd_name
                return today - timedelta(days=delta), tag, wd_idx + 1, None
    if norm in _WEEKDAYS:
        target_wd = _WEEKDAYS[norm]
        delta = (today.weekday() - target_wd) % 7
        return today - timedelta(days=delta), norm, idx + 1, target_wd

    # ISO date: YYYY-MM-DD
    if norm.count("-") == 2:
        parts = norm.split("-")
        if _is_digits(parts[0], 4, 4) and _is_digits(parts[1], 1, 2) and _is_digits(parts[2], 1, 2):
            try:
                day = datetime(int(parts[0]), int(parts[1]), int(parts[2]), tzinfo=today.tzinfo)
                return day, day.date().isoformat(), idx + 1, None
            except ValueError:
                return None

    # Slash date: M/D[/YY|YYYY] with unambiguous DMY fallback when first number > 12 (e.g. 28/11).
    if "/" in norm:
        parts = norm.split("/")
        if len(parts) in (2, 3) and _is_digits(parts[0], 1, 2) and _is_digits(parts[1], 1, 2):
            m_num, d_num = int(parts[0]), int(parts[1])
            if m_num > 12 and 1 <= d_num <= 12:
                m_num, d_num = d_num, m_num
            if len(parts) == 3 and (_is_digits(parts[2], 2, 2) or _is_digits(parts[2], 4, 4)):
                raw_y = int(parts[2])
                yr = (
                    (2000 + raw_y if raw_y < 70 else 1900 + raw_y)
                    if len(parts[2]) == 2
                    else raw_y
                )
                try:
                    day = datetime(yr, m_num, d_num, tzinfo=today.tzinfo)
                    return day, day.date().isoformat(), idx + 1, None
                except ValueError:
                    return None
            if len(parts) == 2:
                resolved = _resolve_month_day(m_num, d_num, today)
                if resolved is not None:
                    return resolved, resolved.date().isoformat(), idx + 1, None

    # Month-first date: "Dec 1", "December 2, 2026"
    if norm in _MONTHS and _span_free(blocked, idx + 1, idx + 2):
        d_num = _parse_day_of_month(tokens[idx + 1].norm)
        if d_num is not None:
            return _resolve_month_day_with_opt_year(
                _MONTHS[norm], d_num, tokens, blocked, idx + 2, today
            )

    # Day-first date: "1st of December", "15 Nov 2026"
    d_num = _parse_day_of_month(norm)
    if d_num is not None:
        m_idx = idx + 1
        if _span_free(blocked, m_idx, m_idx + 1) and tokens[m_idx].norm == "of":
            m_idx += 1
        if _span_free(blocked, m_idx, m_idx + 1) and tokens[m_idx].norm in _MONTHS:
            return _resolve_month_day_with_opt_year(
                _MONTHS[tokens[m_idx].norm], d_num, tokens, blocked, m_idx + 1, today
            )

    return None


def _clock_on(day: datetime, hour: int, minute: int) -> datetime:
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)

def _clock_range_on(
    day: datetime, start_hour: int, start_minute: int, end_hour: int, end_minute: int
) -> tuple[datetime, datetime]:
    start = _clock_on(day, start_hour, start_minute)
    end = _clock_on(day, end_hour, end_minute)
    if end <= start:
        end += timedelta(days=1)
    return start, end


def _wall_as_utc(value: datetime, *, end: bool = False) -> datetime:
    return datetime.fromtimestamp(_local_epoch_ms(value, end=end) / 1000, UTC)


def _clock_radius(clock: datetime, mode: str) -> tuple[datetime, datetime]:
    # Point searches use the first occurrence of a repeated time and an elapsed radius.
    target = _wall_as_utc(clock)
    radius = timedelta(minutes=30 if mode == "around" else 5)
    return target - radius, target + radius


def _intersect_overnight(
    start: datetime, end: datetime, intervals: Iterable[tuple[datetime, datetime]]
) -> tuple[datetime, datetime]:
    floor, ceiling = _wall_as_utc(start), end.astimezone(UTC)
    intersections = []
    for lower, upper in intervals:
        lower = max(floor, _wall_as_utc(lower))
        upper = min(ceiling, _wall_as_utc(upper, end=True))
        if lower < upper:
            intersections.append((lower, upper))
    if len(intersections) != 1:
        raise ValueError("The explicit clock constraint must select one non-empty overnight time window")
    return intersections[0]


def _overnight_clock_range(
    start: datetime, end: datetime, sh: int, sm: int, eh: int, em: int
) -> tuple[datetime, datetime]:
    if (sh, sm) == (eh, em):
        raise ValueError("The explicit clock range must select a non-empty time window")
    return _intersect_overnight(
        start, end,
        (_clock_range_on(start + timedelta(days=offset), sh, sm, eh, em) for offset in (-1, 0, 1)),
    )


def _overnight_clock_bound(
    start: datetime, end: datetime, mode: str, hour: int, minute: int
) -> tuple[datetime, datetime]:
    evening_clock = _clock_on(start, hour, minute)
    morning_clock = evening_clock + timedelta(days=1)
    if mode in {"at", "around"}:
        intervals = [_clock_radius(clock, mode) for clock in (evening_clock, morning_clock)]
    else:
        clock = evening_clock if hour >= start.hour else morning_clock
        intervals = [(clock, end)] if mode in {"since", "after"} else [(start, clock)]
    return _intersect_overnight(start, end, intervals)


def _match_calendar_span(
    tokens: list[_Token], blocked: list[bool], *, localized: bool
) -> tuple[int, int, str] | None:
    phrases = (*_SPAN_PHRASES, ("recent_overnight",)) if localized else _SPAN_PHRASES
    for i in range(len(tokens)):
        if blocked[i]:
            continue
        pos = i + 1 if tokens[i].norm in _SPAN_PREPS else i
        if _span_free(blocked, pos, pos + 1) and tokens[pos].norm == "the":
            pos += 1
        for phrase in phrases:
            if _matches_seq(tokens, blocked, pos, phrase):
                return i, pos + len(phrase), " ".join(phrase)
    return None


def _match_rolling_duration(
    tokens: list[_Token], blocked: list[bool]
) -> tuple[int, int, float, bool, str] | None:
    """Match ``[prep] [the] (last|past) [qty] <unit>``."""
    for i in range(len(tokens)):
        if blocked[i]:
            continue
        pos = i + 1 if tokens[i].norm in _ROLLING_PREPS else i
        if _span_free(blocked, pos, pos + 1) and tokens[pos].norm == "the":
            pos += 1
        if not (_span_free(blocked, pos, pos + 1) and tokens[pos].norm in {"last", "past"}):
            continue
        pos += 1
        parsed_qty = _parse_qty_at(tokens, blocked, pos)
        if parsed_qty is not None:
            qty, unit_idx = parsed_qty
            has_qty = True
        else:
            qty, unit_idx, has_qty = 1.0, pos, False
        unit = (
            _canonical_unit(tokens[unit_idx].norm)
            if _span_free(blocked, unit_idx, unit_idx + 1)
            else None
        )
        if unit is not None:
            return i, unit_idx + 1, qty, has_qty, unit
    return None


def _match_day_range(
    tokens: list[_Token], blocked: list[bool], today: datetime
) -> tuple[int, int, datetime, str, datetime, str, int | None] | None:
    """Match ``[from|between] <day1> (through|thru|to|and) <day2>``."""
    for i in range(len(tokens)):
        if blocked[i]:
            continue
        pos = i + 1 if tokens[i].norm in {"from", "between"} else i
        d1_res = _parse_day_at(tokens, blocked, pos, today)
        if d1_res is None:
            continue
        d1, t1, after_d1, _ = d1_res
        if not (
            _span_free(blocked, after_d1, after_d1 + 1)
            and tokens[after_d1].norm in _DAY_RANGE_CONNECTORS
        ):
            continue
        d2_res = _parse_day_at(tokens, blocked, after_d1 + 1, today)
        if d2_res is None:
            continue
        d2, t2, end_idx, bare_wd2 = d2_res
        return i, end_idx, d1, t1, d2, t2, bare_wd2
    return None


def _resolve_clock_range_hours(
    sh: int, sm: int, start_mer: str | None, eh: int, em: int, end_mer: str | None
) -> tuple[int, int, int, int]:
    if start_mer is None and end_mer is not None and 1 <= sh <= 12:
        raw_sh = sh
        sh = sh % 12 + (12 if end_mer == "pm" else 0)
        # Meridiem-less 1..11 start > end crosses noon ("11-2pm") or midnight ("11-2am").
        if (sh, sm) > (eh, em) and raw_sh < 12:
            sh = raw_sh + (12 if end_mer == "am" else 0)
    return sh, sm, eh, em


def _match_clock_range(
    tokens: list[_Token], blocked: list[bool]
) -> tuple[int, int, int, int, int, int] | None:
    """Match ``(between|from) <clock_start> (and|to|through|thru|-) <clock_end>``."""
    for i in range(len(tokens)):
        if blocked[i] or tokens[i].norm not in {"between", "from"}:
            continue
        # Compact hyphenated form: "from 2-5pm", "between 10:30-11:30 am".
        if _span_free(blocked, i + 1, i + 2) and tokens[i + 1].norm.count("-") == 1:
            left, _, right = tokens[i + 1].norm.partition("-")
            c1_compact = _parse_single_clock(left, allow_bare=True)
            if c1_compact is not None:
                c2_compact = _parse_clock_with_opt_meridiem(
                    right, tokens, blocked, i + 2, allow_bare=False
                )
                if c2_compact is not None:
                    eh, em, end_mer, end_idx = c2_compact
                    sh, sm, eh, em = _resolve_clock_range_hours(*c1_compact, eh, em, end_mer)
                    return i, end_idx, sh, sm, eh, em
        c1 = _parse_clock_at(tokens, blocked, i + 1, allow_bare=True)
        if c1 is None:
            continue
        sh, sm, start_mer, after_c1 = c1
        if not (
            _span_free(blocked, after_c1, after_c1 + 1)
            and tokens[after_c1].norm in _CLOCK_RANGE_CONNECTORS
        ):
            continue
        c2 = _parse_clock_at(tokens, blocked, after_c1 + 1, allow_bare=False)
        if c2 is None:
            continue
        eh, em, end_mer, end_idx = c2
        sh, sm, eh, em = _resolve_clock_range_hours(sh, sm, start_mer, eh, em, end_mer)
        return i, end_idx, sh, sm, eh, em
    return None


def _match_clock_bound(
    tokens: list[_Token], blocked: list[bool]
) -> tuple[int, int, str, int, int] | None:
    """Match ``(since|after|before|until|till|around|at) <clock>``."""
    for i in range(len(tokens)):
        if blocked[i] or tokens[i].norm not in _CLOCK_BOUNDS:
            continue
        c = _parse_clock_at(tokens, blocked, i + 1, allow_bare=False)
        if c is not None:
            h, m, _, end_idx = c
            return i, end_idx, tokens[i].norm, h, m
    return None


def _match_ago(
    tokens: list[_Token], blocked: list[bool], *, localized: bool
) -> tuple[int, int, float, str, str | None] | None:
    """Match ``[about|around] <qty> <unit> ago``, or a localized cutoff."""
    for i in range(len(tokens)):
        if blocked[i]:
            continue
        word = tokens[i].norm
        cutoff = _DATE_CUTOFFS.get(word) if localized else None
        pos = i + 1 if cutoff or word in {"about", "around"} else i
        parsed_qty = _parse_qty_at(tokens, blocked, pos)
        if parsed_qty is None:
            continue
        qty, after_qty = parsed_qty
        unit = (
            _canonical_unit(tokens[after_qty].norm)
            if _span_free(blocked, after_qty, after_qty + 1)
            else None
        )
        if unit is None:
            continue
        ago_idx = after_qty + 1
        if _span_free(blocked, ago_idx, ago_idx + 1) and tokens[ago_idx].norm == "ago":
            return i, ago_idx + 1, qty, unit, cutoff
    return None


def _match_month_only(
    tokens: list[_Token], blocked: list[bool]
) -> tuple[int, int, int, int | None] | None:
    """Match ``(in|during) <month> [<year>]`` when not followed by a day-of-month."""
    for i in range(len(tokens)):
        if blocked[i] or tokens[i].norm not in {"in", "during"}:
            continue
        m_idx = i + 1
        if not (_span_free(blocked, m_idx, m_idx + 1) and tokens[m_idx].norm in _MONTHS):
            continue
        end_idx = m_idx + 1
        yr: int | None = None
        if _span_free(blocked, end_idx, end_idx + 1):
            # Yield to single-day parsing for phrases like "during Nov 28".
            if _parse_day_of_month(tokens[end_idx].norm) is not None:
                continue
            yr = _parse_year(tokens[end_idx].norm)
            if yr is not None:
                end_idx += 1
        return i, end_idx, _MONTHS[tokens[m_idx].norm], yr
    return None


def _match_single_day(
    tokens: list[_Token], blocked: list[bool], today: datetime
) -> tuple[int, int, datetime, str] | None:
    """Match ``[on|from|since|during] <day>``."""
    for i in range(len(tokens)):
        if blocked[i]:
            continue
        pos = i + 1 if tokens[i].norm in _SINGLE_DAY_PREPS else i
        parsed = _parse_day_at(tokens, blocked, pos, today)
        if parsed is not None:
            day, tag, end_idx, _ = parsed
            return i, end_idx, day, tag
    return None


def _match_day_cutoff(
    tokens: list[_Token], blocked: list[bool], today: datetime
) -> tuple[int, int, datetime, str, str] | None:
    for i, token in enumerate(tokens):
        if not blocked[i] and (cutoff := _DATE_CUTOFFS.get(token.norm)):
            if parsed := _parse_day_at(tokens, blocked, i + 1, today):
                day, tag, hi, _ = parsed
                return i, hi, day, tag, cutoff
    return None


def _cutoff_window(
    mode: str, cutoff: datetime, now: datetime, *, calendar_day: bool
) -> tuple[datetime, datetime]:
    if mode in {"before", "until"}:
        return datetime.fromtimestamp(0, UTC), min(cutoff, now)
    if mode == "after" and calendar_day:
        cutoff += timedelta(days=1)
    return cutoff, now


def _match_daypart(
    tokens: list[_Token], blocked: list[bool], *, localized: bool, with_clock: bool
) -> tuple[int, int, str] | None:
    """Match a daypart, requiring an explicit alias opt-in when a clock was also parsed."""
    for i in range(len(tokens)):
        if blocked[i]:
            continue
        pos = i
        if _matches_seq(tokens, blocked, pos, ("in", "the")) or _matches_seq(
            tokens, blocked, pos, ("during", "the")
        ):
            pos += 2
        elif tokens[pos].norm == "this":
            pos += 1
        if not _span_free(blocked, pos, pos + 1):
            continue
        part = tokens[pos].norm
        if localized and part.startswith("@"):
            part = part[1:]
        elif with_clock:
            continue
        if part in _DAYPARTS:
            return i, pos + 1, part
    return None


def _strip_leading_filler_once(tokens: list[_Token]) -> list[_Token]:
    n = len(tokens)
    if n == 0:
        return tokens
    # 1. "[please] (show me | find | search for | look for | get me | list) [any|all] [events of|with]"
    pos = 1 if tokens[0].norm == "please" else 0
    for prefix in _COMMAND_PREFIXES:
        end = pos + len(prefix)
        if end <= n and all(tokens[pos + j].norm == prefix[j] for j in range(len(prefix))):
            cur = end
            if cur < n and tokens[cur].norm in {"any", "all"}:
                cur += 1
            if (
                cur + 1 < n
                and tokens[cur].norm in {"event", "events"}
                and tokens[cur + 1].norm in {"of", "with"}
            ):
                cur += 2
            return tokens[cur:]
    # 2. "(were|was|are|is) there [any]"
    for prefix in _EXISTENTIAL_PREFIXES:
        end = len(prefix)
        if end <= n and all(tokens[j].norm == prefix[j] for j in range(end)):
            cur = end + (1 if end < n and tokens[end].norm == "any" else 0)
            return tokens[cur:]
    # 3. "when (did|was|were) [the|a|an]"
    if n >= 2 and tokens[0].norm == "when" and tokens[1].norm in {"did", "was", "were"}:
        cur = 2 + (1 if 2 < n and tokens[2].norm in {"the", "a", "an"} else 0)
        return tokens[cur:]
    # 4. "did [any|a|an|the]"
    if tokens[0].norm == "did":
        cur = 1 + (1 if 1 < n and tokens[1].norm in {"any", "a", "an", "the"} else 0)
        return tokens[cur:]
    return tokens


def _clean_visual_tokens(tokens: list[_Token], *, stripped_time: bool) -> str:
    """Strip leading conversational command phrasing and orphaned trailing prepositions."""
    remaining = tokens
    # Apply up to twice for stacked command prefixes.
    for _ in range(2):
        updated = _strip_leading_filler_once(remaining)
        if len(updated) == len(remaining):
            break
        remaining = updated
    if stripped_time and len(remaining) >= 2 and remaining[-1].norm in _TRAILING_TEMPORAL_PREPS:
        remaining = remaining[:-1]
    return " ".join(tok.raw for tok in remaining).strip(" ,.!?")


def parse_time_window(
    query: str,
    now_epoch_ms: int,
    tz_name: str = "UTC",
    *,
    language: SearchLanguage | None = None,
    protected_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Parse temporal constraints from a natural-language Find Anything query.

    Returns ``{"visualQuery": str}`` plus optional ``startTime`` (epoch ms),
    ``endTime`` (epoch ms), and ``timeTag`` (short label).
    """
    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        tz = ZoneInfo("UTC")

    now = datetime.fromtimestamp(now_epoch_ms / 1000, tz)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    original = _tokenize(query)
    tokens, sources = (
        _localized_tokens(query, original, language, protected_names)
        if language is not None
        else (original, [])
    )
    localized = language is not None
    blocked = _mark_protected(tokens)
    consumed = [False] * len(tokens)

    def mark_consumed(lo: int, hi: int) -> None:
        for k in range(lo, hi):
            consumed[k] = True
            blocked[k] = True

    start: datetime | None = None
    end: datetime | None = None
    tag = ""

    # 1. Named calendar spans ("this week", "last week", "this past weekend", "last night")
    # Checked before rolling durations so "last week" maps to the previous calendar week (Mon-Mon).
    if span := _match_calendar_span(tokens, blocked, localized=language is not None):
        lo, hi, raw_span = span
        monday = today - timedelta(days=today.weekday())
        if raw_span in {"last night", "recent_overnight"}:
            night = today
            if raw_span == "recent_overnight" and now.hour >= 18:
                night += timedelta(days=1)
            start, end = night - timedelta(hours=6), night + timedelta(hours=6)
            if language is not None:
                end = min(_wall_as_utc(end, end=True), now.astimezone(UTC))
            tag = "last_night"
        elif raw_span == "earlier today":
            start, end, tag = today, now, "earlier_today"
        elif "weekend" in raw_span:
            sat = today - timedelta(days=(today.weekday() - 5) % 7)
            if ("last" in raw_span or "past" in raw_span) and today.weekday() >= 5:
                sat -= timedelta(days=7)
            start = sat
            end = min(sat + timedelta(days=2), now)
            tag = raw_span.replace(" ", "_")
        elif raw_span in {"last week", "past week"}:
            start, end, tag = monday - timedelta(days=7), monday, "last_week"
        else:
            start, end, tag = monday, now, "this_week"
        mark_consumed(lo, hi)
        if language is not None and tag == "last_night":
            if clock_range := _match_clock_range(tokens, blocked):
                lo, hi, sh, sm, eh, em = clock_range
                start, end = _overnight_clock_range(start, end, sh, sm, eh, em)
                mark_consumed(lo, hi)
            elif clock_bound := _match_clock_bound(tokens, blocked):
                lo, hi, mode, hour, minute = clock_bound
                start, end = _overnight_clock_bound(start, end, mode, hour, minute)
                mark_consumed(lo, hi)

    # 2. Rolling elapsed durations ("past 25 minutes", "last 48 hours", "last 2 weeks")
    elif rolling := _match_rolling_duration(tokens, blocked):
        lo, hi, qty, has_qty, unit = rolling
        utc_now = now.astimezone(UTC)
        if qty == 0.5 and unit == "hour":
            elapsed: timedelta | None = timedelta(minutes=30)
            tag = "last_30_minutes"
        elif unit == "month":
            start = _shift_months(now, -max(1, int(qty)))
            end = now
            tag = f"last_{int(qty)}_months" if has_qty else "last_month"
            mark_consumed(lo, hi)
            elapsed = None
        else:
            elapsed = timedelta(**{unit + "s": qty})
            n_int = int(qty) if qty.is_integer() else qty
            tag = f"last_{n_int}_{unit}s" if has_qty else f"last_{unit}"
        if elapsed is not None:
            start = utc_now - min(elapsed, utc_now - datetime.min.replace(tzinfo=UTC))
            end = utc_now
            mark_consumed(lo, hi)

    # 3. Multi-day ranges ("Monday through Wednesday", "from Nov 28 to Dec 1")
    elif day_range := _match_day_range(tokens, blocked, today):
        lo, hi, d1, t1, d2, t2, bare_wd2 = day_range
        if d2 < d1:
            if bare_wd2 is not None:
                d2 = d1 + timedelta(days=(bare_wd2 - d1.weekday()) % 7)
            else:
                d1, d2 = d2, d1
        start = d1
        end = min(d2 + timedelta(days=1), now) if d2 >= today else d2 + timedelta(days=1)
        tag = f"{t1}_to_{t2}"
        mark_consumed(lo, hi)

    # 4. Compositional day anchor + relative "ago" + month + clock range/bound + daypart
    if start is None:
        anchor_day = today
        has_day_anchor = False
        day_tag = ""
        clock_applied = False

        # 4a. Extract explicit clock range or boundary first.
        clock_kind: str | None = None
        clock_spec: tuple[Any, ...] = ()
        if cr := _match_clock_range(tokens, blocked):
            lo, hi, sh, sm, eh, em = cr
            clock_kind = "range"
            clock_spec = (sh, sm, eh, em)
            mark_consumed(lo, hi)
        elif cb := _match_clock_bound(tokens, blocked):
            lo, hi, mode, h, m = cb
            clock_kind = "bound"
            clock_spec = (mode, h, m)
            mark_consumed(lo, hi)

        # 4b. Relative "N units ago" ("two days ago", "a couple hours ago", "30 minutes ago")
        if ago := _match_ago(tokens, blocked, localized=localized):
            lo, hi, qty, unit, cutoff = ago
            elapsed_now = now.astimezone(UTC) if localized else now
            target: datetime | None = None
            if qty == 0.5 and unit == "hour":
                target = elapsed_now - timedelta(minutes=30)
                start = target - timedelta(minutes=10)
                end = min(elapsed_now, target + timedelta(minutes=10))
                tag = "30_minutes_ago"
                clock_applied = True
            elif qty == 0.5 and unit == "day":
                target = elapsed_now - timedelta(hours=12)
                start = target - timedelta(minutes=30)
                end = min(elapsed_now, target + timedelta(minutes=30))
                tag = "12_hours_ago"
                clock_applied = True
            elif unit == "minute":
                target = elapsed_now - timedelta(minutes=qty)
                start = target - timedelta(minutes=10)
                end = min(elapsed_now, target + timedelta(minutes=10))
                tag = "30_seconds_ago" if qty == 0.5 else f"{int(qty)}_minutes_ago"
                clock_applied = True
            elif unit == "hour":
                target = elapsed_now - timedelta(hours=qty)
                start = target - timedelta(minutes=30)
                end = min(elapsed_now, target + timedelta(minutes=30))
                tag = f"{int(qty)}_hours_ago"
                clock_applied = True
            elif unit == "day":
                days = max(1, int(qty))
                anchor_day = today - min(
                    timedelta(days=days), today - datetime.min.replace(tzinfo=tz)
                )
                has_day_anchor = True
                day_tag = f"{days}_days_ago"
            elif unit == "week":
                if qty == 0.5:
                    target = now - timedelta(days=3, hours=12)
                    anchor_day = target.replace(hour=0, minute=0, second=0, microsecond=0)
                    day_tag = "3_days_ago"
                else:
                    weeks = max(1, int(qty))
                    anchor_day = today - min(
                        timedelta(weeks=weeks), today - datetime.min.replace(tzinfo=tz)
                    )
                    day_tag = f"{weeks}_weeks_ago"
                has_day_anchor = True
            elif unit == "month":
                if qty == 0.5:
                    anchor_day = today - timedelta(days=15)
                    day_tag = "15_days_ago"
                else:
                    months = max(1, int(qty))
                    anchor_day = _shift_months(today, -months)
                    day_tag = f"{months}_months_ago"
                has_day_anchor = True
            if cutoff:
                start, end = _cutoff_window(
                    cutoff, target if target is not None else anchor_day, now,
                    calendar_day=target is None,
                )
                tag = f"{tag or day_tag}_{cutoff}"
                clock_applied = True
            mark_consumed(lo, hi)

        # 4c. Month-only anchor ("in November", "during Oct 2026")
        if not has_day_anchor and not clock_applied:
            if m_only := _match_month_only(tokens, blocked):
                lo, hi, m_num, explicit_yr = m_only
                if explicit_yr is not None:
                    yr = explicit_yr
                else:
                    yr = today.year - (1 if m_num > today.month else 0)
                start = datetime(yr, m_num, 1, tzinfo=tz)
                next_month = _shift_months(start, 1)
                end = (
                    min(next_month, now)
                    if (yr == today.year and m_num == today.month)
                    else next_month
                )
                tag = f"{calendar.month_name[m_num].lower()}_{yr}"
                clock_applied = True
                mark_consumed(lo, hi)

        # 4d. Single day anchor (weekday, today/yesterday, ISO date, "Dec 1", "12/1", "1st of Dec")
        if not has_day_anchor and not clock_applied:
            if localized and clock_kind is None and (bound := _match_day_cutoff(tokens, blocked, today)):
                lo, hi, day, day_tag, mode = bound
                start, end = _cutoff_window(mode, day, now, calendar_day=True)
                tag = f"{day_tag}_{mode}"
                clock_applied = True
                mark_consumed(lo, hi)
            elif single_day := _match_single_day(tokens, blocked, today):
                lo, hi, anchor_day, day_tag = single_day
                has_day_anchor = True
                mark_consumed(lo, hi)

        # 4e. Daypart ("morning", "afternoon", "evening", "night", "tonight")
        daypart_name: str | None = None
        if not clock_applied and (clock_kind is None or localized):
            if dp := _match_daypart(tokens, blocked, localized=localized, with_clock=clock_kind is not None):
                lo, hi, daypart_name = dp
                mark_consumed(lo, hi)

        # 4f. Compose final [start, end] from day anchor + clock/daypart
        if not clock_applied:
            if clock_kind == "range":
                sh, sm, eh, em = clock_spec
                if localized and (sh, sm) == (eh, em):
                    raise ValueError("The explicit clock range must select a non-empty time window")
                start, end = _clock_range_on(anchor_day, sh, sm, eh, em)
                if localized and daypart_name is not None:
                    lo_h, hi_h = _DAYPARTS[daypart_name]
                    if not (
                        anchor_day + timedelta(hours=lo_h) <= start < end
                        <= anchor_day + timedelta(hours=hi_h)
                    ):
                        raise ValueError("Explicit clock range conflicts with the daypart")
                tag = f"{day_tag}_range".lstrip("_")
            elif clock_kind == "bound":
                mode, h, m = clock_spec
                if localized and daypart_name is not None:
                    lo_h, hi_h = _DAYPARTS[daypart_name]
                    if not lo_h <= h < hi_h:
                        raise ValueError("Explicit clock time conflicts with the daypart")
                clock = _clock_on(anchor_day, h, m)
                later_than_now = (
                    _local_epoch_ms(clock, end=False) > now_epoch_ms if localized else clock > now
                )
                if mode == "since":
                    if not has_day_anchor and later_than_now:
                        clock -= timedelta(days=1)
                    start, end = clock, now
                elif mode == "after":
                    start = clock
                    end = (
                        now
                        if (not has_day_anchor and anchor_day == today and not later_than_now)
                        else anchor_day + timedelta(days=1)
                    )
                elif mode in {"before", "until", "till"}:
                    start, end = anchor_day, clock
                else:
                    if localized:
                        start, end = _clock_radius(clock, mode)
                    else:
                        radius = timedelta(minutes=30 if mode == "around" else 5)
                        start, end = clock - radius, clock + radius
                tag = f"{day_tag}_{mode}".lstrip("_")
            elif daypart_name is not None:
                lo_h, hi_h = _DAYPARTS[daypart_name]
                start = anchor_day + timedelta(hours=lo_h)
                end = anchor_day + timedelta(hours=hi_h)
                base_lbl = day_tag or "this"
                tag = f"{base_lbl}_{'evening' if daypart_name == 'tonight' else daypart_name}"
            elif has_day_anchor:
                start = anchor_day
                end = now if day_tag == "today" else anchor_day + timedelta(days=1)
                tag = day_tag

    if language is not None:
        used_indices = {
            i for source, used in zip(sources, consumed, strict=True) if used for i in source
        }
        remaining_tokens = [token for i, token in enumerate(original) if i not in used_indices]
    else:
        remaining_tokens = [tok for tok, used in zip(tokens, consumed, strict=True) if not used]
    visual = _clean_visual_tokens(remaining_tokens, stripped_time=any(consumed))
    result: dict[str, Any] = {
        "visualQuery": language.strip_command(visual) if language is not None else visual
    }
    if start is not None and end is not None and tag:
        if localized:
            start_ms = now_epoch_ms if start is now else _local_epoch_ms(start, end=False)
            end_ms = now_epoch_ms if end is now else _local_epoch_ms(end, end=True)
            if end_ms <= start_ms:
                raise ValueError("The search time window contains no elapsed time")
        else:
            start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
        result.update(startTime=start_ms, endTime=end_ms, timeTag=tag)
    return result
