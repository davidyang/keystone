"""Dutch visual vocabulary and aliases for Keystone's temporal grammar."""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable, Iterator
from datetime import date

from ..taxonomy import VEHICLE_MAKE_ALIASES, VEHICLE_MAKES

NAME = "Dutch"

# Inflections are explicit so unknown words, identifiers and compounds stay intact.
_OBJECTS = {
    "person": "persoon iemand",
    "people": "personen mensen",
    "man": "man",
    "men": "mannen",
    "woman": "vrouw",
    "women": "vrouwen",
    "child": "kind",
    "children": "kinderen",
    "car": "auto",
    "cars": "auto's auto’s wagens",
    "van": "bestelbus bestelwagen busje",
    "vans": "bestelbussen bestelwagens busjes",
    "truck": "vrachtwagen vrachtauto truck",
    "trucks": "vrachtwagens vrachtauto's vrachtauto’s",
    "bicycle": "fiets",
    "bicycles": "fietsen",
    "cyclist": "fietser",
    "cyclists": "fietsers",
    "motorcycle": "motorfiets",
    "motorcycles": "motorfietsen",
    "dog": "hond",
    "dogs": "honden",
    "cat": "kat poes",
    "cats": "katten poezen",
    "bird": "vogel",
    "birds": "vogels",
    "package": "pakket pakje",
    "packages": "pakketten pakjes",
    "backpack": "rugzak",
    "backpacks": "rugzakken",
    "delivery person": "bezorger pakketbezorger postbode",
    "delivery people": "bezorgers pakketbezorgers postbodes",
    "delivery van": "bezorgbus bezorgwagen",
    "jacket": "jas",
    "jackets": "jassen",
    "coat": "regenjas",
    "hoodie": "capuchontrui",
    "hat": "hoed",
    "bag": "tas",
    "box": "doos",
    "boxes": "dozen",
    "umbrella": "paraplu",
    "driveway": "oprit",
    "door": "deur",
    "front door": "voordeur",
    "gate": "poort hek",
    "garden": "tuin",
    "street": "straat",
    "house": "huis",
}
_COLOR_FORMS = {
    "red": "rood rode",
    "white": "wit witte",
    "black": "zwart zwarte",
    "blue": "blauw blauwe",
    "green": "groen groene",
    "gray": "grijs grijze",
    "yellow": "geel gele",
    "brown": "bruin bruine",
    "orange": "oranje",
    "purple": "paars paarse",
    "pink": "roze",
    "silver": "zilver zilveren zilverkleurig zilverkleurige zilvergrijs zilvergrijze zilver-grijs zilver-grijze",
    "gold": "goud gouden goudkleurig goudkleurige",
    "beige": "beigekleurig beigekleurige",
    "dark blue": "donkerblauw donkerblauwe",
    "light blue": "lichtblauw lichtblauwe",
    "dark gray": "donkergrijs donkergrijze antraciet antracietgrijs antracietgrijze",
    "light gray": "lichtgrijs lichtgrijze",
    "maroon": "bordeauxrood bordeauxrode",
}
_CYCLING_FORMS = ("fietst", "fietste", "fietsten")
_RIDING = "riding a bicycle"
_GROUPS = {
    **_OBJECTS,
    **_COLOR_FORMS,
    "walking": "loopt lopen liep liepen wandelend wandelt wandelen wandelde wandelden",
    "running": "rent rennen rende renden rennend hardloopt hardlopen",
    "driving": "rijdt rijden rijdend",
    "parking": "parkeert parkeren parkeerde parkeerden",
    "parked": "geparkeerd geparkeerde",
    "arriving": "arriveert aankomt aankomen",
    "entering": "betreedt binnenkomt binnenkomen",
    "leaving": "vertrekt vertrekken weggaat weggaan",
    "approaching": "nadert naderen",
    "carrying": "draagt dragen droeg droegen",
    "dropping off": "bezorgt bezorgen aflevert afleveren",
    "with": "met",
    "without": "zonder",
    "next to": "naast",
    "behind": "achter",
    "towards": "richting naar",
    "near": "bij",
    "past": "langs voorbij",
    "not": "niet",
    "no": "geen",
    "nothing": "niets niks",
    "nobody": "niemand",
    "never": "nooit",
    "nowhere": "nergens",
    "the": "het",
    "and": "en",
    "a": "een",
}

_VISUAL = {
    **{word: english for english, forms in _GROUPS.items() for word in forms.split()},
    **{form: _RIDING for form in (*_CYCLING_FORMS, "fietsend", "gefietst")},
    **{f"die {form}": _RIDING for form in _CYCLING_FORMS},
    "aan het fietsen": _RIDING,
    "op een fiets": "on a bicycle",
    "op de fiets": "on a bicycle",
    "beige auto": "beige car",
    "komt binnen": "entering",
    "loopt naar binnen": "walking inside",
    "loopt naar buiten": "walking outside",
    "gaat naar binnen": "entering",
    "gaat naar buiten": "leaving",
    "gaat weg": "leaving",
    "loopt weg": "walking away",
    "rijdt weg": "driving away",
    "rijdt voorbij": "driving past",
    "loopt voorbij": "walking past",
    "komt aan": "arriving",
    "komt dichterbij": "approaching",
    "levert af": "dropping off",
    "zet een pakket neer": "dropping off a package",
    "voor de": "in front of the",
    "de voordeur": "the front door",
    "het hek": "the gate",
    "de oprit": "the driveway",
    "met pet": "wearing a cap",
    "met een pet": "wearing a cap",
}
# Longest phrases win. Apostrophes and hyphens extend the same token.
_VISUAL_TOKEN_CHARS = r"[\w'’\-]"
_VISUAL_PATTERN = re.compile(
    rf"(?<!{_VISUAL_TOKEN_CHARS})(?:"
    + "|".join(
        re.escape(phrase).replace(r"\ ", r"\s+")
        for phrase in sorted(_VISUAL, key=len, reverse=True)
    )
    + rf")(?!{_VISUAL_TOKEN_CHARS})",
    re.IGNORECASE,
)
_SHARED_WORDS = frozenset({"auto", "en", "kind", "man", "met", "rent", "rode", "truck", "wit"})
_COMMAND = re.compile(
    r"^(?:toon(?: mij)?|laat(?: me| mij)? zien|zoek(?: naar)?|vind)"
    r"(?: (?:alle|de|een))?(?: (?:gebeurtenissen|beelden) (?:van|met))?(?:\s+|$)",
    re.IGNORECASE,
)

_COLORS = "|".join(form for forms in _COLOR_FORMS.values() for form in forms.split())
_COLOR_WORDS = frozenset(_COLORS.split("|"))
_CLOTHING = r"(?:jas|regenjas|capuchontrui|hoed)"
_WEARING = re.compile(
    rf"\b(?:met|draagt|dragen)\s+(?:een\s+)?(?=(?:(?:{_COLORS})\s+)?{_CLOTHING}\b)", re.IGNORECASE
)
_ROUTE_PLACES = "|".join(
    form
    for place in ("house", "driveway", "front door", "door", "gate", "garden", "street")
    for form in _OBJECTS[place].split()
)
# A Dutch relative clause can put the cycling verb after the route.
_CYCLING_ROUTE = re.compile(
    rf"(?<!{_VISUAL_TOKEN_CHARS})(?:die\s+)?(?:langs|voorbij)\s+(?P<article>de|het|een)\s+"
    rf"(?P<place>{_ROUTE_PLACES}|garage)\s+(?:(?P<negation>niet|nooit)\s+)?(?:{'|'.join(_CYCLING_FORMS)})"
    rf"(?!{_VISUAL_TOKEN_CHARS})",
    re.IGNORECASE,
)


def strip_command(query: str) -> str:
    return _COMMAND.sub("", query)


def translate_visual(query: str) -> str:
    query = _WEARING.sub("wearing a ", query)

    def reorder_route(match: re.Match[str]) -> str:
        negation = match["negation"]
        prefix = _VISUAL[negation.lower()] + " " if negation else ""
        article = "a" if match["article"].lower() == "een" else "the"
        return f"{prefix}{_RIDING} past {article} {match['place']}"

    query = _CYCLING_ROUTE.sub(reorder_route, query)

    def replace(match: re.Match[str]) -> str:
        phrase = _phrase(match)
        english = _VISUAL[phrase]
        return match[0] if english == phrase or _preserve_homograph(match) else english

    return _VISUAL_PATTERN.sub(replace, query)


_NUMBERS = {
    word: number
    for number, word in enumerate(
        "nul een twee drie vier vijf zes zeven acht negen tien elf twaalf dertien veertien "
        "vijftien zestien zeventien achttien negentien twintig eenentwintig tweeëntwintig drieëntwintig".split()
    )
}
_NUMBERS.update({"één": 1, "tweeentwintig": 22, "drieentwintig": 23})
_WEEKDAYS = dict(
    zip(
        "maandag dinsdag woensdag donderdag vrijdag zaterdag zondag".split(),
        "monday tuesday wednesday thursday friday saturday sunday".split(),
        strict=True,
    )
)
_MONTHS = dict(
    zip(
        "januari februari maart april mei juni juli augustus september oktober november december".split(),
        "january february march april may june july august september october november december".split(),
        strict=True,
    )
)
_UNITS = {
    "minuut": "minute",
    "minuten": "minutes",
    "uur": "hour",
    "uren": "hours",
    "dag": "day",
    "dagen": "days",
    "week": "week",
    "weken": "weeks",
    "maand": "month",
    "maanden": "months",
}
_SPANS = {
    "vandaag": "today",
    "gisteren": "yesterday",
    "eergisteren": "2 days ago",
    "vannacht": "recent_overnight",
    "afgelopen nacht": "last night",
    "afgelopen weekend": "last weekend",
    "vorig weekend": "last weekend",
    "dit weekend": "this weekend",
    "afgelopen week": "last week",
    "vorige week": "last week",
    "deze week": "this week",
    "vanochtend": "this morning",
    "vanmorgen": "this morning",
    "vanmiddag": "this afternoon",
    "vanavond": "this evening",
    "gisterochtend": "yesterday morning",
    "gistermiddag": "yesterday afternoon",
    "gisteravond": "yesterday evening",
    "ochtend": "morning",
    "middag": "afternoon",
    "avond": "evening",
}
_BOUNDS = {
    "om": "at",
    "rond": "around",
    "vanaf": "since",
    "na": "after",
    "voor": "before",
    "tot": "until",
}


def _alternatives(terms: Iterable[str]) -> str:
    return "(?:" + "|".join(sorted(terms, key=len, reverse=True)) + ")"


_QTY = rf"(?:half|[0-9]{{1,6}}|{_alternatives(_NUMBERS)})"
_UNIT = _alternatives(_UNITS)
_HOUR = r"(?:[01]?[0-9]|2[0-3])"
_CLOCK_NAMES = {"middaguur": "12:00", "middernacht": "00:00"}
_EXPLICIT_CLOCK = rf"(?:{_HOUR}[:.][0-5][0-9]|(?:het )?{_alternatives(_CLOCK_NAMES)})"
_CLOCK = rf"(?:{_EXPLICIT_CLOCK}|{_HOUR}|{_alternatives(_NUMBERS)})"
_MARKED_CLOCK = rf"(?:{_EXPLICIT_CLOCK}(?: uur)?|{_CLOCK} uur)"
_CLOCK_CONNECTOR = r"(?:en|tot)"
# Do not match a shorter clock by backtracking past its hour marker.
_CLOCK_END = r"(?! (?:uur|geleden)\b)"
_CLOCK_RANGE = (
    rf"(?:tussen|van) (?=(?:{_MARKED_CLOCK} {_CLOCK_CONNECTOR}|"
    rf"{_CLOCK} {_CLOCK_CONNECTOR} {_MARKED_CLOCK}(?!\S)))"
    rf"(?P<start>{_CLOCK})(?: uur)? {_CLOCK_CONNECTOR} (?P<end>{_CLOCK})(?: uur)?{_CLOCK_END}"
)
_CLOCK_BOUND = (
    rf"(?P<bound>{_alternatives(_BOUNDS)}) (?={_MARKED_CLOCK}(?!\S))"
    rf"(?P<clock>{_CLOCK})(?: uur)?{_CLOCK_END}"
)
_CUTOFFS = {term: _BOUNDS[term] for term in ("vanaf", "na", "voor", "tot")}
_CUTOFF = _alternatives(_CUTOFFS)
_DURATION = (
    rf"(?:in de )?afgelopen (?:(?P<rolling>{_QTY}) )?(?P<rolling_unit>{_UNIT})"
    rf"|(?:(?P<ago_bound>{_CUTOFF}) )?(?P<ago>{_QTY}) (?P<ago_unit>{_UNIT}) geleden"
)
_DMY = (
    r"(?:op )?(?P<day>[0-9]{1,2})(?P<sep>[-/])(?P<month>[0-9]{1,2})"
    r"(?:(?P=sep)(?P<year>[0-9]{4}|[0-9]{2}))?"
)
_SLASH_DATE = re.compile(r"[0-9]{1,2}/[0-9]{1,2}(?:/[0-9]{2,4})?")
_WEEKDAY = _alternatives(_WEEKDAYS)
_MONTH = _alternatives(_MONTHS)
_WEEKDAY_RANGE = (
    rf"(?:(?:van|tussen) )?(?P<first>{_WEEKDAY}) (?:tot en met|tot|en) (?P<last>{_WEEKDAY})"
)
_DAY = rf"(?:(?P<modifier>op|afgelopen|vorige|deze) )?(?P<weekday>{_WEEKDAY})"
_MONTH_DAY = (
    rf"(?:(?P<date_bound>op|{_CUTOFF}) |(?:van|tussen) (?P<first_date>[0-9]{{1,2}}) "
    rf"(?:tot en met|tot|en) )?"
    rf"(?P<month_day>[0-9]{{1,2}}) (?P<month_name>{_MONTH})(?P<date_year> [0-9]{{4}})?"
)
_SHARED_MONTHS = frozenset(month for month, english in _MONTHS.items() if month == english)
_MONTH_SPAN = rf"(?P<prep>in|tijdens) (?P<span_month>{_MONTH})(?P<span_year> [0-9]{{4}})?"
_NAMED_SPAN = rf"(?:op |in de )?(?P<span>{_alternatives(_SPANS)})(?P<part> ochtend| middag| avond)?"
_ENGLISH_DAYPART = (
    r"(?P<english_span>(?:this|yesterday|in the) "
    r"(?P<english_part>morning|afternoon|evening)|tonight)"
)
_TEMPORAL_PATTERN = re.compile(
    r"(?<!\S)(?:"
    + "|".join(
        (
            _CLOCK_RANGE,
            _CLOCK_BOUND,
            _WEEKDAY_RANGE,
            _MONTH_DAY,
            _MONTH_SPAN,
            _DMY,
            _NAMED_SPAN,
            _ENGLISH_DAYPART,
            _DURATION,
            _DAY,
        )
    )
    + r")(?!\S)"
)


_DAYPART_HOURS = {
    "morning": range(5, 12),
    "afternoon": range(12, 18),
    "evening": range(18, 24),
    "night": (*range(18, 24), *range(6)),
}


def _qualified_daypart(alias: str) -> str:
    prefix, space, part = alias.rpartition(" ")
    if part in {"morning", "afternoon", "evening", "tonight"}:
        return f"{prefix}{space}@{part}"
    return alias


def _clock(value: str, daypart: str | None, *, range_end: bool = False) -> str:
    clock_name = value.removeprefix("het ")
    normalized = _CLOCK_NAMES.get(clock_name, value.replace(".", ":"))
    hour_text, separator, minute_text = normalized.partition(":")
    hour = int(_NUMBERS.get(hour_text, hour_text))
    minute = int(minute_text) if separator else 0
    if daypart is not None:
        hours = _DAYPART_HOURS[daypart]
        at_boundary = (hours[-1] + 1) % 24
        allowed = (*hours, at_boundary) if range_end and minute == 0 else hours
        # A leading zero or an hour with minutes is an explicit 24-hour time.
        if not separator and not hour_text.startswith("0") and 1 <= hour <= 12:
            hour = next((h for h in allowed if h % 12 == hour % 12), hour)
        if hour not in allowed:
            raise ValueError(f"Explicit clock time conflicts with the {daypart} daypart")
    return f"{hour:02d}:{minute:02d}"


def _clock_daypart(matches: list[re.Match[str]]) -> str | None:
    parts = set()
    for match in matches:
        span = _SPANS.get(match["span"], "")
        if match["english_span"]:
            parts.add(match["english_part"] or "evening")
        elif span in {"last night", "recent_overnight"}:
            parts.add("night")
        elif span:
            part = _SPANS[match["part"].strip()] if match["part"] else span.split()[-1]
            if part in _DAYPART_HOURS:
                parts.add(part)
    if len(parts) > 1:
        raise ValueError("The search contains conflicting daypart qualifiers")
    return next(iter(parts), None)


def _quantity(value: str | None) -> str:
    if value is None:
        return ""
    if value == "half":
        return "half an "
    return f"{_NUMBERS.get(value, value)} "


def temporal_aliases(query: str) -> Iterator[tuple[int, int, str]]:
    """Yield source spans and canonical temporal syntax over normalized whitespace tokens."""
    matches = list(_TEMPORAL_PATTERN.finditer(query))
    daypart = _clock_daypart(matches) if any(m["start"] or m["bound"] for m in matches) else None
    for match in matches:
        fields = match.groupdict()
        if fields["start"]:
            start = _clock(fields["start"], daypart)
            end = _clock(fields["end"], daypart, range_end=True)
            alias = f"between {start} and {end}"
        elif fields["bound"]:
            alias = f"{_BOUNDS[fields['bound']]} {_clock(fields['clock'], daypart)}"
        elif fields["first"]:
            alias = f"from {_WEEKDAYS[fields['first']]} to {_WEEKDAYS[fields['last']]}"
        elif fields["month_name"]:
            year = fields["date_year"] or ""
            month_year = _MONTHS[fields["month_name"]] + year
            day = f"{fields['month_day']} {month_year}"
            if fields["first_date"]:
                alias = f"from {fields['first_date']} {month_year} to {day}"
            else:
                cutoff = _CUTOFFS.get(fields["date_bound"])
                alias = f"@{cutoff} {day}" if cutoff else f"on {day}"
        elif fields["span_month"]:
            year = fields["span_year"] or ""
            alias = f"in {_MONTHS[fields['span_month']]}{year}"
        elif fields["sep"]:
            # An English "on" marks a slash date for the native parser, even with Dutch visual terms.
            prefix = query[max(0, match.start() - 4) : match.start()]
            if fields["sep"] == "/" and prefix in {"on ", " on "}:
                continue
            day, month, raw_year = int(fields["day"]), int(fields["month"]), fields["year"]
            year = int(raw_year) if raw_year else 2000
            if raw_year and len(raw_year) == 2:
                year += 2000 if year < 70 else 1900
            try:
                day_anchor = date(year, month, day)
            except ValueError:
                # A bad DMY token must not be reinterpreted as a US-style slash date.
                alias = "invalid_local_date"
            else:
                alias = (
                    day_anchor.isoformat()
                    if raw_year
                    else f"{day} {calendar.month_name[month].lower()}"
                )
        elif fields["span"]:
            alias = _SPANS[fields["span"]]
            if fields["part"]:
                alias += " " + _SPANS[fields["part"].strip()]
            alias = _qualified_daypart(alias)
        elif fields["english_span"]:
            alias = _qualified_daypart(fields["english_span"])
        elif fields["rolling_unit"]:
            alias = f"last {_quantity(fields['rolling'])}{_UNITS[fields['rolling_unit']]}"
        elif fields["ago"]:
            bound = fields["ago_bound"]
            prefix = f"@{_CUTOFFS[bound]} " if bound else ""
            alias = f"{prefix}{_quantity(fields['ago'])}{_UNITS[fields['ago_unit']]} ago"
        else:
            modifier = {
                None: "",
                "op": "on ",
                "afgelopen": "last ",
                "vorige": "last ",
                "deze": "this ",
            }
            alias = modifier[fields["modifier"]] + _WEEKDAYS[fields["weekday"]]
        yield match.start(), match.end(), alias


def _phrase(match: re.Match[str]) -> str:
    return " ".join(match[0].lower().split())


_ENGLISH_CONTEXT = {
    "auto": re.compile(r"\s+(?:parts|insurance|shop|repair|body)\b", re.IGNORECASE),
    "kind": re.compile(r"\s+(?:of|person|man|woman|child|and|to|enough)\b", re.IGNORECASE),
    "met": re.compile(r"\s+(?:his|her|their|my|our|your)\b", re.IGNORECASE),
    "en": re.compile(r"\s+route\b", re.IGNORECASE),
}
_NEXT_VISUAL_WORD = re.compile(rf"\s+(\w+(?:['’\-]\w+)*)(?!{_VISUAL_TOKEN_CHARS})")
_ENGLISH_DETERMINER = r"(?:a|an|the|this|that|my|his|her|their|our|your)"
_ENGLISH_SUBJECT = re.compile(
    rf"\b(?:who|she|he|they|we|you|i|{_ENGLISH_DETERMINER}\s+[^\W\d_]+)\s+$",
    re.IGNORECASE,
)
_AFTER_ENGLISH_DETERMINER = re.compile(rf"\b{_ENGLISH_DETERMINER}\s+$", re.IGNORECASE)
_ENGLISH_RENT_PREFIX = re.compile(r"\b(?:for|to)\s+$", re.IGNORECASE)
_ENGLISH_RENT_SUFFIX = re.compile(rf"\s+(?:{_ENGLISH_DETERMINER}|out)\b", re.IGNORECASE)
# Use source-language object forms, Dutch loanwords and neutral vehicle makes.
_KNOWN_MAKES = VEHICLE_MAKES | VEHICLE_MAKE_ALIASES
_DUTCH_OBJECT_TERMS = _KNOWN_MAKES | frozenset(
    term for forms in _OBJECTS.values() for term in forms.split()
)
_NEGATION_WORDS = " ".join(
    _GROUPS[term] for term in ("not", "no", "nothing", "nobody", "never", "without", "nowhere")
).split()
_DUTCH_NEGATION = re.compile(rf"\b{_alternatives(_NEGATION_WORDS)}\b", re.IGNORECASE)


def _preserve_homograph(match: re.Match[str]) -> bool:
    phrase = _phrase(match)
    before = match.start()
    left = match.string[max(0, before - 24) : before]
    if phrase in {"rode", "met", "rent"} and _ENGLISH_SUBJECT.search(left):
        return True
    if phrase == "kind" and _AFTER_ENGLISH_DETERMINER.search(left):
        return True
    if phrase == "rent":
        return _ENGLISH_RENT_PREFIX.search(left) is not None or (
            _ENGLISH_RENT_SUFFIX.match(match.string, match.end()) is not None
        )
    if phrase == "rode":
        following = _NEXT_VISUAL_WORD.match(match.string, match.end())
        return following is None or following[1].lower() not in _DUTCH_OBJECT_TERMS
    context = _ENGLISH_CONTEXT.get("auto" if phrase == "beige auto" else phrase)
    return context is not None and context.match(match.string, match.end()) is not None


def is_visual_term(word: str) -> bool:
    word = word.lower()
    return _VISUAL.get(word, word) != word


def has_negation(query: str) -> bool:
    return _DUTCH_NEGATION.search(query) is not None


def is_proper_name(match: re.Match[str]) -> bool:
    words = match[0].lower().split()
    if any(word in _SPANS or word in _WEEKDAYS or word in _MONTHS for word in words):
        return False
    if all(word in _VISUAL for word in words):
        return False
    # Colour descriptions of known vehicle makes remain visual phrases in any position.
    return words[0] not in _COLOR_WORDS or words[1] not in _KNOWN_MAKES


def detect_temporal(query: str) -> bool:
    normalized = " ".join(token.strip(",.!?;:()[]{}").lower() for token in query.split())
    for match in _TEMPORAL_PATTERN.finditer(normalized):
        if match["english_span"] or _SLASH_DATE.fullmatch(match[0]):
            continue
        if match["month_name"] in _SHARED_MONTHS and not (match["date_bound"] or match["first_date"]):
            continue
        if match["span_month"] in _SHARED_MONTHS and match["prep"] == "in":
            continue
        return True
    return False


def detect_visual(query: str, dutch_command: bool = False) -> bool:
    if _COMMAND.match(query):
        return True
    for match in _VISUAL_PATTERN.finditer(query):
        if _preserve_homograph(match):
            continue
        phrase = _phrase(match)
        if phrase == "rode" or phrase not in _SHARED_WORDS:
            return True
        if dutch_command and _VISUAL[phrase] != phrase:
            return True
    return False
