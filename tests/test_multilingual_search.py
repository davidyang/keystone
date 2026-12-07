from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from keystone.config import Config, load_config
from keystone.languages import LANGUAGES, select_language, translate_dictionary
from keystone.ram_tags import RamTagVocabulary
from keystone.search import SearchService
from keystone.temporal import parse_time_window
from keystone.ucp4 import decode_message, make_request

TZ = ZoneInfo("Europe/Amsterdam")
DUTCH = LANGUAGES["nl"]


def ms(value: str) -> int:
    stamp = datetime.fromisoformat(value)
    return int((stamp if stamp.tzinfo else stamp.replace(tzinfo=TZ)).timestamp() * 1000)


NOW = ms("2026-12-03 17:00")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("rode auto", "red car"),
        ("witte bestelbus", "white van"),
        ("persoon met blauwe jas", "person wearing a blue jacket"),
        ("vrouw draagt rode jas", "woman wearing a red jacket"),
        ("man met rugzak", "man with backpack"),
        ("bezorger met pakket", "delivery person with package"),
        ("blauwe bestelbussen", "blue vans"),
        ("zwarte katten en bruine honden", "black cats and brown dogs"),
        ("kinderen met gele rugzakken", "children with yellow backpacks"),
        ("groene vrachtwagen rijdt weg", "green truck driving away"),
        ("witte MAN vrachtwagen", "white MAN truck"),
        ("fietser rijdt voorbij", "cyclist driving past"),
        ("vrouw loopt naar binnen", "woman walking inside"),
        ("persoon nadert de voordeur", "person approaching the front door"),
        ("bezorger zet een pakket neer", "delivery person dropping off a package"),
        ("zwarte cat naast white van", "black cat next to white van"),
        ("geen witte Tesla AB-123-C bij Jan de Vries", "no white Tesla AB-123-C near Jan de Vries"),
        ("auto 12-KAT-3 naast katapult 42", "car 12-KAT-3 next to katapult 42"),
        ('rode auto "Zwarte Kat"', 'red car "Zwarte Kat"'),
        ("kind of driveway", "kind of driveway"),
        ("person who rode a bike", "person who rode a bike"),
    ],
)
def test_dictionary(query, expected):
    assert translate_dictionary(query, DUTCH, ()) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("donkerblauwe auto", "dark blue car"),
        ("lichtgrijze auto's", "light gray cars"),
        ("goudkleurige bestelbus", "gold van"),
        ("beigekleurige auto", "beige car"),
        ("antracietgrijze auto", "dark gray car"),
        ("bordeauxrode auto", "maroon car"),
        ("persoon bij Zilveren Kruis", "person near Zilveren Kruis"),
        ("persoon naast Zilveren Tesla", "person next to silver Tesla"),
        ("red car beside a beige van", "red car beside a beige van"),
        ("the beige auto parts shop", "the beige auto parts shop"),
        ("personen die langs de oprit fietsten", "people riding a bicycle past the driveway"),
        ("persoon die langs het huis niet fietste", "person not riding a bicycle past the house"),
        ("persoon die fietst", "person riding a bicycle"),
        ("iemand aan het fietsen", "person riding a bicycle"),
        ("man fietst voorbij", "man riding a bicycle past"),
        ("man wandelde naar de voordeur", "man walking towards the front door"),
    ],
)
def test_vehicle_colours_and_activity_dictionary(query, expected):
    assert translate_dictionary(query, DUTCH, ()) == expected


def test_dictionary_protects_vehicle_nicknames_case_insensitively():
    assert translate_dictionary("rode bestelbus naast Rode Auto", DUTCH, ("rode auto",)) == (
        "red van next to Rode Auto"
    )


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("vandaag", "12-03 00:00", "12-03 17:00"),
        ("gisteren", "12-02 00:00", "12-03 00:00"),
        ("eergisteren", "12-01 00:00", "12-02 00:00"),
        ("vannacht", "12-02 18:00", "12-03 06:00"),
        ("afgelopen nacht", "12-02 18:00", "12-03 06:00"),
        ("vanochtend", "12-03 05:00", "12-03 12:00"),
        ("vanmiddag", "12-03 12:00", "12-03 18:00"),
        ("vanavond", "12-03 18:00", "12-04 00:00"),
        ("vorige week", "11-23 00:00", "11-30 00:00"),
        ("deze week", "11-30 00:00", "12-03 17:00"),
        ("afgelopen weekend", "11-28 00:00", "11-30 00:00"),
        ("afgelopen twee uur", "12-03 15:00", "12-03 17:00"),
        ("in de afgelopen half uur", "12-03 16:30", "12-03 17:00"),
        ("drie dagen geleden", "11-30 00:00", "12-01 00:00"),
        ("tussen 14 en 16 uur", "12-03 14:00", "12-03 16:00"),
        ("tussen twee uur en vier uur", "12-03 02:00", "12-03 04:00"),
        ("tussen 14.30 en 16:15", "12-03 14:30", "12-03 16:15"),
        ("gisteren tussen 14 en 16 uur", "12-02 14:00", "12-02 16:00"),
        ("gisteren om 15:30", "12-02 15:25", "12-02 15:35"),
        ("gisteren om drie uur", "12-02 02:55", "12-02 03:05"),
        ("gisteren avond", "12-02 18:00", "12-03 00:00"),
        ("gisteravond", "12-02 18:00", "12-03 00:00"),
        ("afgelopen maandag", "11-30 00:00", "12-01 00:00"),
        ("van maandag tot en met woensdag", "11-30 00:00", "12-03 00:00"),
        ("in november", "11-01 00:00", "12-01 00:00"),
        ("op 2 december", "12-02 00:00", "12-03 00:00"),
        ("op 03-12-2026", "12-03 00:00", "12-04 00:00"),
        ("03/12/2026", "12-03 00:00", "12-04 00:00"),
        ("03/12/26", "12-03 00:00", "12-04 00:00"),
        ("03/12", "12-03 00:00", "12-04 00:00"),
    ],
)
def test_dutch_time_window(phrase, start, end):
    result = parse_time_window(f"Zoek naar een hond {phrase}", NOW, TZ.key, language=DUTCH)
    assert result["visualQuery"] == "hond"
    assert result["startTime"] == ms(f"2026-{start}")
    assert result["endTime"] == ms(f"2026-{end}")
    assert result["timeTag"]


@pytest.mark.parametrize(
    ("query", "now", "start", "end"),
    [
        ("vannacht", "2026-12-03 03:00", "2026-12-02 18:00", "2026-12-03 03:00"),
        ("vannacht", "2026-12-03 21:00", "2026-12-03 18:00", "2026-12-03 21:00"),
        ("afgelopen nacht", "2026-12-03 21:00", "2026-12-02 18:00", "2026-12-03 06:00"),
        ("29-03-2026", "2026-04-02 15:00", "2026-03-29 00:00+01:00", "2026-03-30 00:00+02:00"),
        ("25-10-2026", "2026-11-02 15:00", "2026-10-25 00:00+02:00", "2026-10-26 00:00+01:00"),
        (
            "afgelopen twee uur",
            "2026-03-29 04:15",
            "2026-03-29 01:15+01:00",
            "2026-03-29 04:15+02:00",
        ),
        (
            "twee uur geleden",
            "2026-03-29 04:15",
            "2026-03-29 00:45+01:00",
            "2026-03-29 01:45+01:00",
        ),
        (
            "tussen 02:30 en 03:30",
            "2026-03-29 15:00",
            "2026-03-29 03:00+02:00",
            "2026-03-29 03:30+02:00",
        ),
        (
            "tussen 02:10 en 02:20",
            "2026-10-25 15:00",
            "2026-10-25 02:10+02:00",
            "2026-10-25 02:20+01:00",
        ),
        (
            "vanaf 02:45",
            "2026-10-25 02:30+01:00",
            "2026-10-25 02:45+02:00",
            "2026-10-25 02:30+01:00",
        ),
    ],
)
def test_night_and_clock_changes(query, now, start, end):
    result = parse_time_window(query, ms(now), TZ.key, language=DUTCH)
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


def test_unconsumed_and_named_temporal_text():
    query = 'rode auto 31-02-2026 12/31 "gisteren" bij Zaterdag'
    assert parse_time_window(query, NOW, TZ.key, language=DUTCH, protected_names=("Zaterdag",)) == {
        "visualQuery": query
    }
    # Keep unmatched local aliases as typed, even when the parser selected another filter.
    assert (
        parse_time_window("hond vorige week vanochtend", NOW, TZ.key, language=DUTCH)["visualQuery"]
        == "hond vanochtend"
    )


@pytest.mark.parametrize(
    ("query", "default", "expected"),
    [
        ("blue car yesterday", "en", None),
        ("blue car 12/3", "en", None),
        ("kind man in a van", "en", None),
        ("person who rode a bike", "en", None),
        ("rode truck", "en", DUTCH),
        ("red car gisteren?", "en", DUTCH),
        ("red van 03-12-2026", "en", DUTCH),
        ('white van "Rode Auto"', "en", None),
        ("Rode Auto", "en", None),
        ("AB-KAT-12", "en", None),
        ("auto", "nl", DUTCH),
    ],
)
def test_auto_selection(query, default, expected):
    assert select_language(query, "auto", default, ("Rode Auto",)) is expected


def service(config):
    embed = SimpleNamespace(
        embed_text=AsyncMock(return_value=[0.25] * 768), model_name="clip-ViT-L-14", dimensions=768
    )
    svc = SearchService(
        config,
        SimpleNamespace(timezone=TZ.key),
        embed,
        RamTagVocabulary(),
        client_ssl_context=None,
        search_fingerprint=None,
        media_fingerprint="",
    )
    return svc, embed


@pytest.mark.parametrize(
    ("query", "visual", "object_types"),
    [
        ("zilveren auto gisteren", "silver car", ["vehicle"]),
        ("zilvergrijze auto gisteren", "silver car", ["vehicle"]),
        ("zilverkleurige auto gisteren", "silver car", ["vehicle"]),
        ("zilver-grijze auto gisteren", "silver car", ["vehicle"]),
        ("Zilveren Tesla gisteren", "silver Tesla", ["vehicle"]),
        ("beige auto gisteren", "beige car", ["vehicle"]),
        ("grijze auto gisteren", "gray car", ["vehicle"]),
        (
            "persoon die gisteren langs het huis fietste",
            "person riding a bicycle past the house",
            ["person", "vehicle"],
        ),
        ("persoon op een fiets gisteren", "person on a bicycle", ["person", "vehicle"]),
        ("person op een fiets gisteren", "person on a bicycle", ["person", "vehicle"]),
        ("fietser gisteren", "cyclist", []),
        (
            "the person who rode past the house next to een zilveren auto gisteren",
            "the person who rode past the house next to a silver car",
            ["person", "vehicle"],
        ),
    ],
)
async def test_live_dutch_vehicle_query_matches_english_wire(monkeypatch, query, visual, object_types):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    config.search.translation.enabled = True
    svc, embed = service(config)
    responses = []
    for text in (query, f"{visual} yesterday"):
        request_id, request = make_request("NL_PARSE", {"querySentence": text})
        response = decode_message(await svc.handle_frame(request))
        assert response.header["id"] == request_id
        assert response.header["errorCode"] == 0
        responses.append(response.body)
        embed.embed_text.assert_awaited_with(visual)

    assert responses[0] == responses[1]
    assert responses[0]["objectTypes"] == object_types
    assert responses[0]["startTime"] == ms("2026-12-02 00:00")
    assert responses[0]["endTime"] == ms("2026-12-03 00:00")


async def test_default_search_keeps_the_english_wire_contract(monkeypatch):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    assert config.search.language == "en"
    assert not config.search.translation.enabled
    svc, embed = service(config)

    request_id, request = make_request("NL_PARSE", {"querySentence": "red car on 3/12/2026"})
    response = decode_message(await svc.handle_frame(request))

    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 0
    assert response.body["timeTag"] == "2026-03-12"
    assert response.body["objectTypes"] == ["vehicle"]
    assert response.body["model"] == "clip-ViT-L-14"
    assert response.body["dim"] == len(response.body["txtEmbed"]) == 768
    assert response.body["exact_match"] is False
    assert {tag for row in response.body["keyTags"] for tag in row["tags"]} <= svc.vocab.tags
    embed.embed_text.assert_awaited_once_with("red car")


@pytest.mark.parametrize(
    ("query", "visual", "start", "end"),
    [
        ("the man met a friend gisteren", "the man met a friend", "12-02 00:00", "12-03 00:00"),
        (
            "the man met a friend naast een rode auto gisteren",
            "the man met a friend next to a red car",
            "12-02 00:00",
            "12-03 00:00",
        ),
        (
            "a kind dog naast een rode auto gisteren",
            "a kind dog next to a red car",
            "12-02 00:00",
            "12-03 00:00",
        ),
        ("the woman rode fiets gisteren", "the woman rode bicycle", "12-02 00:00", "12-03 00:00"),
        ("person who rode past the house yesterday", "person who rode past the house", "12-02 00:00", "12-03 00:00"),
        ("rode auto yesterday between 2 pm and 4 pm", "red car", "12-02 14:00", "12-02 16:00"),
        ("red car gisteren", "red car", "12-02 00:00", "12-03 00:00"),
        ("red car 3/12/2026", "red car", "03-12 00:00", "03-13 00:00"),
        ("rode auto 3/12/2026", "red car", "12-03 00:00", "12-04 00:00"),
        ("rode auto on 3/12/2026", "red car", "03-12 00:00", "03-13 00:00"),
        ("red car op 3/12/2026", "red car", "12-03 00:00", "12-04 00:00"),
        ("red car e\u0301e\u0301n uur geleden", "red car", "12-03 15:30", "12-03 16:30"),
        (
            'rode auto bij "Cafe\u0301 Vandaag" afgelopen e\u0301e\u0301n uur',
            'red car near "Café Vandaag"',
            "12-03 16:00",
            "12-03 17:00",
        ),
    ],
)
async def test_auto_search_keeps_visual_and_time_evidence(monkeypatch, query, visual, start, end):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})

    assert (result["startTime"], result["endTime"]) == (ms(f"2026-{start}"), ms(f"2026-{end}"))
    embed.embed_text.assert_awaited_once_with(visual)


async def test_search_matches_canonically_equivalent_vehicle_nicknames():
    nickname = "Cafe\u0301 Vandaag"
    config = Config(vehicles={"ABC": nickname})
    config.search.language = "nl"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": "Café Vandaag naast witte bestelbus"})

    assert result["keyTags"][0] == {"matchedWord": nickname, "tags": ["vehicle"]}
    embed.embed_text.assert_awaited_once_with("Café Vandaag next to white van")


@pytest.mark.parametrize(
    ("query", "visual"),
    [
        ("zwarte kat gisteren", "black cat"),
        ("witte Tesla vorige week", "white Tesla"),
        ("hond afgelopen nacht", "dog"),
        ("fietser afgelopen twee uur", "cyclist"),
        ("rode auto gisteren tussen 14 en 16 uur", "red car"),
        ("gisteren", ""),
    ],
)
async def test_dutch_nl_parse_wire(monkeypatch, query, visual):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "nl"
    config.search.translation.enabled = True
    svc, embed = service(config)

    request_id, request = make_request("NL_PARSE", {"querySentence": query})
    response = decode_message(await svc.handle_frame(request))
    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 0
    assert set(response.body) == {
        "keyTags",
        "objectTypes",
        "txtEmbed",
        "model",
        "dim",
        "exact_match",
        "startTime",
        "endTime",
        "timeTag",
    }
    assert response.body["model"] == "clip-ViT-L-14"
    assert response.body["dim"] == len(response.body["txtEmbed"]) == 768
    assert response.body["startTime"] < response.body["endTime"]
    assert {tag for row in response.body["keyTags"] for tag in row["tags"]} <= svc.vocab.tags
    if visual == "red car":
        assert response.body["objectTypes"] == ["vehicle"]
        assert response.body["startTime"] == ms("2026-12-02 14:00")
        assert response.body["endTime"] == ms("2026-12-02 16:00")
    embed.embed_text.assert_awaited_once_with(visual)


async def test_nickname_resolved_before_semantic_tags():
    config = Config(vehicles={"ABC": "Zwarte Kat"})
    config.search.language = "nl"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": "Zwarte Kat naast witte bestelbus"})
    assert result["keyTags"][0] == {"matchedWord": "Zwarte Kat", "tags": ["vehicle"]}
    assert result["objectTypes"] == ["vehicle"]
    embed.embed_text.assert_awaited_once_with("Zwarte Kat next to white van")


@pytest.mark.parametrize(
    ("language", "enabled", "backend", "expected", "has_time"),
    [
        ("en", True, "dictionary", "rode auto gisteren", False),
        ("nl", False, "dictionary", "rode auto", True),
        ("nl", True, "none", "rode auto", True),
        ("auto", True, "dictionary", "red car", True),
    ],
)
async def test_language_and_translation_switches(language, enabled, backend, expected, has_time):
    config = Config()
    config.search.language = language
    config.search.translation.enabled = enabled
    config.search.translation.backend = backend
    svc, embed = service(config)
    result = await svc._handle_nl_parse({"querySentence": "rode auto gisteren"})
    assert ("startTime" in result) == has_time
    embed.embed_text.assert_awaited_once_with(expected)


def test_yaml_and_env_search_config(tmp_path, monkeypatch):
    file = tmp_path / "config.yaml"
    file.write_text("search:\n  language: NL\n  translation:\n    enabled: true\n")
    config = load_config(file)
    assert config.search.language == "nl"
    assert config.search.translation.enabled
    assert config.search.translation.backend == "dictionary"

    monkeypatch.setenv("KEYSTONE_SEARCH_LANGUAGE", " AUTO ")
    monkeypatch.setenv("KEYSTONE_SEARCH_AUTO_DEFAULT_LANGUAGE", "NL")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_ENABLED", "off")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_BACKEND", "none")
    config = load_config(file)
    assert config.search.language == "auto"
    assert config.search.auto_default_language == "nl"
    assert not config.search.translation.enabled
    assert config.search.translation.backend == "none"


@pytest.mark.parametrize(
    ("setting", "error"),
    [
        ("search: nl", "mapping"),
        ("search: {language: xx}", "search.language"),
        ("search: {auto_default_language: auto}", "search.auto_default_language"),
        ("search: {translation: true}", "mapping"),
        ("search: {translation: {enabled: 'false'}}", "search.translation.enabled"),
        ("search: {translation: {backend: network}}", "search.translation.backend"),
    ],
)
def test_invalid_search_config(tmp_path, setting, error):
    file = tmp_path / "config.yaml"
    file.write_text(setting)
    with pytest.raises(ValueError, match=error):
        load_config(file)


@pytest.mark.parametrize(
    ("query", "visual"),
    [
        ("person who rode past the house", "person who rode past the house"),
        ("person who rode past the house gisteren", "person who rode past the house"),
        ("rode auto gisteren", "red car"),
        ("rode fiets", "red bicycle"),
        ("person on a red bicycle yesterday", "person on a red bicycle"),
        (
            "person who rode past the house naast rode auto",
            "person who rode past the house next to red car",
        ),
        ("persoon bij Rode Kruis gisteren", "person near Rode Kruis"),
        ('persoon bij "Rode Kruis" gisteren', 'person near "Rode Kruis"'),
        ("witte Tesla gisteren", "white Tesla"),
        ("Rode Tesla gisteren", "red Tesla"),
        ("Rode Auto gisteren", "red car"),
        ("rode auto bij het Rode Kruis", "red car near the Rode Kruis"),
        ("persoon bij New Groene Poort", "person near New Groene Poort"),
        ("Rode auto naast witte Tesla NL-123-A", "red car next to white Tesla NL-123-A"),
    ],
)
async def test_review_visual_language_and_names(monkeypatch, query, visual):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    config.search.translation.enabled = True
    svc, embed = service(config)

    await svc._handle_nl_parse({"querySentence": query})
    embed.embed_text.assert_awaited_once_with(visual)


@pytest.mark.parametrize("query", ["rode", "person who rode past the house"])
def test_review_ambiguous_homograph_is_not_a_dutch_signal(query):
    assert select_language(query, "auto", "en", ()) is None


@pytest.mark.parametrize(
    ("query", "visual", "now", "start", "end"),
    [
        (
            "rode auto vannacht tussen 01 en 03 uur",
            "rode auto",
            "2026-12-03 04:00",
            "2026-12-03 01:00",
            "2026-12-03 03:00",
        ),
        (
            "persoon vannacht om 02:30",
            "persoon",
            "2026-12-03 04:00",
            "2026-12-03 02:25",
            "2026-12-03 02:35",
        ),
        (
            "kat afgelopen nacht tussen 23 en 02 uur",
            "kat",
            "2026-12-03 07:00",
            "2026-12-02 23:00",
            "2026-12-03 02:00",
        ),
        (
            "rode auto vannacht tussen 01 en 03 uur",
            "rode auto",
            "2026-12-03 02:00",
            "2026-12-03 01:00",
            "2026-12-03 02:00",
        ),
        (
            "auto gisteren tussen 14 en 16 uur",
            "auto",
            "2026-12-03 07:00",
            "2026-12-02 14:00",
            "2026-12-02 16:00",
        ),
        (
            "hond om 03:00",
            "hond",
            "2026-03-29 12:00",
            "2026-03-29 01:55+01:00",
            "2026-03-29 03:05+02:00",
        ),
        (
            "hond om 02:30",
            "hond",
            "2026-03-29 12:00",
            "2026-03-29 01:55+01:00",
            "2026-03-29 03:05+02:00",
        ),
        (
            "hond om 02:30",
            "hond",
            "2026-10-25 12:00",
            "2026-10-25 02:25+02:00",
            "2026-10-25 02:35+02:00",
        ),
        (
            "hond om 03:00",
            "hond",
            "2026-10-25 12:00",
            "2026-10-25 02:55+01:00",
            "2026-10-25 03:05+01:00",
        ),
        (
            "hond vannacht tussen 23 en 04 uur",
            "hond",
            "2026-03-29 12:00",
            "2026-03-28 23:00+01:00",
            "2026-03-29 04:00+02:00",
        ),
        (
            "hond vannacht",
            "hond",
            "2026-10-25 12:00",
            "2026-10-24 18:00+02:00",
            "2026-10-25 06:00+01:00",
        ),
        (
            "hond vannacht",
            "hond",
            "2026-03-29 12:00",
            "2026-03-28 18:00+01:00",
            "2026-03-29 06:00+02:00",
        ),
    ],
)
def test_review_overnight_and_dst(query, visual, now, start, end):
    result = parse_time_window(query, ms(now), TZ.key, language=DUTCH)
    assert result["visualQuery"] == visual
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    ("query", "now"),
    [
        ("auto tussen 02:10 en 02:20", "2026-03-29 12:00"),
        ("auto vannacht tussen 01 en 03 uur", "2026-12-03 19:00"),
    ],
)
def test_review_empty_explicit_window_is_reported(query, now):
    with pytest.raises(ValueError, match="time window"):
        parse_time_window(query, ms(now), TZ.key, language=DUTCH)


def test_review_default_english_keeps_upstream_spring_gap_behavior():
    result = parse_time_window("dog at 03:00", ms("2026-03-29 12:00"), TZ.key)
    assert (result["startTime"], result["endTime"]) == (
        ms("2026-03-29 02:55+01:00"),
        ms("2026-03-29 03:05+02:00"),
    )


@pytest.mark.parametrize(
    ("query", "visual"),
    [
        ("cyclist rode Alice's bike yesterday", "cyclist rode Alice's bike"),
        ("cyclist rode John's bicycle gisteren", "cyclist rode John's bicycle"),
        ("person who rode past the house", "person who rode past the house"),
        ("rode auto", "red car"),
        ("rode fiets", "red bicycle"),
        ("rode auto gisteren", "red car"),
        ("zoek naar auto", "car"),
        ("toon auto's", "cars"),
        ("zoek naar rode auto", "red car"),
        ("find a red car", "a red car"),
        ("person who rode past the house gisteren", "person who rode past the house"),
        ("Rode Kruis gisteren", "Rode Kruis"),
        ("persoon bij Witte Tesla gisteren", "person near white Tesla"),
        ("persoon bij Witte Ford gisteren", "person near white Ford"),
        ('persoon bij "Witte Tesla" gisteren', 'person near "Witte Tesla"'),
        ("persoon bij Witte Tesla AB-123-C", "person near white Tesla AB-123-C"),
        ("persoon die niks draagt", "person die nothing carrying"),
    ],
)
async def test_final_review_visual_regressions(monkeypatch, query, visual):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})
    embed.embed_text.assert_awaited_once_with(visual)
    if "rode Alice" in query or "rode John" in query:
        assert all("red" not in tag["tags"] for tag in result["keyTags"])


@pytest.mark.parametrize(
    ("query", "visual"),
    [
        ("the children rode bicycles yesterday", "the children rode bicycles"),
        ("the children rode motorcycles gisteren", "the children rode motorcycles"),
        ("the children rode Alice's bicycle yesterday", "the children rode Alice's bicycle"),
        ("the children rode Alice’s bicycle gisteren", "the children rode Alice’s bicycle"),
        ("rode auto's gisteren", "red cars"),
        ("rode auto’s gisteren", "red cars"),
        ("rode auto gisteren", "red car"),
        ("rode fietsen gisteren", "red bicycles"),
        ("rode fiets gisteren", "red bicycle"),
    ],
)
async def test_review_homographs_and_apostrophe_plurals(monkeypatch, query, visual):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})
    embed.embed_text.assert_awaited_once_with(visual)
    assert result["timeTag"] == "yesterday"
    assert all("red" not in tag["tags"] for tag in result["keyTags"]) == (not visual.startswith("red"))


@pytest.mark.parametrize("word", ["bicycle", "bicycles", "motorcycle", "cars", "van"])
def test_review_english_nouns_do_not_prove_dutch(word):
    assert select_language(f"rode {word}", "auto", "en", (), visual_only=True) is None


@pytest.mark.parametrize(
    ("query", "now", "start", "end"),
    [
        ("rode auto gisteravond om acht uur", "2026-12-03 22:00", "2026-12-02 19:55", "2026-12-02 20:05"),
        ("rode auto gistermiddag om drie uur", "2026-12-03 22:00", "2026-12-02 14:55", "2026-12-02 15:05"),
        ("rode auto vanmiddag tussen 4 en 6 uur", "2026-12-03 22:00", "2026-12-03 16:00", "2026-12-03 18:00"),
        ("rode auto vanavond tussen 7 en 9 uur", "2026-12-03 22:00", "2026-12-03 19:00", "2026-12-03 21:00"),
        ("rode auto vanavond tussen 10 en 12 uur", "2026-12-03 22:00", "2026-12-03 22:00", "2026-12-04 00:00"),
        ("rode auto gisteren tussen 7 en 9 uur in de avond", "2026-12-03 22:00", "2026-12-02 19:00", "2026-12-02 21:00"),
        ("rode auto gisterochtend om acht uur", "2026-12-03 22:00", "2026-12-02 07:55", "2026-12-02 08:05"),
        ("rode auto gistermiddag om twaalf uur", "2026-12-03 22:00", "2026-12-02 11:55", "2026-12-02 12:05"),
        ("rode auto gistermiddag om het middaguur", "2026-12-03 22:00", "2026-12-02 11:55", "2026-12-02 12:05"),
        ("rode auto vannacht om twaalf uur", "2026-12-03 04:00", "2026-12-02 23:55", "2026-12-03 00:05"),
        ("rode auto vannacht om middernacht", "2026-12-03 04:00", "2026-12-02 23:55", "2026-12-03 00:05"),
        ("rode auto vannacht om drie uur", "2026-03-29 05:00", "2026-03-29 01:55+01:00", "2026-03-29 03:05+02:00"),
        ("rode auto vannacht tussen 11 en 2 uur", "2026-10-25 05:00", "2026-10-24 23:00+02:00", "2026-10-25 02:00+01:00"),
        ("red car yesterday evening om 20:30", "2026-12-03 00:05", "2026-12-02 20:25", "2026-12-02 20:35"),
    ],
)
def test_review_dutch_daypart_clocks(query, now, start, end):
    result = parse_time_window(query, ms(now), TZ.key, language=DUTCH)
    assert result["visualQuery"] == ("red car" if query.startswith("red") else "rode auto")
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    "query",
    [
        "rode auto gisteravond om 08:00",
        "rode auto gisterochtend om 20:00",
        "rode auto vanavond tussen 07:00 en 21:00",
        "rode auto vannacht om 14:30",
        "red car gisteravond at 08:00",
        "rode auto gisteravond tussen 9 en 7 uur",
    ],
)
def test_review_rejects_explicit_clock_conflicting_with_daypart(query):
    with pytest.raises(ValueError, match="daypart|overnight"):
        parse_time_window(query, ms("2026-12-03 22:00"), TZ.key, language=DUTCH)


@pytest.mark.parametrize(
    ("query", "visual", "start", "end"),
    [
        ("auto voor 2 maart", "auto", "1970-01-01 00:00+00:00", "2026-03-02 00:00"),
        ("auto na 2 oktober", "auto", "2026-10-03 00:00", "2026-12-03 17:00"),
        ("auto tot 15 mei", "auto", "1970-01-01 00:00+00:00", "2026-05-15 00:00"),
        ("auto vanaf 3 augustus", "auto", "2026-08-03 00:00", "2026-12-03 17:00"),
        ("auto van 2 tot 5 oktober", "auto", "2026-10-02 00:00", "2026-10-06 00:00"),
        ("auto voor 3 dagen geleden", "auto", "1970-01-01 00:00+00:00", "2026-11-30 00:00"),
        ("persoon na 10 minuten geleden", "persoon", "2026-12-03 16:50", "2026-12-03 17:00"),
        ("auto na 2 uur geleden", "auto", "2026-12-03 15:00", "2026-12-03 17:00"),
        ("auto om 8 uur", "auto", "2026-12-03 07:55", "2026-12-03 08:05"),
        ("auto tussen 7 en 9.30", "auto", "2026-12-03 07:00", "2026-12-03 09:30"),
    ],
)
def test_review_clock_aliases_leave_dates_and_durations_intact(query, visual, start, end):
    result = parse_time_window(query, NOW, TZ.key, language=DUTCH)
    assert result["visualQuery"] == visual
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    ("query", "start", "end", "tag"),
    [
        ("dog before midnight", 1793516400000, 1793516400000, "before"),
        ("dog until midnight", 1793516400000, 1793516400000, "until"),
        ("dog between 12 am and 1:30 am", 1793516400000, 1793521800000, "range"),
        ("dog 12 hours ago", 1793521800000, 1793529000000, "12_hours_ago"),
        ("dog since 01:30", 1793521800000, 1793570400000, "since"),
    ],
)
async def test_review_default_english_parser_and_wire_match_upstream(monkeypatch, query, start, end, tag):
    # Golden boundaries from unmodified upstream 76bb27b (first occurrence of the folded hour).
    timezone = "America/Los_Angeles"
    now = ms("2026-11-01 14:00-08:00")
    monkeypatch.setattr("keystone.search.time.time", lambda: now / 1000)
    svc, embed = service(Config())
    svc.store.timezone = timezone
    filters = {"startTime": start, "endTime": end, "timeTag": tag}
    assert parse_time_window(query, now, timezone) == {"visualQuery": "dog", **filters}

    request_id, request = make_request("NL_PARSE", {"querySentence": query})
    response = decode_message(await svc.handle_frame(request))
    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 0
    assert response.body == {
        "dim": 768, "exact_match": False,
        "keyTags": [{"matchedWord": "dog", "tags": ["dog", "animal"]}],
        "model": "clip-ViT-L-14", "objectTypes": ["animal"], "txtEmbed": [0.25] * 768,
        **filters,
    }
    embed.embed_text.assert_awaited_once_with("dog")


@pytest.mark.parametrize(
    "query",
    ["person holding a for rent sign", "rent a car", "person 2 december", "delivery 15 april"],
)
def test_review_auto_preserves_english_homographs_and_shared_months(query):
    assert select_language(query, "auto", "en", ()) is None


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("persoon met een for rent sign", "person with a for rent sign"),
        ("rent a car", "rent a car"),
        ("een persoon rent", "a person running"),
        ("persoon bij Witte van Dijk", "person near Witte van Dijk"),
        ("persoon bij Bruin van der Berg", "person near Bruin van der Berg"),
        ("persoon naast een witte van", "person next to a white van"),
        ("persoon naast een Witte Tesla", "person next to a white Tesla"),
    ],
)
def test_review_dutch_dictionary_homographs_and_surnames(query, expected):
    assert translate_dictionary(query, DUTCH, ()) == expected


@pytest.mark.parametrize("query", ["person op 2 december", "delivery 15 mei", "person gisteren"])
def test_review_auto_recognizes_dutch_dates_with_english_visual_terms(query):
    assert select_language(query, "auto", "en", ()) is DUTCH
    assert select_language(query, "auto", "en", (), visual_only=True) is None


@pytest.mark.parametrize(
    ("query", "start", "end"),
    [
        ("red car gisteravond om acht uur", "2026-12-02 19:55", "2026-12-02 20:05"),
        ("rode auto gisteren tussen 7 en 9 uur in de avond", "2026-12-02 19:00", "2026-12-02 21:00"),
        ("rode auto van 2 tot 5 oktober", "2026-10-02 00:00", "2026-10-06 00:00"),
        ("rode auto na 2 uur geleden", "2026-12-03 15:00", "2026-12-03 17:00"),
        ("rode auto voor 2 maart", "1970-01-01 00:00+00:00", "2026-03-02 00:00"),
    ],
)
async def test_review_dutch_review_examples_keep_protect_wire_shape(monkeypatch, query, start, end):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    config.search.translation.enabled = True
    svc, embed = service(config)

    request_id, request = make_request("NL_PARSE", {"querySentence": query})
    response = decode_message(await svc.handle_frame(request))
    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 0
    assert response.body["objectTypes"] == ["vehicle"]
    assert (response.body["startTime"], response.body["endTime"]) == (ms(start), ms(end))
    embed.embed_text.assert_awaited_once_with("red car")


async def test_review_dutch_conflicting_daypart_returns_correlated_protect_error(monkeypatch):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    svc, embed = service(config)
    request_id, frame = make_request("NL_PARSE", {"querySentence": "rode auto gisteravond om 08:00"})
    response = decode_message(await svc.handle_frame(frame))
    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 5
    assert "daypart" in response.header["error"]
    embed.embed_text.assert_not_awaited()


def test_review_unmarked_profile_aliases_keep_existing_clock_and_date_behavior():
    legacy = replace(DUTCH, temporal_aliases=lambda _: iter(()))
    day = parse_time_window("dog before 2 march", NOW, TZ.key, language=legacy)
    assert (day["startTime"], day["endTime"]) == (
        ms("2026-03-02 00:00"), ms("2026-03-03 00:00")
    )
    clock = parse_time_window("dog today morning at 20:00", NOW, TZ.key, language=legacy)
    assert clock["visualQuery"] == "dog morning"
    assert (clock["startTime"], clock["endTime"]) == (
        ms("2026-12-03 19:55"), ms("2026-12-03 20:05")
    )
