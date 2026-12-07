"""Shared domain taxonomy: wildlife species, carriers, and object-class vocabularies.

Single source of truth imported by ``wildlife``, ``ram_tags``, ``semantic_search``, and ``worker``
so species lists, carrier tokens, and fallback class vocabularies stay in sync.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Plural / singular normalization
# ---------------------------------------------------------------------------

IRREGULAR_SINGULARS: dict[str, str] = {
    "geese": "goose",
    "mice": "mouse",
    "wolves": "wolf",
}


def singular_candidates(word: str) -> list[str]:
    """Return ``word`` plus irregular and regular English singular stem candidates."""
    out = [word]
    if word in IRREGULAR_SINGULARS:
        out.append(IRREGULAR_SINGULARS[word])
    if len(word) > 4 and word.endswith("ies"):
        out.append(word[:-3] + "y")
    if len(word) > 4 and word.endswith("es"):
        out.append(word[:-2])
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        out.append(word[:-1])
    return out


# ---------------------------------------------------------------------------
# Wildlife species, predators, aliases, and hierarchy
# ---------------------------------------------------------------------------

WILDLIFE_SPECIES: tuple[str, ...] = (
    "bear",
    "bird",
    "cat",
    "chicken",
    "coyote",
    "crow",
    "deer",
    "dog",
    "duck",
    "eagle",
    "fox",
    "goat",
    "hen",
    "horse",
    "mouse",
    "owl",
    "rabbit",
    "raccoon",
    "rat",
    "raven",
    "snake",
    "squirrel",
    "turkey",
    "wolf",
    "hawk",
    "bobcat",
    "skunk",
    "opossum",
)

WILDLIFE_PREDATORS: frozenset[str] = frozenset(
    {"hawk", "owl", "eagle", "coyote", "fox", "raccoon", "bobcat", "snake", "bear", "wolf"}
)

BIRD_SPECIES: frozenset[str] = frozenset(
    {"chicken", "crow", "duck", "eagle", "hawk", "hen", "owl", "raven", "turkey"}
)

SPECIES_SUPERCLASSES: dict[str, tuple[str, ...]] = {
    **{species: ("bird",) for species in BIRD_SPECIES},
    "hen": ("chicken", "bird"),
}

TAG_ONLY_SUPERCLASSES: dict[str, tuple[str, ...]] = {
    "bobcat": ("cat",),
    "coyote": ("dog",),
    "wolf": ("dog",),
    "fox": ("dog",),
}

SINGLE_SPECIES_ALIASES: dict[str, str] = {
    **{species: species for species in WILDLIFE_SPECIES},
    "kitten": "cat",
    "tabby": "cat",
    "feline": "cat",
    "rooster": "chicken",
    "chick": "chicken",
    "fawn": "deer",
    "stag": "deer",
    "puppy": "dog",
    "hound": "dog",
    "canine": "dog",
    "retriever": "dog",
    "labrador": "dog",
    "poodle": "dog",
    "terrier": "dog",
    "bulldog": "dog",
    "beagle": "dog",
    "husky": "dog",
    "corgi": "dog",
    "dachshund": "dog",
    "spaniel": "dog",
    "collie": "dog",
    "chihuahua": "dog",
    "rottweiler": "dog",
    "doberman": "dog",
    "mastiff": "dog",
    "greyhound": "dog",
    "pitbull": "dog",
    "pug": "dog",
    "shiba": "dog",
    "maltese": "dog",
    "duckling": "duck",
    "pony": "horse",
    "foal": "horse",
    "mare": "horse",
    "stallion": "horse",
    "possum": "opossum",
    "bunny": "rabbit",
    "hare": "rabbit",
}

BIGRAM_SPECIES_ALIASES: dict[tuple[str, str], str] = {
    ("german", "shepherd"): "dog",
    ("australian", "shepherd"): "dog",
    ("pit", "bull"): "dog",
}

OTHER_BIRD_SINGULARS: frozenset[str] = frozenset(
    {
        "blackbird",
        "bluejay",
        "cardinal",
        "egret",
        "falcon",
        "finch",
        "goose",
        "grackle",
        "gull",
        "heron",
        "hummingbird",
        "ibis",
        "magpie",
        "mockingbird",
        "osprey",
        "parrot",
        "partridge",
        "peacock",
        "pelican",
        "pheasant",
        "pigeon",
        "quail",
        "roadrunner",
        "seagull",
        "sparrow",
        "starling",
        "stork",
        "swan",
        "vulture",
        "woodpecker",
    }
)
OTHER_BIRD_BIGRAMS: frozenset[tuple[str, str]] = frozenset({("blue", "jay")})

OTHER_NON_BIRD_SINGULARS: frozenset[str] = frozenset(
    {
        "alligator",
        "alpaca",
        "antelope",
        "armadillo",
        "badger",
        "beaver",
        "boar",
        "cattle",
        "chipmunk",
        "cougar",
        "cow",
        "crocodile",
        "donkey",
        "elk",
        "ferret",
        "frog",
        "gecko",
        "gopher",
        "groundhog",
        "hedgehog",
        "hog",
        "iguana",
        "javelina",
        "kangaroo",
        "lamb",
        "lizard",
        "llama",
        "lynx",
        "marmot",
        "mink",
        "monkey",
        "moose",
        "otter",
        "pig",
        "porcupine",
        "sheep",
        "toad",
        "tortoise",
        "turtle",
        "wallaby",
        "weasel",
        "woodchuck",
    }
)
OTHER_NON_BIRD_BIGRAMS: frozenset[tuple[str, str]] = frozenset({("mountain", "lion")})


# ---------------------------------------------------------------------------
# Carriers & delivery terms
# ---------------------------------------------------------------------------

CORE_CARRIER_BRANDS: tuple[str, ...] = ("ups", "usps", "fedex", "amazon")
EXTENDED_CARRIER_BRANDS: frozenset[str] = frozenset(
    (*CORE_CARRIER_BRANDS, "dhl", "ontrac", "lasership")
)
CARRIER_SEARCH_WORDS: tuple[str, ...] = (*CORE_CARRIER_BRANDS, "mail truck", "delivery")
CARRIER_BRAND_ONLY_TOKENS: frozenset[str] = frozenset(
    (*CORE_CARRIER_BRANDS, "dhl", "delivery", "deliveries", "mail", "postal")
)
DELIVERY_TOKENS: frozenset[str] = EXTENDED_CARRIER_BRANDS | frozenset(
    {"delivery", "courier", "postal", "postman", "mailman"}
)


# ---------------------------------------------------------------------------
# Object-class fallback vocabularies (shared by ram_tags lexical search & worker)
# ---------------------------------------------------------------------------

VEHICLE_TYPE_WORDS: frozenset[str] = frozenset(
    {
        "vehicle",
        "vehicles",
        "car",
        "cars",
        "truck",
        "trucks",
        "suv",
        "suvs",
        "sedan",
        "van",
        "vans",
        "minivan",
        "pickup",
        "motorcycle",
        "motorbike",
        "scooter",
        "bike",
        "bicycle",
        "bus",
        "trailer",
        "ev",
        "semi",
    }
)

VEHICLE_MAKES = frozenset(
    {
        "tesla",
        "toyota",
        "honda",
        "ford",
        "bmw",
        "mercedes",
        "audi",
        "rivian",
        "subaru",
        "chevrolet",
        "jeep",
        "porsche",
        "nissan",
        "hyundai",
        "kia",
        "volkswagen",
        "lexus",
        "mazda",
    }
)

# Short names a caption may use for a make, mapped to the full name in VEHICLE_MAKES.
VEHICLE_MAKE_SHORT_NAMES: dict[str, str] = {"chevy": "chevrolet", "vw": "volkswagen", "benz": "mercedes"}

# Also recognized as make hints, even when not used as object-filter keywords.
VEHICLE_MAKE_ALIASES: frozenset[str] = frozenset({"volvo", "gmc", "ram", "dodge", *VEHICLE_MAKE_SHORT_NAMES})

OBJECT_FILTER_WORDS: dict[str, frozenset[str]] = {
    "person": frozenset(
        {
            "person",
            "people",
            "man",
            "men",
            "woman",
            "women",
            "child",
            "children",
            "kid",
            "kids",
            "boy",
            "girl",
            "pedestrian",
            "runner",
            "jogger",
            "walker",
            "driver",
            "worker",
            "visitor",
            "guest",
            "postman",
            "courier",
            "plumber",
            "electrician",
            "gardener",
            "technician",
            "contractor",
        }
    ),
    "vehicle": VEHICLE_TYPE_WORDS | VEHICLE_MAKES,
    "animal": frozenset(
        {
            *WILDLIFE_SPECIES,
            "animal",
            "animals",
            "dogs",
            "cats",
            "pet",
            "pets",
            "birds",
            "chickens",
            "rooster",
            "puppy",
            "kitten",
            "wildlife",
            "predator",
            "falcon",
            "retriever",
        }
    ),
    "package": frozenset(
        {
            "package",
            "packages",
            "parcel",
            "parcels",
            "box",
            "boxes",
            "envelope",
        }
    ),
}

# The makes Protect can tag (ram_tags.txt), for checking makes against the caption. The extra
# ones stay out of VEHICLE_MAKES / VEHICLE_MAKE_ALIASES, which also mark an object as a vehicle,
# because several are everyday words (AMBIGUOUS_VEHICLE_MAKES); "seat" is left out because it is
# also part of a car.
PROTECT_VEHICLE_MAKES: frozenset[str] = VEHICLE_MAKES | VEHICLE_MAKE_ALIASES | frozenset(
    {
        "abarth", "acura", "alfaromeo", "astonmartin", "bentley", "borgward", "bugatti", "buick",
        "byd", "cadillac", "chrysler", "citroen", "cupra", "dacia", "ds", "ferrari", "fiat",
        "fisker", "genesis", "hummer", "infiniti", "jaguar", "karma", "lamborghini", "lancia",
        "landrover", "lincoln", "lotus", "lucid", "luxgen", "maserati", "mclaren", "mg", "mini",
        "mitsubishi", "morgan", "nio", "opel", "pagani", "peugeot", "polestar", "renault",
        "rollsroyce", "saab", "skoda", "smart", "suzuki",
    }
)

# Makes that are also everyday words or names ("a jaguar walks", "a smart car", "Mr Lincoln"):
# a caption names one of these only when it writes it as a name mid-sentence ("a Jaguar sedan").
AMBIGUOUS_VEHICLE_MAKES: frozenset[str] = frozenset(
    {"dodge", "genesis", "jaguar", "karma", "lincoln", "lotus", "lucid", "mini", "morgan", "ram", "smart"}
)
