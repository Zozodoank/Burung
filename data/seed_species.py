"""Initial seeder (160 authentic wild diurnal bird species — zero ground fowl & zero owls) and expansion utilities."""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

VALID_CATEGORIES: tuple[str, ...] = (
    "raptor",
    "exotic",
    "waterfowl",
    "songbird",
    "wader",
    "seabird",
    "parrot",
)

EXCLUDED_TERRESTRIAL_FOWL_CATEGORIES: tuple[str, ...] = (
    "poultry",
    "galliform",
    "gamebird",
    "ratite",
    "flightless_land",
)

EXCLUDED_OWL_CATEGORIES: tuple[str, ...] = (
    "owl",
    "owls",
    "strigiformes",
    "strigidae",
    "tytonidae",
    "burung_hantu",
)

_EXCLUDED_OWL_LATIN_REGEX = re.compile(
    r"\b(?:"
    # English & Australasian owl names (word-bounded so bowl/fowl/waterfowl/growl never match)
    r"owls?|owlets?|boobooks?|moreporks?|ruru|"
    # Indonesian / Malay
    r"burung\s+hantu|serak\s+jawa|celepuk|beluk|pungguk|kukuk\s+selop|"
    # Spanish
    r"b[uú]hos?|lechuzas?|mochuelos?|tecolotes?|c[aá]rabos?|autillos?|cabur[eé]s?|[nñ]acurut[uú]s?|"
    # French
    r"hiboux?|chouettes?|effraies?|chev[eê]ches?|hulottes?|grand[- ]duc|petit[- ]duc|harfang|"
    # German
    r"eulen?|uhus?|k[aä]uze?|steinkauz|waldkauz|schleiereulen?|schnee[- ]?eulen?|"
    # Portuguese
    r"corujas?|corujinhas?|mochos?|suindaras?|"
    # Italian
    r"guf[oi]|civett[ae]|barbagianni|allocc[oi]|assiolo|"
    # Dutch
    r"uil(?:en)?|kerkuil(?:en)?|bosuil(?:en)?|oehoe|ransuil(?:en)?|steenuil(?:en)?|sneeuwuil(?:en)?|"
    # Turkish
    r"bayku[sş](?:lar)?|puhu|kukumav|"
    # Polish / Czech / Slovak
    r"sow[ay]|puchacz|p[oó]jd[zź]ka|puszczyk|p[lł]omyk[oó]wka|sov[ay]|v[yý]r|"
    # Swedish / Norwegian / Danish
    r"uggl(?:a|or)|ugl(?:e|er)|berguv|kattuggla|"
    # Vietnamese
    r"c[uú]\s+m[eè]o|chim\s+c[uú]|c[uú]\s+l[oợ]n|"
    # Hindi romanized
    r"ullu"
    r")\b",
    re.IGNORECASE,
)

_EXCLUDED_OWL_NON_LATIN_REGEX = re.compile(
    r"(?:"
    # Cyrillic (Russian / Ukrainian)
    r"(?<!\w)(?:сов[аыеуой]|филин[аы]?|сыч[аи]?|сипух[аи]|неясыт[ьи]|сплюшк[аи])(?!\w)|"
    # Japanese
    r"フクロウ|ふくろう|ミミズク|みみずく|梟|木菟|"
    # Korean
    r"부엉이|올빼미|소쩍새|"
    # Chinese (Simplified & Traditional)
    r"猫头鹰|貓頭鷹|仓鸮|雕鸮|雪鸮|角鸮|鸮|鴞|"
    # Arabic
    r"بومة|البومة|طائر\s+البوم|طيور\s+البوم|"
    # Hindi (Devanagari)
    r"उल्लू|"
    # Thai
    r"นกฮูก|นกเค้าแมว|นกแสก"
    r")",
    re.IGNORECASE,
)

_EXCLUDED_OWL_GENUS_REGEX = re.compile(
    r"\b(?:"
    r"strigiformes|strigidae|tytonidae|bubo|strix|asio|athene|otus|tyto|"
    r"glaucidium|ninox|surnia|aegolius|pulsatrix|megascops|ketupa|scotopelia|"
    r"ptilopsis|jubula|lophostrix|micrathene|xenoglaux|uroglaux|gymnoglaux|"
    r"margarobyas|taenioptynx|pseudoscops|nesasio|phodilus|psiloscops|nyctea|"
    r"speotyto|ciccaba"
    r")\b",
    re.IGNORECASE,
)


def detect_owl_multilingual_signal(text: str) -> Optional[str]:
    """Return matched owl term if text mentions owls / burung hantu in any major language or scientific genus."""
    raw = (text or "").strip()
    if not raw:
        return None
    m_lat = _EXCLUDED_OWL_LATIN_REGEX.search(raw)
    if m_lat:
        return m_lat.group(0)
    m_non = _EXCLUDED_OWL_NON_LATIN_REGEX.search(raw)
    if m_non:
        return m_non.group(0)
    m_gen = _EXCLUDED_OWL_GENUS_REGEX.search(raw)
    if m_gen:
        return m_gen.group(0)
    return None


def is_excluded_owl(
    common_name: str,
    scientific_name: str = "",
    category: str = "",
) -> bool:
    """Return True for any owl / burung hantu (Strigiformes) across languages, categories, and scientific genera."""
    cat = (category or "").strip().lower().replace(" ", "_")
    if cat in EXCLUDED_OWL_CATEGORIES:
        return True
    if detect_owl_multilingual_signal(common_name):
        return True
    if detect_owl_multilingual_signal(scientific_name):
        return True
    return False


def is_excluded_species(
    common_name: str,
    scientific_name: str = "",
    category: str = "",
) -> bool:
    """Return True if species is excluded from production (terrestrial ground fowl OR owl / burung hantu)."""
    return is_terrestrial_ground_fowl(common_name, scientific_name, category) or is_excluded_owl(
        common_name, scientific_name, category
    )

_TERRESTRIAL_FOWL_NAME_REGEX = re.compile(
    r"\b(?:"
    r"chicken|rooster|hen|chickens|broiler|poultry|junglefowl|jungle\s*fowl|"
    r"turkey|brushturkey|brush[- ]turkey|guineafowl|guinea\s*fowl|"
    r"pheasant|peafowl|peacock|peahen|quail|partridge|grouse|ptarmigan|"
    r"capercaillie|francolin|tragopan|monal|megapode|malleefowl|tinamou|"
    r"curassow|chachalaca|ostrich|emu|cassowary|rhea|kiwi|takahe|kakapo|"
    r"bustard|ground\s+hornbill"
    r")\b",
    re.IGNORECASE,
)

_TERRESTRIAL_FOWL_GENUS_REGEX = re.compile(
    r"\b(?:"
    r"gallus|meleagris|numida|acryllium|pavo|chrysolophus|argusianus|"
    r"lophophorus|tragopan|centrocercus|tetrao|alectura|coturnix|"
    r"perdix|alectoris|lagopus|struthio|dromaius|casuarius|rhea|apteryx|"
    r"porphyrio\s+hochstetteri|strigops|bucorvus|ardeotis|otis\s+tarda"
    r")\b",
    re.IGNORECASE,
)


def is_terrestrial_ground_fowl(
    common_name: str,
    scientific_name: str = "",
    category: str = "",
) -> bool:
    """Return True for domestic poultry, wild galliforms, and flightless terrestrial land fowl (unggas darat)."""
    cat = (category or "").strip().lower().replace(" ", "_")
    if cat in EXCLUDED_TERRESTRIAL_FOWL_CATEGORIES:
        return True
    common = (common_name or "").strip()
    sci = (scientific_name or "").strip()
    if common and _TERRESTRIAL_FOWL_NAME_REGEX.search(common):
        return True
    if sci and _TERRESTRIAL_FOWL_GENUS_REGEX.search(sci):
        return True
    return False


# 160 authentic wild diurnal bird species across 7 categories (zero poultry/ground fowl, zero owls)
SEED_SPECIES: list[tuple[str, str, str]] = [
    # --- RAPTOR (23) ---
    ("Harpy Eagle", "Harpia harpyja", "raptor"),
    ("Secretarybird", "Sagittarius serpentarius", "raptor"),
    ("Peregrine Falcon", "Falco peregrinus", "raptor"),
    ("Golden Eagle", "Aquila chrysaetos", "raptor"),
    ("Philippine Eagle", "Pithecophaga jefferyi", "raptor"),
    ("Martial Eagle", "Polemaetus bellicosus", "raptor"),
    ("Steller's Sea Eagle", "Haliaeetus pelagicus", "raptor"),
    ("Bald Eagle", "Haliaeetus leucocephalus", "raptor"),
    ("Bearded Vulture", "Gypaetus barbatus", "raptor"),
    ("Andean Condor", "Vultur gryphus", "raptor"),
    ("Osprey", "Pandion haliaetus", "raptor"),
    ("Bateleur Eagle", "Terathopius ecaudatus", "raptor"),
    ("Crowned Eagle", "Stephanoaetus coronatus", "raptor"),
    ("Crested Serpent Eagle", "Spilornis cheela", "raptor"),
    ("Wedge-tailed Eagle", "Aquila audax", "raptor"),
    ("Gyrfalcon", "Falco rusticolus", "raptor"),
    ("White-bellied Sea Eagle", "Haliaeetus leucogaster", "raptor"),
    ("American Kestrel", "Falco sparverius", "raptor"),
    ("Black Kite", "Milvus migrans", "raptor"),
    ("Eurasian Hobby", "Falco subbuteo", "raptor"),
    ("Red-tailed Hawk", "Buteo jamaicensis", "raptor"),
    ("Harris's Hawk", "Parabuteo unicinctus", "raptor"),
    ("Eurasian Sparrowhawk", "Accipiter nisus", "raptor"),
    # --- EXOTIC (23) ---
    ("Greater Bird-of-Paradise", "Paradisaea apoda", "exotic"),
    ("Wilson's Bird-of-Paradise", "Diphyllodes respublica", "exotic"),
    ("Superb Bird-of-Paradise", "Lophorina superba", "exotic"),
    ("King of Saxony Bird-of-Paradise", "Pteridophora alberti", "exotic"),
    ("Great Hornbill", "Buceros bicornis", "exotic"),
    ("Rhinoceros Hornbill", "Buceros rhinoceros", "exotic"),
    ("Common Kingfisher", "Alcedo atthis", "exotic"),
    ("Resplendent Quetzal", "Pharomachrus mocinno", "exotic"),
    ("Victoria Crowned Pigeon", "Goura victoria", "exotic"),
    ("Lilac-breasted Roller", "Coracias caudatus", "exotic"),
    ("Toco Toucan", "Ramphastos toco", "exotic"),
    ("Keel-billed Toucan", "Ramphastos sulfuratus", "exotic"),
    ("Hoatzin", "Opisthocomus hoazin", "exotic"),
    ("Andean Cock-of-the-Rock", "Rupicola peruvianus", "exotic"),
    ("Great Blue Turaco", "Corythaeola cristata", "exotic"),
    ("Sword-billed Hummingbird", "Ensifera ensifera", "exotic"),
    ("European Bee-eater", "Merops apiaster", "exotic"),
    ("Eurasian Hoopoe", "Upupa epops", "exotic"),
    ("Ruby-throated Hummingbird", "Archilochus colubris", "exotic"),
    ("Indian Roller", "Coracias benghalensis", "exotic"),
    ("Belted Kingfisher", "Megaceryle alcyon", "exotic"),
    ("Pied Kingfisher", "Ceryle rudis", "exotic"),
    ("Northern Carmine Bee-eater", "Merops nubicus", "exotic"),
    # --- WATERFOWL (23) ---
    ("Mandarin Duck", "Aix galericulata", "waterfowl"),
    ("Wood Duck", "Aix sponsa", "waterfowl"),
    ("Harlequin Duck", "Histrionicus histrionicus", "waterfowl"),
    ("Common Eider", "Somateria mollissima", "waterfowl"),
    ("King Eider", "Somateria spectabilis", "waterfowl"),
    ("Mute Swan", "Cygnus olor", "waterfowl"),
    ("Black Swan", "Cygnus atratus", "waterfowl"),
    ("Whooper Swan", "Cygnus cygnus", "waterfowl"),
    ("Hooded Merganser", "Lophodytes cucullatus", "waterfowl"),
    ("Common Merganser", "Mergus merganser", "waterfowl"),
    ("Bar-headed Goose", "Anser indicus", "waterfowl"),
    ("Emperor Goose", "Anser canagicus", "waterfowl"),
    ("Hawaiian Goose", "Branta sandvicensis", "waterfowl"),
    ("Northern Pintail", "Anas acuta", "waterfowl"),
    ("Long-tailed Duck", "Clangula hyemalis", "waterfowl"),
    ("Torrent Duck", "Merganetta armata", "waterfowl"),
    ("Baikal Teal", "Sibirionetta formosa", "waterfowl"),
    ("Smew", "Mergellus albellus", "waterfowl"),
    ("Ruddy Shelduck", "Tadorna ferruginea", "waterfowl"),
    ("Snow Goose", "Anser caerulescens", "waterfowl"),
    ("Great Crested Grebe", "Podiceps cristatus", "waterfowl"),
    ("Common Loon", "Gavia immer", "waterfowl"),
    ("Tufted Duck", "Aythya fuligula", "waterfowl"),
    # --- SONGBIRD (23) ---
    ("Superb Lyrebird", "Menura novaehollandiae", "songbird"),
    ("Satin Bowerbird", "Ptilonorhynchus violaceus", "songbird"),
    ("Vogelkop Bowerbird", "Amblyornis inornata", "songbird"),
    ("Flame Bowerbird", "Sericulus ardens", "songbird"),
    ("Superb Fairywren", "Malurus cyaneus", "songbird"),
    ("Eurasian Bullfinch", "Pyrrhula pyrrhula", "songbird"),
    ("Northern Cardinal", "Cardinalis cardinalis", "songbird"),
    ("Painted Bunting", "Passerina ciris", "songbird"),
    ("Gouldian Finch", "Chloebia gouldiae", "songbird"),
    ("European Robin", "Erithacus rubecula", "songbird"),
    ("Bohemian Waxwing", "Bombycilla garrulus", "songbird"),
    ("Long-tailed Tit", "Aegithalos caudatus", "songbird"),
    ("Paradise Tanager", "Tangara chilensis", "songbird"),
    ("Red-capped Manakin", "Ceratopipra mentalis", "songbird"),
    ("Three-wattled Bellbird", "Procnias tricarunculatus", "songbird"),
    ("Common Raven", "Corvus corax", "songbird"),
    ("Baya Weaver", "Ploceus philippinus", "songbird"),
    ("Common Nightingale", "Luscinia megarhynchos", "songbird"),
    ("Barn Swallow", "Hirundo rustica", "songbird"),
    ("Eurasian Wren", "Troglodytes troglodytes", "songbird"),
    ("Eurasian Blue Tit", "Cyanistes caeruleus", "songbird"),
    ("Great Tit", "Parus major", "songbird"),
    ("European Goldfinch", "Carduelis carduelis", "songbird"),
    # --- WADER (23) ---
    ("Shoebill Stork", "Balaeniceps rex", "wader"),
    ("Marabou Stork", "Leptoptilos crumenifer", "wader"),
    ("Saddle-billed Stork", "Ephippiorhynchus senegalensis", "wader"),
    ("Jabiru Stork", "Jabiru mycteria", "wader"),
    ("Red-crowned Crane", "Grus japonensis", "wader"),
    ("Grey Crowned Crane", "Balearica regulorum", "wader"),
    ("Demoiselle Crane", "Grus virgo", "wader"),
    ("Roseate Spoonbill", "Platalea ajaja", "wader"),
    ("Scarlet Ibis", "Eudocimus ruber", "wader"),
    ("Greater Flamingo", "Phoenicopterus roseus", "wader"),
    ("Great Blue Heron", "Ardea herodias", "wader"),
    ("Goliath Heron", "Ardea goliath", "wader"),
    ("Black Heron", "Egretta ardesiaca", "wader"),
    ("Sunbittern", "Eurypyga helias", "wader"),
    ("African Jacana", "Actophilornis africanus", "wader"),
    ("Pied Avocet", "Recurvirostra avosetta", "wader"),
    ("Snowy Egret", "Egretta thula", "wader"),
    ("Eurasian Oystercatcher", "Haematopus ostralegus", "wader"),
    ("Black-winged Stilt", "Himantopus himantopus", "wader"),
    ("White Stork", "Ciconia ciconia", "wader"),
    ("Great Egret", "Ardea alba", "wader"),
    ("Black-crowned Night Heron", "Nycticorax nycticorax", "wader"),
    ("Sandhill Crane", "Antigone canadensis", "wader"),
    # --- SEABIRD (23) ---
    ("Atlantic Puffin", "Fratercula arctica", "seabird"),
    ("Tufted Puffin", "Fratercula cirrhata", "seabird"),
    ("Wandering Albatross", "Diomedea exulans", "seabird"),
    ("Black-browed Albatross", "Thalassarche melanophris", "seabird"),
    ("Blue-footed Booby", "Sula nebouxii", "seabird"),
    ("Northern Gannet", "Morus bassanus", "seabird"),
    ("Magnificent Frigatebird", "Fregata magnificens", "seabird"),
    ("Great White Pelican", "Pelecanus onocrotalus", "seabird"),
    ("Brown Pelican", "Pelecanus occidentalis", "seabird"),
    ("Arctic Tern", "Sterna paradisaea", "seabird"),
    ("Inca Tern", "Larosterna inca", "seabird"),
    ("Black Skimmer", "Rynchops niger", "seabird"),
    ("Red-billed Tropicbird", "Phaethon aethereus", "seabird"),
    ("Great Cormorant", "Phalacrocorax carbo", "seabird"),
    ("Common Murre", "Uria aalge", "seabird"),
    ("Razorbill", "Alca torda", "seabird"),
    ("Emperor Penguin", "Aptenodytes forsteri", "seabird"),
    ("King Penguin", "Aptenodytes patagonicus", "seabird"),
    ("Adelie Penguin", "Pygoscelis adeliae", "seabird"),
    ("Rockhopper Penguin", "Eudyptes chrysocome", "seabird"),
    ("Common Tern", "Sterna hirundo", "seabird"),
    ("Black-legged Kittiwake", "Rissa tridactyla", "seabird"),
    ("Red-footed Booby", "Sula sula", "seabird"),
    # --- PARROT (22) ---
    ("Hyacinth Macaw", "Anodorhynchus hyacinthinus", "parrot"),
    ("Scarlet Macaw", "Ara macao", "parrot"),
    ("Blue-and-yellow Macaw", "Ara ararauna", "parrot"),
    ("Palm Cockatoo", "Probosciger aterrimus", "parrot"),
    ("Sulphur-crested Cockatoo", "Cacatua galerita", "parrot"),
    ("Major Mitchell's Cockatoo", "Cacatua leadbeateri", "parrot"),
    ("Kea", "Nestor notabilis", "parrot"),
    ("Green-winged Macaw", "Ara chloropterus", "parrot"),
    ("Eclectus Parrot", "Eclectus roratus", "parrot"),
    ("Rainbow Lorikeet", "Trichoglossus moluccanus", "parrot"),
    ("African Grey Parrot", "Psittacus erithacus", "parrot"),
    ("Pesquet's Parrot", "Psittrichas fulgidus", "parrot"),
    ("Sun Conure", "Aratinga solstitialis", "parrot"),
    ("Rose-ringed Parakeet", "Psittacula krameri", "parrot"),
    ("Galah Cockatoo", "Eolophus roseicapilla", "parrot"),
    ("Golden Parakeet", "Guaruba guarouba", "parrot"),
    ("Red-tailed Black Cockatoo", "Calyptorhynchus banksii", "parrot"),
    ("Yellow-crowned Amazon", "Amazona ochrocephala", "parrot"),
    ("Budgerigar", "Melopsittacus undulatus", "parrot"),
    ("Blue-crowned Hanging Parrot", "Loriculus galgulus", "parrot"),
    ("Australian King Parrot", "Alisterus scapularis", "parrot"),
    ("Crimson Rosella", "Platycercus elegans", "parrot"),
]


def normalize_category(category: str) -> str:
    """Normalize an incoming species category string to one of VALID_CATEGORIES."""
    cleaned = (category or "").strip().lower().replace(" ", "_")
    if cleaned in VALID_CATEGORIES:
        return cleaned
    alias_map = {
        "birds_of_prey": "raptor",
        "bird_of_prey": "raptor",
        "eagle": "raptor",
        "falcon": "raptor",
        "hawk": "raptor",
        "vulture": "raptor",
        "duck": "waterfowl",
        "goose": "waterfowl",
        "swan": "waterfowl",
        "tropical": "exotic",
        "kingfisher": "exotic",
        "hummingbird": "exotic",
        "hornbill": "exotic",
        "passerine": "songbird",
        "weaver": "songbird",
        "swallow": "songbird",
        "wading": "wader",
        "shorebird": "wader",
        "heron": "wader",
        "stork": "wader",
        "crane": "wader",
        "pelagic": "seabird",
        "marine": "seabird",
        "penguin": "seabird",
        "psittacine": "parrot",
        "macaw": "parrot",
        "cockatoo": "parrot",
    }
    return alias_map.get(cleaned, "exotic")


def sanitize_species_batch(
    raw_items: Iterable[dict],
) -> list[tuple[str, str, str]]:
    """Validate and sanitize a list of species dicts returned by Gemini expansion (excluding ground fowl)."""
    valid_rows: list[tuple[str, str, str]] = []
    seen_common: set[str] = set()
    seen_sci: set[str] = set()

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        common = " ".join(str(item.get("common_name", "")).strip().split())
        scientific = " ".join(str(item.get("scientific_name", "")).strip().split())
        raw_cat = str(item.get("category", "exotic")).strip()

        # Strictly exclude poultry, wild galliforms, flightless ground fowl, AND all owls (Strigiformes)
        if is_excluded_species(common, scientific, raw_cat):
            continue

        category = normalize_category(raw_cat)

        # Must have non-empty common name and binomial scientific name (at least 2 tokens)
        if len(common) < 3 or len(scientific.split()) < 2:
            continue

        c_key = common.lower()
        s_key = scientific.lower()
        if c_key in seen_common or s_key in seen_sci:
            continue

        seen_common.add(c_key)
        seen_sci.add(s_key)
        valid_rows.append((common, scientific, category))

    return valid_rows


def insert_species_rows(
    conn: sqlite3.Connection,
    rows: Sequence[tuple[str, str, str]],
) -> int:
    """Insert species tuples atomically using INSERT OR IGNORE and return newly added count."""
    started_tx = False
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
        started_tx = True
    try:
        before = conn.execute("SELECT COUNT(*) FROM species").fetchone()[0]
        conn.executemany(
            """
            INSERT OR IGNORE INTO species (common_name, scientific_name, category, status)
            VALUES (?, ?, ?, 'pending')
            """,
            rows,
        )
        after = conn.execute("SELECT COUNT(*) FROM species").fetchone()[0]
        if started_tx:
            conn.execute("COMMIT")
        return int(after - before)
    except Exception:
        if started_tx and conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def seed_species_if_empty(conn: sqlite3.Connection) -> int:
    """Populate initial 160 authentic bird/fowl species only if species table is empty."""
    existing_count = conn.execute("SELECT COUNT(*) FROM species").fetchone()[0]
    if existing_count > 0:
        return 0
    return insert_species_rows(conn, SEED_SPECIES)


def build_expansion_prompt(existing_names: Sequence[str], batch_size: int = 200) -> str:
    """Create a strict Gemini prompt to generate additional authentic wild bird species."""
    if len(existing_names) <= 400:
        sample_list = list(existing_names)
    else:
        sample_list = list(existing_names[:150]) + list(existing_names[-250:])
    sample_existing = ", ".join(sample_list)
    categories_str = ", ".join(VALID_CATEGORIES)
    return (
        f"Generate exactly {batch_size} additional authentic, real-world WILD flying, soaring, singing, "
        f"nesting, or marine bird species suitable for high-resolution nature wildlife documentaries. "
        f"STRICTLY EXCLUDE domestic pets, farm breeds, poultry, wild galliforms/ground fowl "
        f"(chickens, junglefowl, turkeys, guineafowl, pheasants, peafowl, grouse, quail, partridges, brushturkeys), "
        f"flightless terrestrial land fowl (ostriches, emus, cassowaries, rheas, kiwis, takahe, kakapo), "
        f"ALL OWLS / Strigiformes (snowy owl, barn owl, eagle-owl, owlets, scops owls, boobooks, etc. — nocturnal owls are blocked), "
        f"fictional birds, or duplicates.\n"
        f"Favor visually expressive wild birds famous for rich behaviors (colony life, intricate nest building, "
        f"feeding chicks, aerial hunting, courtship dancing, melodic singing/calling, or unique survival traits).\n"
        f"Current database already contains {len(existing_names)} species. Prioritize regionally diverse wild birds "
        f"(Africa, South America, Southeast Asia, Australasia, Eurasia, Americas).\n"
        f"Spread species evenly across these exact categories: {categories_str}.\n"
        f"Exclude every species in this existing list: {sample_existing}.\n"
        f"Return STRICT JSON as an object with a single key 'species' containing an array of objects, "
        f"each with exact keys:\n"
        f'  {{"common_name": "...", "scientific_name": "Genus species", "category": "..."}}\n'
        f"Use accurate binomial Latin scientific names and well-known English common names."
    )


def main() -> None:
    """Standalone CLI helper to initialize the database and seed the initial species pool."""
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from app.db import DatabaseManager

    db_path = project_root / "data" / "studio.db"
    db = DatabaseManager(db_path)
    db.initialize()
    added = db.seed_initial_species()
    total = db.get_species_count()
    print(f"[SEED] Database ready at {db_path} | Newly added: {added} | Total species: {total}")


if __name__ == "__main__":
    main()
