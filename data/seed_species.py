"""Initial seeder (160 authentic wild bird & wild fowl species) and expansion utilities."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Iterable, Sequence

VALID_CATEGORIES: tuple[str, ...] = (
    "raptor",
    "poultry",
    "exotic",
    "waterfowl",
    "songbird",
    "owl",
    "wader",
    "seabird",
    "parrot",
    "flightless",
)

# 160 authentic wild bird and wild fowl species (16 per category)
SEED_SPECIES: list[tuple[str, str, str]] = [
    # --- RAPTOR (16) ---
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
    # --- POULTRY / WILD GALLIFORMS (16) ---
    ("Green Junglefowl", "Gallus varius", "poultry"),
    ("Red Junglefowl", "Gallus gallus", "poultry"),
    ("Indian Peafowl", "Pavo cristatus", "poultry"),
    ("Green Peafowl", "Pavo muticus", "poultry"),
    ("Golden Pheasant", "Chrysolophus pictus", "poultry"),
    ("Lady Amherst's Pheasant", "Chrysolophus amherstiae", "poultry"),
    ("Great Argus Pheasant", "Argusianus argus", "poultry"),
    ("Himalayan Monal", "Lophophorus impejanus", "poultry"),
    ("Temminck's Tragopan", "Tragopan temminckii", "poultry"),
    ("Greater Sage-Grouse", "Centrocercus urophasianus", "poultry"),
    ("Western Capercaillie", "Tetrao urogallus", "poultry"),
    ("Wild Turkey", "Meleagris gallopavo", "poultry"),
    ("Ocellated Turkey", "Meleagris ocellata", "poultry"),
    ("Vulturine Guineafowl", "Acryllium vulturinum", "poultry"),
    ("Helmeted Guineafowl", "Numida meleagris", "poultry"),
    ("Australian Brushturkey", "Alectura lathami", "poultry"),
    # --- EXOTIC (16) ---
    ("Greater Bird-of-Paradise", "Paradisaea apoda", "exotic"),
    ("Wilson's Bird-of-Paradise", "Diphyllodes respublica", "exotic"),
    ("Superb Bird-of-Paradise", "Lophorina superba", "exotic"),
    ("King of Saxony Bird-of-Paradise", "Pteridophora alberti", "exotic"),
    ("Great Hornbill", "Buceros bicornis", "exotic"),
    ("Rhinoceros Hornbill", "Buceros rhinoceros", "exotic"),
    ("Southern Ground Hornbill", "Bucorvus leadbeateri", "exotic"),
    ("Resplendent Quetzal", "Pharomachrus mocinno", "exotic"),
    ("Victoria Crowned Pigeon", "Goura victoria", "exotic"),
    ("Lilac-breasted Roller", "Coracias caudatus", "exotic"),
    ("Toco Toucan", "Ramphastos toco", "exotic"),
    ("Keel-billed Toucan", "Ramphastos sulfuratus", "exotic"),
    ("Hoatzin", "Opisthocomus hoazin", "exotic"),
    ("Andean Cock-of-the-Rock", "Rupicola peruvianus", "exotic"),
    ("Great Blue Turaco", "Corythaeola cristata", "exotic"),
    ("Sword-billed Hummingbird", "Ensifera ensifera", "exotic"),
    # --- WATERFOWL (16) ---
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
    # --- SONGBIRD (16) ---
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
    # --- OWL (16) ---
    ("Snowy Owl", "Bubo scandiacus", "owl"),
    ("Great Horned Owl", "Bubo virginianus", "owl"),
    ("Eurasian Eagle-Owl", "Bubo bubo", "owl"),
    ("Great Grey Owl", "Strix nebulosa", "owl"),
    ("Barn Owl", "Tyto alba", "owl"),
    ("Burrowing Owl", "Athene cunicularia", "owl"),
    ("Blakiston's Fish Owl", "Bubo blakistoni", "owl"),
    ("Pel's Fishing Owl", "Scotopelia peli", "owl"),
    ("Spectacled Owl", "Pulsatrix perspicillata", "owl"),
    ("Northern Saw-whet Owl", "Aegolius acadicus", "owl"),
    ("Barred Owl", "Strix varia", "owl"),
    ("Short-eared Owl", "Asio flammeus", "owl"),
    ("Long-eared Owl", "Asio otus", "owl"),
    ("Northern Hawk Owl", "Surnia ulula", "owl"),
    ("Little Owl", "Athene noctua", "owl"),
    ("Verreaux's Eagle-Owl", "Bubo lacteus", "owl"),
    # --- WADER (16) ---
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
    # --- SEABIRD (16) ---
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
    # --- PARROT (16) ---
    ("Hyacinth Macaw", "Anodorhynchus hyacinthinus", "parrot"),
    ("Scarlet Macaw", "Ara macao", "parrot"),
    ("Blue-and-yellow Macaw", "Ara ararauna", "parrot"),
    ("Palm Cockatoo", "Probosciger aterrimus", "parrot"),
    ("Sulphur-crested Cockatoo", "Cacatua galerita", "parrot"),
    ("Major Mitchell's Cockatoo", "Cacatua leadbeateri", "parrot"),
    ("Kea", "Nestor notabilis", "parrot"),
    ("Kakapo", "Strigops habroptilus", "parrot"),
    ("Eclectus Parrot", "Eclectus roratus", "parrot"),
    ("Rainbow Lorikeet", "Trichoglossus moluccanus", "parrot"),
    ("African Grey Parrot", "Psittacus erithacus", "parrot"),
    ("Pesquet's Parrot", "Psittrichas fulgidus", "parrot"),
    ("Sun Conure", "Aratinga solstitialis", "parrot"),
    ("Rose-ringed Parakeet", "Psittacula krameri", "parrot"),
    ("Galah Cockatoo", "Eolophus roseicapilla", "parrot"),
    ("Golden Parakeet", "Guaruba guarouba", "parrot"),
    # --- FLIGHTLESS (16) ---
    ("Southern Cassowary", "Casuarius casuarius", "flightless"),
    ("Northern Cassowary", "Casuarius unappendiculatus", "flightless"),
    ("Common Ostrich", "Struthio camelus", "flightless"),
    ("Emu", "Dromaius novaehollandiae", "flightless"),
    ("Greater Rhea", "Rhea americana", "flightless"),
    ("North Island Brown Kiwi", "Apteryx mantelli", "flightless"),
    ("Great Spotted Kiwi", "Apteryx maxima", "flightless"),
    ("Emperor Penguin", "Aptenodytes forsteri", "flightless"),
    ("King Penguin", "Aptenodytes patagonicus", "flightless"),
    ("Adelie Penguin", "Pygoscelis adeliae", "flightless"),
    ("Gentoo Penguin", "Pygoscelis papua", "flightless"),
    ("Chinstrap Penguin", "Pygoscelis antarcticus", "flightless"),
    ("Rockhopper Penguin", "Eudyptes chrysocome", "flightless"),
    ("Galapagos Penguin", "Spheniscus mendiculus", "flightless"),
    ("Flightless Cormorant", "Nannopterum harrisi", "flightless"),
    ("South Island Takahe", "Porphyrio hochstetteri", "flightless"),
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
        "galliform": "poultry",
        "gamebird": "poultry",
        "pheasant": "poultry",
        "junglefowl": "poultry",
        "duck": "waterfowl",
        "goose": "waterfowl",
        "swan": "waterfowl",
        "tropical": "exotic",
        "passerine": "songbird",
        "wading": "wader",
        "shorebird": "wader",
        "heron": "wader",
        "stork": "wader",
        "crane": "wader",
        "pelagic": "seabird",
        "marine": "seabird",
        "psittacine": "parrot",
        "macaw": "parrot",
        "cockatoo": "parrot",
        "ratite": "flightless",
        "penguin": "flightless",
    }
    return alias_map.get(cleaned, "exotic")


def sanitize_species_batch(
    raw_items: Iterable[dict],
) -> list[tuple[str, str, str]]:
    """Validate and sanitize a list of species dicts returned by Gemini expansion."""
    valid_rows: list[tuple[str, str, str]] = []
    seen_common: set[str] = set()
    seen_sci: set[str] = set()

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        common = " ".join(str(item.get("common_name", "")).strip().split())
        scientific = " ".join(str(item.get("scientific_name", "")).strip().split())
        category = normalize_category(str(item.get("category", "exotic")))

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
        f"Generate exactly {batch_size} additional authentic, real-world WILD bird and wild fowl "
        f"species suitable for high-resolution nature wildlife documentaries. "
        f"Do NOT include domestic pets, farm breeds, fictional birds, or duplicates.\n"
        f"Current database already contains {len(existing_names)} species. Prioritize lesser-known "
        f"and regionally diverse wild species (Africa, South America, Southeast Asia, Australasia, Eurasia, Americas).\n"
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
