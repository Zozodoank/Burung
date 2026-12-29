"""Multi-theme documentary profile registry for AvianAutoStudio (7 rich nature/wildlife themes + Auto-Mix)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

THEME_BIRDS = "birds"
THEME_MARINE = "marine"
THEME_MAMMALS = "mammals"
THEME_INSECTS = "insects"
THEME_REPTILES = "reptiles"
THEME_FLORA_FUNGI = "flora_fungi"
THEME_EARTH_WONDERS = "earth_wonders"
THEME_ALL = "all"

CONCRETE_THEMES: tuple[str, ...] = (
    THEME_BIRDS,
    THEME_MARINE,
    THEME_MAMMALS,
    THEME_INSECTS,
    THEME_REPTILES,
    THEME_FLORA_FUNGI,
    THEME_EARTH_WONDERS,
)
VALID_THEMES: tuple[str, ...] = CONCRETE_THEMES + (THEME_ALL,)


@dataclass(frozen=True)
class ThemeProfile:
    """Per-theme configuration driving scouting, Vision audit, framing, scripting, and natural audio."""

    theme_id: str
    label_id: str
    label_en: str
    icon: str
    description: str
    categories: tuple[str, ...]
    subject_noun: str
    subject_group_noun: str
    framing_mode: str  # bird_head | animal_head | focal_subject | plant_focal | landscape_focal
    require_face: bool
    motion_mode: str  # strict | stalking_friendly | timelapse_friendly
    audio_showcase_mode: str  # bird_song | animal_voice | nature_ambience | off
    min_distinct_behaviors: int
    forbidden_title_keywords: tuple[str, ...]
    captivity_block_prompt: str
    narrator_persona: str
    default_hashtags: tuple[str, ...]
    expansion_regions: tuple[str, ...]
    seed_subjects: tuple[tuple[str, str, str], ...] = ()


# Curated high-footage-availability 4K YouTube subjects for each non-bird theme
# Format: (common_name, scientific_or_subtitle, category)
MARINE_SEED_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    # cephalopod
    ("Giant Pacific Octopus", "Enteroctopus dofleini", "cephalopod"),
    ("Mimic Octopus", "Thaumoctopus mimicus", "cephalopod"),
    ("Blue-ringed Octopus", "Hapalochlaena lunulata", "cephalopod"),
    ("Coconut Octopus", "Amphioctopus marginatus", "cephalopod"),
    ("Common Cuttlefish", "Sepia officinalis", "cephalopod"),
    ("Flamboyant Cuttlefish", "Metasepia pfefferi", "cephalopod"),
    ("Caribbean Reef Squid", "Sepioteuthis sepioidea", "cephalopod"),
    # reef_predator
    ("Great White Shark", "Carcharodon carcharias", "reef_predator"),
    ("Whale Shark", "Rhincodon typus", "reef_predator"),
    ("Scalloped Hammerhead Shark", "Sphyrna lewini", "reef_predator"),
    ("Blacktip Reef Shark", "Carcharhinus melanopterus", "reef_predator"),
    ("Tiger Shark", "Galeocerdo cuvier", "reef_predator"),
    ("Giant Moray Eel", "Gymnothorax javanicus", "reef_predator"),
    ("Great Barracuda", "Sphyraena barracuda", "reef_predator"),
    ("Peacock Mantis Shrimp", "Odontodactylus scyllarus", "reef_predator"),
    # sea_turtle_ray
    ("Reef Manta Ray", "Mobula alfredi", "sea_turtle_ray"),
    ("Spotted Eagle Ray", "Aetobatus narinari", "sea_turtle_ray"),
    ("Green Sea Turtle", "Chelonia mydas", "sea_turtle_ray"),
    ("Hawksbill Sea Turtle", "Eretmochelys imbricata", "sea_turtle_ray"),
    ("Loggerhead Sea Turtle", "Caretta caretta", "sea_turtle_ray"),
    ("Bluespotted Ribbontail Ray", "Taeniura lymma", "sea_turtle_ray"),
    # marine_mammal
    ("Humpback Whale", "Megaptera novaeangliae", "marine_mammal"),
    ("Orca Killer Whale", "Orcinus orca", "marine_mammal"),
    ("Sperm Whale", "Physeter macrocephalus", "marine_mammal"),
    ("Bottlenose Dolphin", "Tursiops truncatus", "marine_mammal"),
    ("Spinner Dolphin", "Stenella longirostris", "marine_mammal"),
    ("Beluga Whale", "Delphinapterus leucas", "marine_mammal"),
    ("Dugong", "Dugong dugon", "marine_mammal"),
    # reef_fish
    ("Clownfish", "Amphiprion ocellaris", "reef_fish"),
    ("Mandarinfish", "Synchiropus splendidus", "reef_fish"),
    ("Red Lionfish", "Pterois volitans", "reef_fish"),
    ("Leafy Seadragon", "Phycodurus eques", "reef_fish"),
    ("Ribbon Eel", "Rhinomuraena quaesita", "reef_fish"),
    ("Boxfish", "Ostracion cubicus", "reef_fish"),
    ("Humphead Wrasse", "Cheilinus undulatus", "reef_fish"),
    ("Spotted Garden Eel", "Heteroconger hassi", "reef_fish"),
    # deep_jelly
    ("Moon Jellyfish", "Aurelia aurita", "deep_jelly"),
    ("Lion's Mane Jellyfish", "Cyanea capillata", "deep_jelly"),
    ("Spanish Dancer Nudibranch", "Hexabranchus sanguineus", "deep_jelly"),
    ("Pygmy Seahorse", "Hippocampus bargibanti", "deep_jelly"),
)

MAMMALS_SEED_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    # big_cat
    ("Snow Leopard", "Panthera uncia", "big_cat"),
    ("Cheetah", "Acinonyx jubatus", "big_cat"),
    ("African Lion", "Panthera leo", "big_cat"),
    ("Bengal Tiger", "Panthera tigris", "big_cat"),
    ("Jaguar", "Panthera onca", "big_cat"),
    ("African Leopard", "Panthera pardus", "big_cat"),
    ("Caracal", "Caracal caracal", "big_cat"),
    ("Eurasian Lynx", "Lynx lynx", "big_cat"),
    ("Serval", "Leptailurus serval", "big_cat"),
    # canid
    ("Gray Wolf", "Canis lupus", "canid"),
    ("Arctic Fox", "Vulpes lagopus", "canid"),
    ("Red Fox", "Vulpes vulpes", "canid"),
    ("Fennec Fox", "Vulpes zerda", "canid"),
    ("African Wild Dog", "Lycaon pictus", "canid"),
    ("Coyote", "Canis latrans", "canid"),
    # primate
    ("Bornean Orangutan", "Pongo pygmaeus", "primate"),
    ("Mountain Gorilla", "Gorilla beringei", "primate"),
    ("Japanese Macaque", "Macaca fuscata", "primate"),
    ("Golden Snub-nosed Monkey", "Rhinopithecus roxellana", "primate"),
    ("Ring-tailed Lemur", "Lemur catta", "primate"),
    ("Lar Gibbon", "Hylobates lar", "primate"),
    ("Howler Monkey", "Alouatta palliata", "primate"),
    # aquatic_mammal
    ("Sea Otter", "Enhydra lutris", "aquatic_mammal"),
    ("Giant River Otter", "Pteronura brasiliensis", "aquatic_mammal"),
    ("North American Beaver", "Castor canadensis", "aquatic_mammal"),
    ("Platypus", "Ornithorhynchus anatinus", "aquatic_mammal"),
    ("Harbor Seal", "Phoca vitulina", "aquatic_mammal"),
    ("Capybara", "Hydrochoerus hydrochaeris", "aquatic_mammal"),
    # marsupial_exotic
    ("Red Panda", "Ailurus fulgens", "marsupial_exotic"),
    ("Red Kangaroo", "Osphranter rufus", "marsupial_exotic"),
    ("Koala", "Phascolarctos cinereus", "marsupial_exotic"),
    ("Meerkat", "Suricata suricatta", "marsupial_exotic"),
    ("Honey Badger", "Mellivora capensis", "marsupial_exotic"),
    ("Giant Anteater", "Myrmecophaga tridactyla", "marsupial_exotic"),
    ("Three-toed Sloth", "Bradypus tridactylus", "marsupial_exotic"),
    # ungulate_bear
    ("African Savanna Elephant", "Loxodonta africana", "ungulate_bear"),
    ("Grizzly Bear", "Ursus arctos", "ungulate_bear"),
    ("Polar Bear", "Ursus maritimus", "ungulate_bear"),
    ("Rocky Mountain Elk", "Cervus canadensis", "ungulate_bear"),
    ("Bighorn Sheep", "Ovis canadensis", "ungulate_bear"),
)

INSECTS_SEED_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    # mantis_predator
    ("Orchid Mantis", "Hymenopus coronatus", "mantis_predator"),
    ("European Mantis", "Mantis religiosa", "mantis_predator"),
    ("Ghost Mantis", "Phyllocrania paradoxa", "mantis_predator"),
    ("Emperor Dragonfly", "Anax imperator", "mantis_predator"),
    ("Blue-tailed Damselfly", "Ischnura elegans", "mantis_predator"),
    ("Assassin Bug", "Reduvius personatus", "mantis_predator"),
    ("Antlion", "Myrmeleon formicarius", "mantis_predator"),
    # spider_arachnid
    ("Peacock Jumping Spider", "Maratus volans", "spider_arachnid"),
    ("Bold Jumping Spider", "Phidippus audax", "spider_arachnid"),
    ("Golden Silk Orb-weaver", "Trichonephila clavipes", "spider_arachnid"),
    ("Crab Spider", "Misumena vatia", "spider_arachnid"),
    ("Trapdoor Spider", "Ummidia audouini", "spider_arachnid"),
    # social_colony
    ("Leafcutter Ant", "Atta cephalotes", "social_colony"),
    ("Weaver Ant", "Oecophylla smaragdina", "social_colony"),
    ("Army Ant", "Eciton burchellii", "social_colony"),
    ("Western Honeybee", "Apis mellifera", "social_colony"),
    ("Buff-tailed Bumblebee", "Bombus terrestris", "social_colony"),
    ("Paper Wasp", "Polistes dominula", "social_colony"),
    # beetle_armored
    ("Hercules Beetle", "Dynastes hercules", "beetle_armored"),
    ("Japanese Rhinoceros Beetle", "Trypoxylus dichotomus", "beetle_armored"),
    ("Stag Beetle", "Lucanus cervus", "beetle_armored"),
    ("Sacred Dung Beetle", "Scarabaeus sacer", "beetle_armored"),
    ("Bombardier Beetle", "Brachinus crepitans", "beetle_armored"),
    ("Seven-spot Ladybug", "Coccinella septempunctata", "beetle_armored"),
    # pollinator_butterfly
    ("Monarch Butterfly", "Danaus plexippus", "pollinator_butterfly"),
    ("Blue Morpho Butterfly", "Morpho menelaus", "pollinator_butterfly"),
    ("Atlas Moth", "Attacus atlas", "pollinator_butterfly"),
    ("Hummingbird Hawk-moth", "Macroglossum stellatarum", "pollinator_butterfly"),
    ("Luna Moth", "Actias luna", "pollinator_butterfly"),
    # acoustic_insect
    ("Periodical Cicada", "Magicicada septendecim", "acoustic_insect"),
    ("Common Firefly", "Photinus pyralis", "acoustic_insect"),
    ("Field Cricket", "Gryllus campestris", "acoustic_insect"),
    ("Giant Leaf Insect", "Phyllium giganteum", "acoustic_insect"),
    ("Bush Cricket Katydid", "Tettigonia viridissima", "acoustic_insect"),
)

REPTILES_SEED_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    # lizard_chameleon
    ("Panther Chameleon", "Furcifer pardalis", "lizard_chameleon"),
    ("Veiled Chameleon", "Chamaeleo calyptratus", "lizard_chameleon"),
    ("Komodo Dragon", "Varanus komodoensis", "lizard_chameleon"),
    ("Galapagos Marine Iguana", "Amblyrhynchus cristatus", "lizard_chameleon"),
    ("Frilled-neck Lizard", "Chlamydosaurus kingii", "lizard_chameleon"),
    ("Plumed Basilisk Lizard", "Basiliscus plumifrons", "lizard_chameleon"),
    ("Thorny Devil", "Moloch horridus", "lizard_chameleon"),
    ("Tokay Gecko", "Gekko gecko", "lizard_chameleon"),
    ("Leaf-tailed Gecko", "Uroplatus phantasticus", "lizard_chameleon"),
    ("Gila Monster", "Heloderma suspectum", "lizard_chameleon"),
    # frog_amphibian
    ("Red-eyed Tree Frog", "Agalychnis callidryas", "frog_amphibian"),
    ("Blue Poison Dart Frog", "Dendrobates tinctorius", "frog_amphibian"),
    ("Strawberry Poison Dart Frog", "Oophaga pumilio", "frog_amphibian"),
    ("Glass Frog", "Hyalinobatrachium fleischmanni", "frog_amphibian"),
    ("Wallace's Flying Frog", "Rhacophorus nigropalmatus", "frog_amphibian"),
    ("European Tree Frog", "Hyla arborea", "frog_amphibian"),
    ("American Bullfrog", "Lithobates catesbeianus", "frog_amphibian"),
    # salamander_newt
    ("Fire Salamander", "Salamandra salamandra", "salamander_newt"),
    ("Japanese Giant Salamander", "Andrias japonicus", "salamander_newt"),
    ("Wild Axolotl", "Ambystoma mexicanum", "salamander_newt"),
    ("Smooth Newt", "Lissotriton vulgaris", "salamander_newt"),
    # snake_serpent
    ("King Cobra", "Ophiophagus hannah", "snake_serpent"),
    ("Green Anaconda", "Eunectes murinus", "snake_serpent"),
    ("Emerald Tree Boa", "Corallus caninus", "snake_serpent"),
    ("Sidewinder Rattlesnake", "Crotalus cerastes", "snake_serpent"),
    ("Banded Sea Krait", "Laticauda colubrina", "snake_serpent"),
    ("Gaboon Viper", "Bitis gabonica", "snake_serpent"),
    ("Paradise Flying Snake", "Chrysopelea paradisi", "snake_serpent"),
    # crocodilian_turtle
    ("Saltwater Crocodile", "Crocodylus porosus", "crocodilian_turtle"),
    ("Indian Gharial", "Gavialis gangeticus", "crocodilian_turtle"),
    ("American Alligator", "Alligator mississippiensis", "crocodilian_turtle"),
    ("Galapagos Giant Tortoise", "Chelonoidis niger", "crocodilian_turtle"),
    ("Alligator Snapping Turtle", "Macrochelys temminckii", "crocodilian_turtle"),
)

FLORA_FUNGI_SEED_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    # carnivorous_plant
    ("Venus Flytrap", "Dionaea muscipula", "carnivorous_plant"),
    ("Tropical Pitcher Plant", "Nepenthes rajah", "carnivorous_plant"),
    ("Cape Sundew", "Drosera capensis", "carnivorous_plant"),
    ("Cobra Lily", "Darlingtonia californica", "carnivorous_plant"),
    ("Trumpet Pitcher Plant", "Sarracenia flava", "carnivorous_plant"),
    ("Aquatic Bladderwort", "Utricularia vulgaris", "carnivorous_plant"),
    ("Butterwort Plant", "Pinguicula moranensis", "carnivorous_plant"),
    # moving_explosive_plant
    ("Sensitive Plant Mimosa", "Mimosa pudica", "moving_explosive_plant"),
    ("Himalayan Balsam Exploding Seed", "Impatiens glandulifera", "moving_explosive_plant"),
    ("Squirting Cucumber", "Ecballium elaterium", "moving_explosive_plant"),
    ("Dancing Telegraph Plant", "Codariocalyx motorius", "moving_explosive_plant"),
    ("Common Sunflower Heliotropism", "Helianthus annuus", "moving_explosive_plant"),
    ("Climbing Tendril Vine", "Passiflora caerulea", "moving_explosive_plant"),
    # giant_rare_bloom
    ("Corpse Flower Titan Arum", "Amorphophallus titanum", "giant_rare_bloom"),
    ("Rafflesia Monster Flower", "Rafflesia arnoldii", "giant_rare_bloom"),
    ("Queen of the Night Cactus", "Epiphyllum oxypetalum", "giant_rare_bloom"),
    ("Giant Amazon Water Lily", "Victoria amazonica", "giant_rare_bloom"),
    ("Sacred Lotus Flower", "Nelumbo nucifera", "giant_rare_bloom"),
    ("Bird of Paradise Flower", "Strelitzia reginae", "giant_rare_bloom"),
    ("Ghost Orchid", "Dendrophylax lindenii", "giant_rare_bloom"),
    ("Baobab Tree", "Adansonia digitata", "giant_rare_bloom"),
    # bioluminescent_fungi
    ("Bioluminescent Mycena Mushroom", "Mycena chlorophos", "bioluminescent_fungi"),
    ("Ghost Fungus", "Omphalotus nidiformis", "bioluminescent_fungi"),
    ("Bitter Oyster Bioluminescent Fungi", "Panellus stipticus", "bioluminescent_fungi"),
    ("Veiled Lady Mushroom", "Phallus indusiatus", "bioluminescent_fungi"),
    # spore_parasitic_fungi
    ("Zombie Ant Cordyceps Fungus", "Ophiocordyceps unilateralis", "spore_parasitic_fungi"),
    ("Giant Puffball Mushroom", "Calvatia gigantea", "spore_parasitic_fungi"),
    ("Slime Mold Network", "Physarum polycephalum", "spore_parasitic_fungi"),
    ("Bird's Nest Fungus", "Cyathus striatus", "spore_parasitic_fungi"),
    ("Lion's Mane Mushroom", "Hericium erinaceus", "spore_parasitic_fungi"),
)

EARTH_WONDERS_SEED_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    # volcano_lava
    ("Kilauea Active Lava Flow", "Hawaii Volcanoes", "volcano_lava"),
    ("Icelandic Fissure Volcano Eruption", "Reykjanes Iceland", "volcano_lava"),
    ("Mount Etna Volcanic Eruption", "Sicily Italy", "volcano_lava"),
    ("Stromboli Night Volcano", "Aeolian Islands", "volcano_lava"),
    ("Volcanic Lightning Plume", "Dirty Thunderstorm", "volcano_lava"),
    # aurora_sky
    ("Aurora Borealis Northern Lights", "Arctic Circle", "aurora_sky"),
    ("Aurora Australis Southern Lights", "Antarctic Sky", "aurora_sky"),
    ("Noctilucent Night Clouds", "Mesospheric Ice Clouds", "aurora_sky"),
    ("Catatumbo Perpetual Lightning", "Lake Maracaibo", "aurora_sky"),
    ("Supercell Mesocyclone Storm", "Great Plains Tornado Alley", "aurora_sky"),
    # ice_glacier
    ("Perito Moreno Glacier Calving", "Patagonia Argentina", "ice_glacier"),
    ("Ilulissat Icefjord Icebergs", "Greenland Glacier", "ice_glacier"),
    ("Vatnajokull Blue Ice Cave", "Iceland Glacier", "ice_glacier"),
    ("Lake Baikal Turquoise Ice", "Siberia Frozen Lake", "ice_glacier"),
    # ocean_water_wonder
    ("Bioluminescent Ocean Waves", "Glowing Dinoflagellates", "ocean_water_wonder"),
    ("Victoria Falls Waterfall", "Zambezi River", "ocean_water_wonder"),
    ("Iguazu Falls", "Parana River", "ocean_water_wonder"),
    ("Angel Falls", "Canaima Venezuela", "ocean_water_wonder"),
    ("Yosemite Horsetail Firefall", "Sierra Nevada", "ocean_water_wonder"),
    ("Great Blue Hole", "Belize Barrier Reef", "ocean_water_wonder"),
    # geothermal_cave
    ("Old Faithful Geyser Eruption", "Yellowstone Geothermal", "geothermal_cave"),
    ("Grand Prismatic Hot Spring", "Yellowstone Thermophiles", "geothermal_cave"),
    ("Waitomo Glowworm Caves", "New Zealand Limestone", "geothermal_cave"),
    ("Salar de Uyuni Salt Mirror", "Bolivian Altiplano", "geothermal_cave"),
    ("Danxia Rainbow Mountains", "Zhangye Sandstone", "geothermal_cave"),
    ("Fingal's Cave Basalt Columns", "Staffa Scotland", "geothermal_cave"),
    ("Atacama Flowering Desert", "Chile Desert Bloom", "geothermal_cave"),
    ("Namib Coastal Sand Dunes", "Namibia Atlantic Desert", "geothermal_cave"),
)


THEME_PROFILES: dict[str, ThemeProfile] = {
    THEME_BIRDS: ThemeProfile(
        theme_id=THEME_BIRDS,
        label_id="Burung Liar",
        label_en="Wild Birds",
        icon="🦅",
        description="Dokumenter burung liar dunia (elang, kolibri, beo, kingfisher, burung laut & pengicau; bebas burung hantu & unggas ternak).",
        categories=("raptor", "seabird", "wader", "waterfowl", "songbird", "parrot", "exotic"),
        subject_noun="wild bird",
        subject_group_noun="wild birds",
        framing_mode="bird_head",
        require_face=True,
        motion_mode="strict",
        audio_showcase_mode="bird_song",
        min_distinct_behaviors=2,
        forbidden_title_keywords=(),
        captivity_block_prompt=(
            "Metal cages, wire mesh, aviary netting, fences, metal poles/stakes, concrete enclosures, "
            "feeding bowls/dishes, zoos, buildings, patios, domestic backyard/farm yards, OR domestic/terrestrial "
            "ground poultry (chickens, roosters, turkeys, guineafowl, ostriches, emus, farm fowl)."
        ),
        narrator_persona="wildlife educator and BBC Earth / Cornell Lab style storyteller",
        default_hashtags=("#Birds", "#Wildlife", "#Nature", "#WildBirds", "#Ornithology"),
        expansion_regions=(),
        seed_subjects=(),  # Birds use existing data/seed_species.py 160+ curated pool
    ),
    THEME_MARINE: ThemeProfile(
        theme_id=THEME_MARINE,
        label_id="Biota Laut",
        label_en="Marine Life",
        icon="🐙",
        description="Hiu, pari manta, gurita, paus, lumba-lumba, penyu, ubur-ubur & biota terumbu karang liar 4K (bebas akuarium & penyelam).",
        categories=("cephalopod", "reef_predator", "sea_turtle_ray", "marine_mammal", "reef_fish", "deep_jelly"),
        subject_noun="wild marine creature",
        subject_group_noun="wild ocean wildlife",
        framing_mode="focal_subject",
        require_face=False,
        motion_mode="strict",
        audio_showcase_mode="animal_voice",
        min_distinct_behaviors=2,
        forbidden_title_keywords=(
            "aquarium",
            "fish tank",
            "reef tank",
            "pet fish",
            "seaworld",
            "oceanarium",
            "dolphinarium",
            "fishing",
            "catch and cook",
            "sushi",
            "sashimi",
            "mukbang",
            "recipe",
            "cooking",
            "seafood",
            "unboxing",
            "scuba vlog",
        ),
        captivity_block_prompt=(
            "Aquarium glass tanks, indoor fish tanks, SeaWorld/oceanarium pools, scuba divers, snorkelers, "
            "flippers, dive masks, underwater cages, fishing hooks/nets, boats, or dead fish/seafood."
        ),
        narrator_persona="oceanographer and BBC Blue Planet style marine wildlife storyteller",
        default_hashtags=("#MarineLife", "#Ocean", "#Underwater", "#SeaCreatures", "#Wildlife"),
        expansion_regions=(
            "Coral Triangle & Raja Ampat reefs (Indonesia, Papua, Philippines)",
            "Great Barrier Reef & South Pacific islands",
            "Galapagos, Baja California & Eastern Pacific upwelling",
            "Red Sea & Indian Ocean coral atolls",
            "Arctic, Monterey Bay & temperate kelp forests",
            "Caribbean reefs & Atlantic pelagic waters",
        ),
        seed_subjects=MARINE_SEED_SUBJECTS,
    ),
    THEME_MAMMALS: ThemeProfile(
        theme_id=THEME_MAMMALS,
        label_id="Mamalia Liar",
        label_en="Wild Mammals",
        icon="🦊",
        description="Kucing besar, rubah, serigala, berang-berang, primata, beruang & mamalia eksotis liar 4K (bebas kebun binatang & hewan peliharaan).",
        categories=("big_cat", "canid", "primate", "aquatic_mammal", "marsupial_exotic", "ungulate_bear"),
        subject_noun="wild mammal",
        subject_group_noun="wild mammals",
        framing_mode="animal_head",
        require_face=True,
        motion_mode="strict",
        audio_showcase_mode="animal_voice",
        min_distinct_behaviors=2,
        forbidden_title_keywords=(
            "zoo",
            "safari park",
            "pet ",
            "my pet",
            "cute pet",
            "puppy",
            "kitten",
            "house cat",
            "indoor",
            "sanctuary vlog",
            "petting",
            "hand feeding",
            "bottle feeding",
            "funny cats",
            "funny dogs",
            "compilation",
            "rescue vlog",
        ),
        captivity_block_prompt=(
            "Zoos, wire fences, concrete enclosures, cages, collars, leashes, indoor rooms, houses, "
            "safari vehicles/jeeps, human hands feeding animals, or domestic house pets."
        ),
        narrator_persona="field mammalogist and BBC Planet Earth style wildlife storyteller",
        default_hashtags=("#Wildlife", "#Mammals", "#Nature", "#WildAnimals", "#PlanetEarth"),
        expansion_regions=(
            "African savanna & Namib/Kalahari ecosystems",
            "Himalayas, Siberia & Asian temperate forests",
            "Borneo, Sumatra & Amazon rainforests",
            "North American Rockies, Yellowstone & Arctic tundra",
            "Australian outback & Madagascar endemic fauna",
            "European Alps, Carpathians & Scandinavian taiga",
        ),
        seed_subjects=MAMMALS_SEED_SUBJECTS,
    ),
    THEME_INSECTS: ThemeProfile(
        theme_id=THEME_INSECTS,
        label_id="Serangga & Makro",
        label_en="Insects & Macro",
        icon="🪲",
        description="Belalang sembah, laba-laba pelompat, semut pemotong daun, kumbang tanduk, lebah & kupu-kupu makro 4K liar.",
        categories=(
            "mantis_predator",
            "spider_arachnid",
            "social_colony",
            "beetle_armored",
            "pollinator_butterfly",
            "acoustic_insect",
        ),
        subject_noun="wild insect or arthropod",
        subject_group_noun="wild insects and arachnids",
        framing_mode="focal_subject",
        require_face=False,
        motion_mode="strict",
        audio_showcase_mode="animal_voice",
        min_distinct_behaviors=2,
        forbidden_title_keywords=(
            "pet spider",
            "pet mantis",
            "terrarium",
            "enclosure",
            "bug fight",
            "insect battle",
            "monster bug wars",
            "pest control",
            "exterminator",
            "squish",
            "kill bugs",
            "unboxing",
            "care guide",
            "feeding container",
            "plastic box",
        ),
        captivity_block_prompt=(
            "Plastic containers, glass terrariums, indoor desks/tables, human hands/tweezers holding insects, "
            "staged bug-fight arenas, pinned museum specimens, or 3D/CGI macro animations."
        ),
        narrator_persona="entomologist and BBC Life in the Undergrowth style macro storyteller",
        default_hashtags=("#Insects", "#MacroNature", "#Wildlife", "#Entomology", "#Bugs"),
        expansion_regions=(
            "Neotropical rainforests (Costa Rica, Ecuador, Amazon)",
            "Southeast Asian tropical jungles (Borneo, Malaysia, Indonesia)",
            "European & North American meadows and woodlands",
            "Australian bushland & desert macro ecosystems",
            "East Asian bamboo forests & Japanese mountain ecosystems",
        ),
        seed_subjects=INSECTS_SEED_SUBJECTS,
    ),
    THEME_REPTILES: ThemeProfile(
        theme_id=THEME_REPTILES,
        label_id="Reptil & Amfibi",
        label_en="Reptiles & Amphibians",
        icon="🦎",
        description="Bunglon, komodo, katak panah beracun, tokek, ular liar, salamander & buaya di habitat alami 4K (bebas terarium).",
        categories=(
            "lizard_chameleon",
            "frog_amphibian",
            "salamander_newt",
            "snake_serpent",
            "crocodilian_turtle",
        ),
        subject_noun="wild reptile or amphibian",
        subject_group_noun="wild reptiles and amphibians",
        framing_mode="animal_head",
        require_face=True,
        motion_mode="stalking_friendly",
        audio_showcase_mode="animal_voice",
        min_distinct_behaviors=2,
        forbidden_title_keywords=(
            "terrarium",
            "vivarium",
            "enclosure",
            "paludarium",
            "pet snake",
            "pet lizard",
            "pet frog",
            "pet gecko",
            "reptile room",
            "care guide",
            "feeding mice",
            "unboxing",
            "morph",
            "breeder",
            "snake handler",
            "snake catcher",
            "zoo",
        ),
        captivity_block_prompt=(
            "Glass terrariums, vivariums, plastic tubs, paper towel substrates, reptile heat lamps, "
            "zoos, indoor rooms, or human hands/hooks handling snakes or lizards."
        ),
        narrator_persona="herpetologist and BBC Life in Cold Blood style documentary storyteller",
        default_hashtags=("#Reptiles", "#Amphibians", "#Wildlife", "#Nature", "#Herpetology"),
        expansion_regions=(
            "Madagascar & African rainforests/savannas",
            "Indonesian islands, Borneo & Southeast Asian jungles",
            "Central & South American cloud forests and Amazon",
            "Australian outback & tropical rainforests",
            "North American wetlands, deserts & Japanese mountain streams",
        ),
        seed_subjects=REPTILES_SEED_SUBJECTS,
    ),
    THEME_FLORA_FUNGI: ThemeProfile(
        theme_id=THEME_FLORA_FUNGI,
        label_id="Flora & Jamur",
        label_en="Flora & Fungi",
        icon="🌿",
        description="Tumbuhan karnivora, bunga langka mekar time-lapse, jamur bioluminesen, Cordyceps & biji meledak 4K.",
        categories=(
            "carnivorous_plant",
            "moving_explosive_plant",
            "giant_rare_bloom",
            "bioluminescent_fungi",
            "spore_parasitic_fungi",
        ),
        subject_noun="living wild plant or fungus",
        subject_group_noun="extraordinary plants and fungi",
        framing_mode="plant_focal",
        require_face=False,
        motion_mode="timelapse_friendly",
        audio_showcase_mode="off",
        min_distinct_behaviors=1,
        forbidden_title_keywords=(
            "houseplant",
            "potting",
            "repotting",
            "gardening tips",
            "plant care",
            "fertilizer",
            "nursery tour",
            "plant haul",
            "unboxing",
            "cooking",
            "recipe",
            "foraging vlog",
            "buy plants",
            "indoor garden",
            "diy planter",
            "pruning tutorial",
        ),
        captivity_block_prompt=(
            "Indoor plastic plant pots, kitchen counters, garden store shelves, gardening tutorials, "
            "human hands planting/pruning, or static unmoving slideshow photos."
        ),
        narrator_persona="botanist, mycologist, and BBC The Green Planet style science storyteller",
        default_hashtags=("#Plants", "#Botany", "#Fungi", "#TimeLapse", "#Nature"),
        expansion_regions=(
            "Borneo, Sumatra & tropical rainforest botanical wonders",
            "Amazon basin & South American cloud forest flora",
            "North American bogs & temperate old-growth mushroom forests",
            "African savannas, Madagascar & arid succulent adaptations",
            "Japanese & Pacific Northwest bioluminescent and moss forests",
        ),
        seed_subjects=FLORA_FUNGI_SEED_SUBJECTS,
    ),
    THEME_EARTH_WONDERS: ThemeProfile(
        theme_id=THEME_EARTH_WONDERS,
        label_id="Fenomena Alam",
        label_en="Earth Wonders",
        icon="🌋",
        description="Lava gunung berapi, aurora borealis, gletser runtuh, geyser, ombak bioluminesen, air terjun & badai petir 4K.",
        categories=(
            "volcano_lava",
            "aurora_sky",
            "ice_glacier",
            "ocean_water_wonder",
            "geothermal_cave",
        ),
        subject_noun="natural earth phenomenon",
        subject_group_noun="extraordinary earth and geological phenomena",
        framing_mode="landscape_focal",
        require_face=False,
        motion_mode="timelapse_friendly",
        audio_showcase_mode="nature_ambience",
        min_distinct_behaviors=1,
        forbidden_title_keywords=(
            "travel vlog",
            "my trip",
            "tour guide",
            "hotel review",
            "backpacking",
            "travel guide",
            "things to do",
            "top 10 places",
            "relaxing music",
            "sleep music",
            "meditation",
            "study music",
            "ambient music",
            "10 hours",
            "8 hours",
            "screensaver",
            "news report",
            "breaking news",
        ),
        captivity_block_prompt=(
            "Human tourists, vloggers, tour crowds, selfie sticks, parking lots, cars, buildings, "
            "news broadcast desks, lower-third news banners, or static unmoving wallpaper photos."
        ),
        narrator_persona="geologist, earth scientist, and BBC Earth Power of the Planet style storyteller",
        default_hashtags=("#EarthWonders", "#Nature", "#Geology", "#PlanetEarth", "#Science"),
        expansion_regions=(
            "Iceland, Hawaii & Pacific Ring of Fire volcanic wonders",
            "Arctic Circle, Greenland, Patagonia & polar aurora/glacier phenomena",
            "Yellowstone, New Zealand & global geothermal wonders",
            "South America & Africa dramatic waterfalls, deserts & salt flats",
            "Bioluminescent coasts, limestone caves & extreme weather wonders",
        ),
        seed_subjects=EARTH_WONDERS_SEED_SUBJECTS,
    ),
}


def resolve_theme_id(species_or_theme: Any) -> str:
    """Resolve a concrete theme_id ('birds', 'marine', ...) from a species dict or theme string."""
    if isinstance(species_or_theme, dict):
        raw = str(species_or_theme.get("theme") or "").strip().lower()
        if raw in THEME_PROFILES:
            return raw
        cat = str(species_or_theme.get("category") or "").strip().lower()
        if cat:
            for tid, prof in THEME_PROFILES.items():
                if cat in prof.categories:
                    return tid
        return THEME_BIRDS
    raw = str(species_or_theme or "").strip().lower()
    if raw in THEME_PROFILES:
        return raw
    return THEME_BIRDS


def normalize_selected_theme(theme_id: Optional[str]) -> str:
    """Validate operator-selected active theme (any concrete theme or 'all')."""
    raw = str(theme_id or "").strip().lower()
    if raw in VALID_THEMES:
        return raw
    return THEME_BIRDS


def get_theme_profile(species_or_theme: Any) -> ThemeProfile:
    """Return concrete ThemeProfile for a species dict or theme string."""
    return THEME_PROFILES[resolve_theme_id(species_or_theme)]


def list_theme_metadata() -> list[dict[str, Any]]:
    """Return ordered metadata for all concrete themes plus 'all' mix option (for UI & API)."""
    items: list[dict[str, Any]] = []
    for tid in CONCRETE_THEMES:
        prof = THEME_PROFILES[tid]
        items.append(
            {
                "id": prof.theme_id,
                "label": prof.label_id,
                "label_en": prof.label_en,
                "icon": prof.icon,
                "description": prof.description,
                "categories": list(prof.categories),
                "audio_showcase_mode": prof.audio_showcase_mode,
                "motion_mode": prof.motion_mode,
            }
        )
    items.append(
        {
            "id": THEME_ALL,
            "label": "Semua Tema (Mix)",
            "label_en": "All Themes Auto-Rotate",
            "icon": "🌍",
            "description": "Rotasi otomatis bergantian lintas 7 tema alam & satwa liar (Burung, Laut, Mamalia, Serangga, Reptil, Flora, Fenomena Alam).",
            "categories": [],
            "audio_showcase_mode": "adaptive",
            "motion_mode": "adaptive",
        }
    )
    return items


def build_theme_expansion_prompt(
    theme_id: str,
    existing_names: Sequence[str],
    *,
    batch_size: int = 120,
    region_focus: str = "",
) -> str:
    """Build LLM prompt to auto-expand subjects for any non-bird theme with 4K-abundant authentic subjects."""
    prof = get_theme_profile(theme_id)
    cats_str = ", ".join(prof.categories)
    existing_sample = ", ".join(list(existing_names)[:140])
    region_line = f"Primary focus region / ecosystem: {region_focus}\n" if region_focus else ""
    extra_rule = ""
    if prof.theme_id == THEME_FLORA_FUNGI:
        extra_rule = (
            "- ONLY choose plants and fungi with DRAMATIC VISUAL ACTION or TIME-LAPSE footage on YouTube "
            "(carnivorous traps, explosive seeds, moving leaves, night-blooming/giant flowers, bioluminescent or spore-bursting fungi, slime molds).\n"
        )
    elif prof.theme_id == THEME_EARTH_WONDERS:
        extra_rule = (
            "- ONLY choose REAL, famous geological, oceanic, glacial, volcanic, geothermal, or atmospheric wonders "
            "with abundant 4K real-camera documentary footage on YouTube.\n"
        )
    else:
        extra_rule = (
            f"- ONLY choose WILD {prof.subject_group_noun} that are WELL-FILMED in 4K/1080p natural habitat on YouTube "
            f"(skip domestic pets, farm livestock, and ultra-cryptic extinct/unfilmed species).\n"
        )

    return (
        f"Generate exactly {batch_size} DISTINCT, authentic {prof.subject_group_noun} for a BBC Earth style 4K documentary series.\n"
        f"{region_line}"
        f"STRICT RULES:\n"
        f"{extra_rule}"
        f"- Each entry MUST have: common_name (clear English name), scientific_name (real Latin binomial, or concise geographic/geological subtitle for earth wonders), "
        f"and category MUST be one of: [{cats_str}].\n"
        f"- Do NOT repeat any of these existing names: {existing_sample}\n"
        f"Return STRICT JSON object: {{\"species\": [{{\"common_name\": \"...\", \"scientific_name\": \"...\", \"category\": \"...\"}}]}}"
    )


def sanitize_theme_expansion_batch(
    theme_id: str,
    raw_items: Sequence[dict[str, Any]],
) -> list[tuple[str, str, str]]:
    """Validate and deduplicate LLM-generated expansion rows for a non-bird theme."""
    prof = get_theme_profile(theme_id)
    valid_cats = set(prof.categories)
    fallback_cat = prof.categories[0]
    cleaned: list[tuple[str, str, str]] = []
    seen_common: set[str] = set()
    seen_sci: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        common = str(item.get("common_name") or "").strip()
        sci = str(item.get("scientific_name") or "").strip()
        cat = str(item.get("category") or "").strip().lower().replace(" ", "_")
        if not common or not sci or len(common) < 3 or len(sci) < 3:
            continue
        if cat not in valid_cats:
            cat = fallback_cat
        ck = common.lower()
        sk = sci.lower()
        if ck in seen_common or sk in seen_sci:
            continue
        seen_common.add(ck)
        seen_sci.add(sk)
        cleaned.append((common, sci, cat))
    return cleaned
