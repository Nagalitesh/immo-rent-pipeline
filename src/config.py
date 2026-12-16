"""Central configuration: paths, seeds and column groups."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "immo_data.csv"
DATA_CLEAN = ROOT / "data" / "processed" / "clean.parquet"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
METRICS_DIR = ROOT / "reports" / "metrics"

SEED = 42
TARGET = "baseRent"          # cold rent in EUR per month

# Where the raw CSV comes from. Put a direct-download link here (e.g. a Google Drive
# file id for gdown). The file is ~285 MB, so it is NOT committed to GitHub.
DATA_GDRIVE_ID = ""          # <-- TODO: paste your Drive file id
DATA_URL = ""                # <-- or a direct https URL

# Columns that are deliberately NOT used as features.
#  - totalRent, baseRentRange: derived from the target (leakage)
#  - serviceCharge, heatingCosts: cost components of totalRent, unknown when pricing a flat
#  - free text / ids / duplicates of other columns / >80% missing
DROPPED = [
    "totalRent", "baseRentRange", "serviceCharge", "heatingCosts",
    "scoutId", "street", "streetPlain", "houseNumber", "description", "facilities",
    "geo_bln", "regio2", "firingTypes", "livingSpaceRange", "noRoomsRange",
    "yearConstructedRange", "telekomTvOffer", "telekomHybridUploadSpeed",
    "electricityBasePrice", "electricityKwhPrice",
]

NUMERIC_RAW = [
    "livingSpace", "noRooms", "yearConstructed", "floor", "numberOfFloors",
    "picturecount", "pricetrend", "thermalChar", "noParkSpaces",
    "telekomUploadSpeed", "lastRefurbish",
]
BOOL_RAW = ["newlyConst", "balcony", "hasKitchen", "cellar", "lift", "garden"]
CAT_LOW_RAW = [
    "regio1", "heatingType", "condition", "interiorQual", "petsAllowed",
    "typeOfFlat", "energyEfficiencyClass",
]
CAT_HIGH_RAW = ["geo_krs", "regio3", "geo_plz"]   # district, neighbourhood, postcode
DATE_RAW = ["date"]

RAW_FEATURES = NUMERIC_RAW + BOOL_RAW + CAT_LOW_RAW + CAT_HIGH_RAW + DATE_RAW
USECOLS = RAW_FEATURES + [TARGET]

# Listing snapshots in the dataset, as months since Sep 2018
PERIOD_MAP = {"Sep18": 0, "May19": 8, "Oct19": 13, "Feb20": 17}
