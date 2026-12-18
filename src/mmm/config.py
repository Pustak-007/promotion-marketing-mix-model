"""Paths, simulation settings and the TRUE parameters used to generate the data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
EXCEL_DIR = OUT_DIR / "excel"
DECK_DIR = OUT_DIR / "deck"

SEED = 42
START = "2023-01-02"          # Monday
N_WEEKS = 156                 # three years of weekly data
TEST_WEEKS = 26               # last 26 weeks held out to test the model out of sample
GROSS_MARGIN = 0.30           # used to turn incremental sales into incremental gross margin

CHANNELS = ["tv", "digital", "instore_promo", "price_discount"]
CHANNEL_LABELS = {
    "tv": "TV",
    "digital": "Digital (search + social)",
    "instore_promo": "In-store promotion",
    "price_discount": "Price discount (markdown)",
}

# Ground truth used by the simulation (HKD thousands per week). The model never sees these;
# they are only used to check that the fitted model recovers them.
TRUE_PARAMS = {
    #                adstock decay, Hill half-saturation K (adstocked spend), Hill shape S, max weekly effect beta
    "tv":             dict(decay=0.60, half_sat=260.0, shape=1.6, beta=380.0),
    "digital":        dict(decay=0.30, half_sat=90.0,  shape=1.2, beta=360.0),
    "instore_promo":  dict(decay=0.10, half_sat=60.0,  shape=1.0, beta=260.0),
    "price_discount": dict(decay=0.20, half_sat=160.0, shape=1.4, beta=260.0),
}
TRUE_BASE = dict(intercept=2400.0, trend_per_week=2.0, season_amp_cos=120.0, season_amp_sin=-60.0,
                 cny_lift=260.0, xmas_lift=320.0, noise_sd=45.0)

# Search space for the fitted transforms
# half_sat_mult is K as a multiple of the mean adstocked spend: K must lie inside the observed range of
# pressure, otherwise a fully saturated channel is indistinguishable from the baseline (intercept).
BOUNDS = {"decay": (0.0, 0.9), "half_sat_mult": (0.5, 3.0), "shape": (0.8, 2.5)}

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
