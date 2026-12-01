"""Paths shared by the GUI, command line, and saved-data viewer."""

from pathlib import Path
from typing import NamedTuple

PACKAGE_DIR = Path(__file__).resolve().parent
COLLECTION_DIR = PACKAGE_DIR.parent
PROJECT_DIR = COLLECTION_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"
RESULTS_DIR = PROJECT_DIR / "evaluations"
SETTINGS_FILE = COLLECTION_DIR / "config" / "field_settings.json"
SCENARIOS_DIR = COLLECTION_DIR / "scenarios"
DEFAULT_SCHEDULE = SCENARIOS_DIR / "scenarios_from_S02_one_per_zone.csv"
MINIMAL_SCHEDULE = SCENARIOS_DIR / "scenarios_minimal_120.csv"
BLIND_SCHEDULE = SCENARIOS_DIR / "blind_routes_160.csv"
DEMO_SCHEDULE = PROJECT_DIR / "demo_scenarios" / "demo_scenarios.csv"
DEMO_OUTPUT = PROJECT_DIR / "demo_data"
ENTRY_EXIT_SCHEDULE = SCENARIOS_DIR / "demo_entry_exit.csv"


class DemoRoute(NamedTuple):
    label: str
    points: int
    schedule: Path
    campaign: str


DEMO_ROUTES = {
    f"DEMO_{i}": DemoRoute(f"DEMO_{i}", 20, DEMO_SCHEDULE, "DEMO") for i in range(1, 6)
}
DEMO_ROUTES.update({
    "DEMO_6": DemoRoute("DEMO_6 · 입장", 10, ENTRY_EXIT_SCHEDULE, "DEMO_ENTRY_EXIT"),
    "DEMO_7": DemoRoute("DEMO_7 · 퇴장", 10, ENTRY_EXIT_SCHEDULE, "DEMO_ENTRY_EXIT"),
})
DEMO_BLOCKS = tuple(DEMO_ROUTES)
