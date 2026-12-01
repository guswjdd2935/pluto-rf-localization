"""Regression checks for the reorganized launcher and data paths."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rfcollector import cli
from rfcollector.gui import App
from rfcollector.paths import (
    BLIND_SCHEDULE,
    COLLECTION_DIR,
    DATASET_DIR,
    DEFAULT_SCHEDULE,
    MINIMAL_SCHEDULE,
    SETTINGS_FILE,
)


class EntrypointTests(unittest.TestCase):
    def test_collection_uses_original_dataset_and_relocated_assets(self):
        with patch("tkinter.Tk", return_value=Mock()), patch(
            "rfcollector.gui.App"
        ) as app:
            self.assertEqual(cli.main([]), 0)
        args = app.call_args.args[1]
        self.assertEqual(args.output, COLLECTION_DIR.parent / "dataset")
        self.assertEqual(args.settings, SETTINGS_FILE)
        self.assertEqual(args.schedule, DEFAULT_SCHEDULE)
        for asset in (
            SETTINGS_FILE,
            DEFAULT_SCHEDULE,
            MINIMAL_SCHEDULE,
            BLIND_SCHEDULE,
        ):
            self.assertTrue(asset.is_file(), asset)

    def test_simulation_flag_is_forwarded_to_gui(self):
        with patch("tkinter.Tk", return_value=Mock()), patch(
            "rfcollector.gui.App"
        ) as app:
            cli.main(["--simulate"])
        self.assertTrue(app.call_args.args[1].simulate)

    def test_blind_route_retains_people_and_route_selection(self):
        with patch("tkinter.Tk", return_value=Mock()), patch(
            "rfcollector.gui.App"
        ) as app:
            cli.main(["--blind-route", "--people", "2", "--route-index", "4"])
        args = app.call_args.args[1]
        self.assertEqual((args.block, args.people, args.route_index), ("B02", 2, 4))
        self.assertEqual(args.schedule, BLIND_SCHEDULE)

    def test_viewer_dispatch_does_not_construct_collector(self):
        with patch("rfcollector.viewer.main", return_value=0) as viewer, patch(
            "rfcollector.cli.Collector"
        ) as collector:
            self.assertEqual(cli.main(["--view-csi"]), 0)
        viewer.assert_called_once_with(["--dataset", str(DATASET_DIR)])
        collector.assert_not_called()

    def test_gui_viewer_opens_the_shared_launcher(self):
        app = Mock()
        app.output.get.return_value = str(DATASET_DIR)
        with patch("subprocess.Popen") as launch:
            App.open_csi_viewer(app)
        self.assertEqual(
            launch.call_args.args[0],
            [
                sys.executable,
                "-B",
                str(COLLECTION_DIR / "run_collection.py"),
                "--view-csi",
                "--output",
                str(DATASET_DIR),
            ],
        )
        self.assertEqual(launch.call_args.kwargs["cwd"], str(COLLECTION_DIR))
        app.message_error.assert_not_called()


if __name__ == "__main__":
    unittest.main()
