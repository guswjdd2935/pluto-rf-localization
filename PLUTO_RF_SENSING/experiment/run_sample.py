"""Recompute and verify CSI for the four included measured IQ bursts."""
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PRE = ROOT / "preprocessing"
sys.path[:0] = [str(PRE / name) for name in
                ("03_ofdm_assisted", "04_cfo_comparison", "05_csi_comparison")]
from recovery import load_reference, project_channel, recover_fast
from methods import Search, legacy
from cfo_methods import Context, joint_profile
from csi_estimators import estimate_csi


def main():
    with np.load(ROOT/"sample/sample_iq.npz", allow_pickle=False) as data, threadpool_limits(1):
        ref = load_reference(str(ROOT/"sample"), int(data["sample_rate"]), tuple(data["cp_lengths"]))
        for scene, count, iq, expected in zip(data["scene_id"], data["people_count"],
                                              data["raw_iq"], data["expected_csi"]):
            candidate = legacy(Search(iq, ref))
            sync = recover_fast(iq, ref, candidate.start)
            ctx = Context(iq, ref, sync["window_start"], sync["preamble_start"], project_channel)
            cfo = joint_profile(ctx)
            channel = estimate_csi(ctx.received(cfo, np.arange(14)) / ref.known)
            pooled = np.concatenate([[block.mean() for block in np.array_split(band, 128)]
                                     for band in np.split(channel, 2)])
            np.testing.assert_allclose(pooled, expected, rtol=2e-4, atol=1e-7)
            print(f"{scene}  count={count}  preamble={sync['preamble_start']}  "
                  f"CFO={cfo:+.2f} Hz  CSI={pooled.size} bins  OK")


if __name__ == "__main__":
    main()
