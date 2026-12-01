from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch

from model.tiny_cnn import BurstCSIModel, encode_csi

GATE_ZONE = 3


@lru_cache(maxsize=4)
def zone_sets(count):
    return np.array(list(combinations(range(9), count)), dtype=int)


@lru_cache(maxsize=4)
def distance_table(count, coordinates):
    """GUI decoder's mean matched distance between each pair of occupied zone sets."""
    states = zone_sets(count)
    masks = np.zeros((len(states), 9), dtype=bool)
    masks[np.arange(len(states))[:, None], states] = True
    xy = np.asarray(coordinates)[states]
    costs = np.full((len(states), len(states)), np.inf)
    for order in permutations(range(count)):
        dx = xy[:, None, :, :] - xy[:, list(order), :][None, :, :, :]
        costs = np.minimum(costs, np.linalg.norm(dx, axis=-1).mean(axis=-1))
    return masks, costs


def smooth_zone_probabilities(observed, previous):
    """GUIv2 MotionFilter's location update with its original default weights."""
    prior = np.asarray(previous, dtype=float).reshape(3, 3)
    kernel = np.array([[.10, .35, .10], [.35, 1., .35], [.10, .35, .10]])
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(prior, 1), (3, 3))
    adjacent = (windows * (kernel / kernel.sum())).sum(axis=(-2, -1))
    expected = (.40 * prior + .60 * adjacent).ravel()
    return .60 * observed * (.65 + .35 * expected) + .40 * expected


@lru_cache(maxsize=64)
def transition_table(old_count, count, one_step, gate=True):
    """Feasible person assignments and their travel distances for the selected rules."""
    old, new = zone_sets(old_count), zone_sets(count)
    distance = np.full((len(old), len(new)), np.inf)
    assignment = np.full(distance.shape, -1, dtype=int)
    patterns = []
    for order in permutations(range(max(old_count, count)), count):
        links = tuple(i if i < old_count else -1 for i in order)
        allowed = np.ones(distance.shape, dtype=bool)
        movement = np.zeros(distance.shape)
        for i in range(old_count):
            if gate and i not in links:
                allowed &= old[:, i, None] == GATE_ZONE - 1
        for j, i in enumerate(links):
            if i < 0:
                if gate:
                    allowed &= new[None, :, j] == GATE_ZONE - 1
                continue
            dr = np.abs(old[:, i, None] // 3 - new[None, :, j] // 3)
            dc = np.abs(old[:, i, None] % 3 - new[None, :, j] % 3)
            if one_step:
                allowed &= dr + dc <= 1
            movement += np.hypot(dr, dc)
        better = allowed & (movement < distance)
        distance[better] = movement[better]
        assignment[better] = len(patterns)
        patterns.append(links)
    return distance, assignment, patterns


def location_risk(count, probabilities, coordinates):
    """Expected matched-distance loss of each candidate set under this CSI observation."""
    if not count:
        return np.zeros(1)
    masks, costs = distance_table(count, coordinates)
    prob = np.clip(probabilities.astype(float), 1e-5, 1-1e-5)
    scores = (masks * np.log(prob / (1-prob))).sum(axis=1) / .5
    weights = np.exp(scores - scores.max())
    return (costs * (weights / weights.sum())).sum(axis=1)


class KalmanLocations:
    """Independent x/y constant-velocity filters, one per associated detection."""
    def __init__(self):
        dt = 2.0
        cell = 2.5 / 3
        self.F = np.array([[1., dt], [0., 1.]])
        acceleration = np.array([dt**2 / 2, dt])
        self.Q = np.outer(acceleration, acceleration) * (cell / dt**2)**2
        self.R = (cell / 2)**2
        self.initial_cov = np.diag([self.R, (cell / dt)**2])
        self.tracks = []

    def update(self, measurements):
        predicted = [(self.F @ mean, self.F @ cov @ self.F.T + self.Q)
                     for mean, cov in self.tracks]
        n, m = len(predicted), len(measurements)
        def innovation_cost(order):
            return sum(np.sum((measurements[j] - predicted[i][0][0])**2)
                       for j, i in enumerate(order) if i < n)
        links = min(permutations(range(max(m, n)), m), key=innovation_cost)
        self.tracks = []
        for z, i in zip(measurements, links):
            if i >= n:
                self.tracks.append((np.stack((z, np.zeros(2))), self.initial_cov))
                continue
            mean, cov = predicted[i]
            gain = cov[:, 0] / (cov[0, 0] + self.R)
            mean = mean + gain[:, None] * (z - mean[0])
            self.tracks.append((mean, cov - np.outer(gain, cov[0])))
        return np.array([mean[0] for mean, _ in self.tracks])

    def location_loss(self, raw_risk, count, coordinates):
        sets_xy = np.asarray(coordinates)[zone_sets(count)]
        had_tracks = bool(self.tracks)
        filtered = self.update(sets_xy[np.argmin(raw_risk)])
        if not had_tracks or not count:
            return raw_risk
        return np.minimum.reduce([
            np.linalg.norm(sets_xy - filtered[list(order)], axis=2).mean(axis=1)
            for order in permutations(range(count))
        ])


def solve_block(layers, start_count, start_state, coordinates, backtrack_to_exit, gate=True):
    """Minimize cumulative CSI risk on admissible paths, breaking ties by travel distance."""
    loss = np.full(len(zone_sets(start_count)), np.inf)
    travel = loss.copy()
    loss[start_state] = travel[start_state] = 0.
    parents = []
    old_count = start_count
    for count, risk, one_step, inferred in layers:
        moves, assignment, patterns = transition_table(old_count, count, one_step or backtrack_to_exit, gate)
        candidates = np.where(np.isfinite(moves), loss[:, None], np.inf)
        best = candidates.min(axis=0)
        lengths = np.where(candidates == best, travel[:, None] + moves, np.inf)
        parent = lengths.argmin(axis=0)
        travel = lengths[parent, np.arange(len(parent))]
        loss = best + risk
        parents.append((parent, assignment, patterns))
        old_count = count

    state = int(np.lexsort((travel, loss))[0])
    if not np.isfinite(loss[state]):
        raise ValueError("Z3 입·퇴장 제약에 맞는 경로가 없습니다.")
    final_state = state
    path = []
    for (count, _, _, inferred), (parent, assignment, patterns) in zip(reversed(layers), reversed(parents)):
        prior = parent[state]
        indices = zone_sets(count)[state]
        path.append(dict(zones=(indices + 1).tolist(), xy=[coordinates[i] for i in indices],
                         links=patterns[assignment[prior, state]], inferred=inferred))
        state = prior
    return final_state, list(reversed(path))


class TinyCNN:
    def __init__(self):
        path = Path(__file__).resolve().parent / "model" / "burst_count_occupancy.pt"
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        if bundle["model_name"] != "single_burst_csi_count_zone":
            raise ValueError("Tiny CNN 가중치를 확인하세요.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(2)
        self.net = BurstCSIModel().to(self.device).eval()
        self.net.load_state_dict(bundle["state_dict"], strict=True)
        self.mean, self.std = bundle["log_mean"], bundle["log_std"]
        self.coordinates = tuple(map(tuple, bundle["zone_coordinates_m"]))

    @torch.inference_mode()
    def predict(self, csi, fixed_count=None):
        inputs = encode_csi(csi, self.mean, self.std)
        counts, zones = [], []
        for batch in torch.from_numpy(inputs[:, None]).to(self.device).split(32):
            count_logits, zone_logits = self.net(batch)
            counts.append(count_logits.softmax(1).cpu().numpy())
            zones.append(zone_logits.sigmoid().cpu().numpy())
        auto = int(np.concatenate(counts).mean(axis=0).argmax())
        probabilities = np.concatenate(zones).mean(axis=0)
        return self.decode(auto, probabilities, fixed_count)

    def decode(self, auto, probabilities, fixed_count=None, *, correction="off", previous=None, gate=True):
        count = auto if fixed_count is None else fixed_count
        if previous is not None:
            observations = previous.get("observations", [])
            if not observations and previous.get("count", 0):
                observations = [(previous.get("auto", previous["count"]), previous["probabilities"],
                                 previous["count"], "off")]
            observations = [*observations, (auto, probabilities, count, correction)]
            frames = self.decode_route(observations, gate=gate)
            return dict(frames[-1], observations=observations, revised_frames=frames)
        indices = zone_sets(count)[np.argmin(location_risk(count, probabilities, self.coordinates))]
        return dict(auto=auto, count=count, probabilities=probabilities, zones=(indices + 1).tolist(),
                    xy=[self.coordinates[i] for i in indices])

    def decode_route(self, observations, *, gate=True, backtrack=None, coordinates=None):
        """Decode only the observed prefix. A departure reopens the path back to the last empty room."""
        coordinates = self.coordinates if coordinates is None else coordinates
        if backtrack is None:
            backtrack = gate
        counts = [obs[2] for obs in observations]
        last_exit = -1
        if backtrack:
            last_exit = max((i for i in range(1, len(counts)) if counts[i] < counts[i-1]), default=-1)
        frames, layers = [], []
        last_count = start_count = state = 0
        kalman = None
        for i, (auto, raw, count, mode) in enumerate(observations):
            prob = raw
            if count and mode == "neighbors" and count == last_count:
                prob = smooth_zone_probabilities(raw, frames[-1]["probabilities"])
            frames.append(dict(auto=auto, count=count, probabilities=prob, steps=[],
                               gate_xy=coordinates[GATE_ZONE - 1] if gate else None,
                               entries=max(0, count-last_count), exits=max(0, last_count-count)))
            # Unique occupancy per zone: multiple crossings need separate, unobserved states.
            delta = 1 if count > last_count else -1
            if gate or backtrack:
                for intermediate in range(last_count + delta, count, delta):
                    layers.append((intermediate, 0., mode == "one_step", True))
            risk = location_risk(count, prob, coordinates)
            if mode == "kalman":
                if kalman is None:
                    kalman = KalmanLocations()
                risk = kalman.location_loss(risk, count, coordinates)
            else:
                kalman = None
            layers.append((count, risk, mode == "one_step", False))
            if i >= last_exit or count == 0:
                state, path = solve_block(layers, start_count, state, coordinates, i <= last_exit, gate)
                frame_index = i + 1 - sum(not step["inferred"] for step in path)
                for step in path:
                    frame = frames[frame_index]
                    frame["steps"].append(step)
                    if not step["inferred"]:
                        frame.update(zones=step["zones"], xy=step["xy"], links=step["links"])
                        frame_index += 1
                start_count = count
                layers.clear()
            last_count = count
        return frames
