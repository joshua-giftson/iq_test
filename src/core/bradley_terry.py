# src/core/bradley_terry.py
import csv
import random
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path
from typing import Sequence





def create_initial_bt_matrices(n: int) -> tuple[list[list[float]], list[list[float]]]:
    wins = [[0.1] * n for _ in range(n)]
    matches = [[0.2] * n for _ in range(n)]
    for i in range(n):
        wins[i][i] = 0.0
        matches[i][i] = 0.0
    return wins, matches


def load_bt_state_csv(
    state_file: Path,
    items: Sequence[str],
) -> tuple[list[list[float]], list[list[float]], int, int, list[str]]:
    """Returns (wins, matches, comparisons, stable_streak, previous_ranking)."""
    n = len(items)
    wins, matches = create_initial_bt_matrices(n)
    comparisons = 0
    stable_streak = 0
    previous_ranking = list(items)

    if not state_file.exists():
        return wins, matches, comparisons, stable_streak, previous_ranking

    with open(state_file, mode="r", newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f))

    if not reader:
        return wins, matches, comparisons, stable_streak, previous_ranking

    saved_items = reader[0][1:]
    saved_item_to_idx = {item: i for i, item in enumerate(saved_items)}

    wins_raw: list[list[float]] = []
    matches_raw: list[list[float]] = []
    mode: str | None = None

    for row in reader:
        if not row:
            continue
        if row[0] == "COMPARISONS":
            comparisons = int(row[1])
            continue
        if row[0] == "STABLE_STREAK":
            stable_streak = int(row[1])
            continue
        if row[0] == "PREVIOUS_RANKING":
            previous_ranking = row[1:]
            continue
        if row[0] == "WINS_MATRIX":
            mode = "wins"
            continue
        if row[0] == "MATCHES_MATRIX":
            mode = "matches"
            continue

        if mode == "wins":
            wins_raw.append([float(x) for x in row])
        elif mode == "matches":
            matches_raw.append([float(x) for x in row])

    if wins_raw and matches_raw:
        for i, item_i in enumerate(items):
            if item_i in saved_item_to_idx:
                old_i = saved_item_to_idx[item_i]
                for j, item_j in enumerate(items):
                    if item_j in saved_item_to_idx:
                        old_j = saved_item_to_idx[item_j]
                        wins[i][j] = wins_raw[old_i][old_j]
                        matches[i][j] = matches_raw[old_i][old_j]

    return wins, matches, comparisons, stable_streak, previous_ranking


def rank_items_by_scores(items: Sequence[str], scores: Sequence[float]) -> list[str]:
    return [items[i] for i in sorted(range(len(items)), key=lambda x: scores[x], reverse=True)]


def calculate_spearman_rho(ranking_old: Sequence[str], ranking_new: Sequence[str]) -> float:
    if not ranking_old or not ranking_new or len(ranking_old) != len(ranking_new):
        return 0.0
    pos_new = {item: i for i, item in enumerate(ranking_new)}
    x = np.arange(len(ranking_old))
    y = np.array([pos_new[item] for item in ranking_old])
    rho, _ = spearmanr(x, y)
    return 0.0 if np.isnan(rho) else float(rho)

def compute_bt_scores(
    wins: Sequence[Sequence[float]],
    matches: Sequence[Sequence[float]],
    iterations: int = 40,
) -> list[float]:
    """Runs iterative MM/MLE updates for Bradley-Terry scores (p)."""
    n = len(matches)
    if n == 0:
        return []

    p = [1.0] * n
    total_matches = sum(sum(row) for row in matches)
    if total_matches == 0:
        return p

    for _ in range(iterations):
        new_p = [0.0] * n
        for i in range(n):
            total_wins_i = sum(wins[i])
            denominator = 0.0
            for j in range(n):
                if i != j and matches[i][j] > 0:
                    denominator += matches[i][j] / max(p[i] + p[j], 1e-9)
            new_p[i] = (total_wins_i / denominator) if denominator > 0 else p[i]

        norm = sum(new_p)
        if norm > 0:
            p = [max(val / norm, 1e-6) for val in new_p]

    return p


def record_pairwise_outcome(
    matches,
    wins,
    idx1: int,
    idx2: int,
    item1_wins: bool,
):
    new_matches = np.array(matches, copy=True)
    new_wins = np.array(wins, copy=True)

    new_matches[idx1, idx2] += 1
    new_matches[idx2, idx1] += 1
    if item1_wins:
        new_wins[idx1, idx2] += 1
    else:
        new_wins[idx2, idx1] += 1

    # Return lists if your state serializer/JSON expects lists, or arrays if NumPy is used everywhere
    return new_matches.tolist(), new_wins.tolist()


def evaluate_convergence(
    items: Sequence[str],
    scores: Sequence[float],
    matches: np.ndarray,
    previous_ranking: Sequence[str] | None,
    comparisons: int,
    stable_streak: int,
    min_matches_required: int = 8,
    rho_threshold: float = 0.88,
    streak_required: int = 3,
    max_per_item: int = 15,
) -> tuple[bool, str | None, int, list[str], float]:
    """Returns (should_stop, reason, new_streak, current_ranking, rho)."""
    n = len(items)
    current_ranking = rank_items_by_scores(items, scores)
    baseline = previous_ranking if previous_ranking else current_ranking
    rho = calculate_spearman_rho(baseline, current_ranking)

    min_matches = int(min(np.sum(matches, axis=1))) if n > 0 else 0
    max_comparison_limit = n * max_per_item

    hit_cap = comparisons >= max_comparison_limit
    is_stable = min_matches >= min_matches_required and rho >= rho_threshold

    if is_stable or hit_cap:
        new_streak = stable_streak + 1
        if new_streak >= streak_required or hit_cap:
            reason = (
                "Maximum comparison limit reached."
                if hit_cap
                else "Rankings have thoroughly stabilized!"
            )
            return True, reason, new_streak, current_ranking, rho
        return False, None, new_streak, current_ranking, rho

    return False, None, 0, current_ranking, rho

def select_uncertainty_pair(
    items: Sequence[str],
    scores: Sequence[float],
    match_counts: Sequence[int],
    window: int = 2,
    rng: random.Random | None = None,
) -> tuple[str, str] | None:
    """Selects a pair prioritizing under-sampled items and nearby Bradley-Terry ranks."""
    n = len(items)
    if n < 2:
        return None

    rand = rng if rng is not None else random
    score_map = {items[i]: scores[i] for i in range(n)}
    count_map = {items[i]: match_counts[i] for i in range(n)}

    sorted_items = sorted(items, key=lambda item: score_map[item], reverse=True)
    weights = [1.0 / (count_map[item] + 1.0) for item in sorted_items]
    total_weight = sum(weights)

    if total_weight <= 0:
        probabilities = [1.0 / n] * n
    else:
        probabilities = [w / total_weight for w in weights]

    item1 = rand.choices(sorted_items, weights=probabilities, k=1)[0]
    idx1 = sorted_items.index(item1)

    low_bound = max(0, idx1 - window)
    high_bound = min(n - 1, idx1 + window)
    neighbors = [
        sorted_items[i]
        for i in range(low_bound, high_bound + 1)
        if sorted_items[i] != item1
    ]
    if not neighbors:
        neighbors = [item for item in sorted_items if item != item1]

    item2 = rand.choice(neighbors)
    return item1, item2