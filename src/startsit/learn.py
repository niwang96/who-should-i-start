"""The learned pick: a small model trained on past results that tries to beat the expert projection.

Each player gets a few numbers as of the question (`evidence.player_features`): the expert
consensus projection in the question's scoring (the baseline), the expert rank, expected
points from recent usage, the team's implied points from the betting lines, and whether he's
listed questionable or doubtful. The model is a logistic regression on the differences between
the two players (no intercept, so who's listed first doesn't matter): the chance the first
outscores the second.

It's trained on past matchups (`startsit.history`: five past seasons plus this season's finished
weeks, neighbors in the expert ranks as of Sunday morning) and checked walk-forward: every week
is predicted by a model trained only on earlier weeks. It becomes the pick the AI starts from
(`promoted`) only when it has beaten the expert projection where the two disagree, by a clear
margin, and isn't behind this season (`decide_promotion`); it goes back to shadow mode when it
falls behind. In shadow mode its pick is still stored with every answer and scored, but the AI
never sees it.

Pure Python (no numpy), so the web app can use a model without the ingest dependencies.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from startsit.db import Database, ModelRow

FEATURES = ("projection", "rank", "usage", "implied", "questionable", "doubtful")
# Features compared only between players at the same position (ranks are per position).
SAME_POSITION_ONLY = {"rank"}
L2 = 1.0  # ridge penalty on the standardized weights
NEWTON_STEPS = 25

# Promotion (all on walk-forward predictions, where the learned pick and the projection disagree):
MIN_DISAGREEMENTS = 30  # fewer decided disagreements: not enough evidence to switch
PROMOTE_P = 0.05  # one-sided sign test: the learned pick wins its disagreements more than by chance
# Confidence when the learned pick is in charge: the model's own chance that its pick outscores the
# other (calibrated by the fit, unlike the AI's rating).
HIGH_PROBABILITY = 0.75
MEDIUM_PROBABILITY = 0.60

Features = Mapping[str, float | None]


def pair_vector(a: Features, b: Features, same_position: bool) -> list[float]:
    """Feature differences, first player minus second; a value either player lacks counts as 0."""
    out = []
    for name in FEATURES:
        x, y = a.get(name), b.get(name)
        if x is None or y is None or (name in SAME_POSITION_ONLY and not same_position):
            out.append(0.0)
        else:
            out.append(float(x) - float(y))
    return out


def can_play(features: Features) -> bool:
    """Whether the player has a projection: zero means out, on bye, inactive or unranked (code rules)."""
    return (features.get("projection") or 0.0) > 0


@dataclass(frozen=True)
class Model:
    weights: tuple[float, ...]  # per feature, on standardized values
    scales: tuple[float, ...]  # each feature difference's standard deviation in training
    trained_on: int  # matchups
    trained_through: str = ""  # e.g. "2026 week 13"
    promoted: bool = False
    record: str = ""  # the walk-forward evidence, for the packet and the report

    def probability(self, x: Sequence[float]) -> float:
        """The chance the first player outscores the second, for a `pair_vector`."""
        z = sum(w * v / s for w, v, s in zip(self.weights, x, self.scales, strict=True))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> Model:
        data = json.loads(text)
        data["weights"], data["scales"] = tuple(data["weights"]), tuple(data["scales"])
        return cls(**data)


@dataclass(frozen=True)
class Prediction:
    pick: str
    probability: float  # that the pick outscores the other player


def predict(model: Model, players: Sequence[tuple[str, str, Features]]) -> Prediction | None:
    """The learned pick between two (player_id, position, features); None for any other number.

    A player who can't play (zero projection) never beats one who can, whatever his usage.
    """
    if len(players) != 2:
        return None
    (a, pos_a, fa), (b, pos_b, fb) = players
    if can_play(fa) != can_play(fb):
        return Prediction(a, 1.0) if can_play(fa) else Prediction(b, 1.0)
    p = model.probability(pair_vector(fa, fb, pos_a == pos_b))
    return Prediction(a, p) if p >= 0.5 else Prediction(b, 1.0 - p)


def confidence(probability: float) -> str:
    return "high" if probability >= HIGH_PROBABILITY else "medium" if probability >= MEDIUM_PROBABILITY else "low"


# --- fitting -----------------------------------------------------------------------------


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """x with a x = b (Gaussian elimination with partial pivoting; a is small and well conditioned)."""
    n = len(b)
    m = [[*row, b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col and m[col][col]:
                f = m[r][col] / m[col][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [m[i][n] / m[i][i] if m[i][i] else 0.0 for i in range(n)]


def fit(rows: Sequence[tuple[Sequence[float], int]], l2: float = L2) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Logistic regression without an intercept, on standardized features with a ridge penalty.

    `rows` are (pair_vector, 1 if the first player outscored the second else 0). Returns
    (weights, scales). Newton's method: a handful of features, so each step is tiny.
    """
    k = len(FEATURES)
    n = len(rows)
    scales = tuple(math.sqrt(sum(x[j] ** 2 for x, _ in rows) / n) or 1.0 if n else 1.0 for j in range(k))
    xs = [[x[j] / scales[j] for j in range(k)] for x, _ in rows]
    ys = [y for _, y in rows]
    w = [0.0] * k
    for _ in range(NEWTON_STEPS):
        grad = [l2 * wj for wj in w]
        hess = [[l2 if i == j else 0.0 for j in range(k)] for i in range(k)]
        for x, y in zip(xs, ys, strict=True):
            z = sum(wj * xj for wj, xj in zip(w, x, strict=True))
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            r, c = p - y, p * (1 - p)
            for i in range(k):
                grad[i] += r * x[i]
                for j in range(i, k):
                    hess[i][j] += c * x[i] * x[j]
        for i in range(k):
            for j in range(i):
                hess[i][j] = hess[j][i]
        step = _solve(hess, grad)
        w = [wj - sj for wj, sj in zip(w, step, strict=True)]
        if max(abs(s) for s in step) < 1e-8:
            break
    return tuple(w), scales


# --- training rows, walk-forward checks and promotion ------------------------------------


@dataclass(frozen=True)
class Matchup:
    """One past matchup (`TrainingRow` in the database): two players' features and what happened."""

    season: int
    week: int
    scoring: str
    player_a: str
    player_b: str
    features_a: dict[str, float | None]
    features_b: dict[str, float | None]
    same_position: bool
    points_a: float
    points_b: float
    baseline_pick: str  # the expert projection's pick (first listed on a tie)
    consensus_pick: str | None  # the better expert rank (same position), else None

    @property
    def vector(self) -> list[float]:
        return pair_vector(self.features_a, self.features_b, self.same_position)

    @property
    def outcome(self) -> int | None:
        """1 if the first player outscored the second, 0 if the second did, None on a tie."""
        return None if self.points_a == self.points_b else int(self.points_a > self.points_b)

    @property
    def winner(self) -> str | None:
        o = self.outcome
        return None if o is None else self.player_a if o else self.player_b

    @property
    def trainable(self) -> bool:
        """Decided, and both players could play: a real dilemma, not "start the one who isn't out"."""
        return self.outcome is not None and can_play(self.features_a) and can_play(self.features_b)


def train(matchups: Iterable[Matchup]) -> Model:
    rows = [(m.vector, int(m.outcome or 0)) for m in matchups if m.trainable]
    weights, scales = fit(rows)
    return Model(weights, scales, len(rows))


def learned_pick(model: Model, m: Matchup) -> str:
    x = m.vector
    if can_play(m.features_a) != can_play(m.features_b):
        return m.player_a if can_play(m.features_a) else m.player_b
    return m.player_a if model.probability(x) >= 0.5 else m.player_b


@dataclass
class Tally:
    """Walk-forward results: hits per pick on decided matchups, and the disagreements with the projection."""

    matchups: int = 0
    learned: int = 0
    baseline: int = 0
    consensus: int = 0
    consensus_matchups: int = 0  # decided matchups where the consensus had a pick
    wins: int = 0  # learned right, projection wrong
    losses: int = 0  # projection right, learned wrong

    def add(self, m: Matchup, pick: str) -> None:
        winner = m.winner
        if winner is None:
            return
        self.matchups += 1
        self.learned += pick == winner
        self.baseline += m.baseline_pick == winner
        if m.consensus_pick is not None:
            self.consensus_matchups += 1
            self.consensus += m.consensus_pick == winner
        if pick != m.baseline_pick:
            self.wins += pick == winner
            self.losses += m.baseline_pick == winner

    @property
    def p_value(self) -> float:
        """One-sided sign test: the chance of at least this many wins in the disagreements by luck."""
        n = self.wins + self.losses
        if n == 0:
            return 1.0
        return sum(math.comb(n, i) for i in range(self.wins, n + 1)) / 2**n

    def text(self) -> str:
        def pct(hits: int, n: int) -> str:
            return f"{hits}/{n} ({hits / n:.0%})" if n else "-"

        return (
            f"learned {pct(self.learned, self.matchups)}, expert projection {pct(self.baseline, self.matchups)}, "
            f"expert rank {pct(self.consensus, self.consensus_matchups)}; where the learned pick and the projection "
            f"disagree, the learned pick won {self.wins} and lost {self.losses}"
        )


@dataclass
class WalkForward:
    """Every matchup from `first_season` on, predicted by a model trained only on earlier ones."""

    overall: Tally = field(default_factory=Tally)
    by_season: dict[int, Tally] = field(default_factory=dict)
    picks: list[tuple[Matchup, str]] = field(default_factory=list)


def walk_forward(matchups: Sequence[Matchup], first_season: int, current_season: int) -> WalkForward:
    """Past seasons are predicted a whole season at a time (trained on the seasons before); the
    current season a week at a time (trained on everything before that week)."""
    result = WalkForward()
    seasons = sorted({m.season for m in matchups if m.season >= first_season})
    for season in seasons:
        rows = [m for m in matchups if m.season == season]
        if season < current_season:
            blocks = [rows]
        else:
            blocks = [[m for m in rows if m.week == w] for w in sorted({m.week for m in rows})]
        for block in blocks:
            week = block[0].week if season == current_season else 0  # a past season: none of its weeks
            earlier = [m for m in matchups if m.season < season or (m.season == season and m.week < week)]
            if not any(m.trainable for m in earlier):
                continue
            model = train(earlier)
            tally = result.by_season.setdefault(season, Tally())
            for m in block:
                pick = learned_pick(model, m)
                result.picks.append((m, pick))
                result.overall.add(m, pick)
                tally.add(m, pick)
    return result


def decide_promotion(wf: WalkForward, current_season: int, was_promoted: bool) -> tuple[bool, str]:
    """Whether the learned pick should be the AI's starting pick, and why (for the report).

    Promote: enough disagreements, the sign test clears PROMOTE_P, and this season it isn't behind
    the projection or the expert rank. Stay promoted until it falls behind this season (more losses
    than wins, or fewer hits than the expert rank) or the walk-forward edge is no longer significant
    at twice PROMOTE_P.
    """
    t = wf.overall
    season = wf.by_season.get(current_season, Tally())
    behind = season.losses > season.wins or (
        season.consensus_matchups > 0
        and season.learned / season.matchups < season.consensus / season.consensus_matchups
    )
    decided = t.wins + t.losses
    if was_promoted:
        keep = not behind and t.p_value <= 2 * PROMOTE_P
        why = "stays in charge" if keep else "back to shadow mode: it fell behind the experts"
        return keep, why
    if decided < MIN_DISAGREEMENTS:
        return False, f"shadow mode: only {decided} decided disagreements so far (needs {MIN_DISAGREEMENTS})"
    if t.wins <= t.losses or t.p_value > PROMOTE_P:
        return False, f"shadow mode: no clear edge over the experts yet (sign test p = {t.p_value:.2f})"
    if behind:
        return False, "shadow mode: ahead overall but behind the experts this season"
    return True, f"in charge: beat the expert projection where they disagree (sign test p = {t.p_value:.3f})"


def matchup_from_row(row: Mapping[str, Any]) -> Matchup:
    feats = json.loads(row["features_json"])
    return Matchup(
        season=row["season"],
        week=row["week"],
        scoring=row["scoring"],
        player_a=row["player_a"],
        player_b=row["player_b"],
        features_a=feats["a"],
        features_b=feats["b"],
        same_position=bool(row["same_position"]),
        points_a=row["points_a"],
        points_b=row["points_b"],
        baseline_pick=row["baseline_pick"],
        consensus_pick=row["consensus_pick"],
    )


# --- the stored model ----------------------------------------------------------------------

# The first season predicted walk-forward: 2021-2022 are training data only.
WALK_FORWARD_FROM = 2023


def current_model(db: Database) -> Model | None:
    """The newest trained model, promoted or not; None before the first training."""
    row = db.latest_model()
    return Model.from_json(row["model_json"]) if row else None


def relearn(db: Database, season: int, now: datetime | None = None) -> ModelRow | None:
    """Check the model walk-forward on every training matchup, decide whether it's in charge, train
    it on all of them and store it. None without training matchups."""
    now = now or datetime.now(UTC)
    matchups = [matchup_from_row(r) for r in db.training_matchups()]
    if not any(m.trainable for m in matchups):
        return None
    wf = walk_forward(matchups, WALK_FORWARD_FROM, season)
    previous = db.latest_model()
    promoted, why = decide_promotion(wf, season, bool(previous and previous["promoted"]))
    through_week = max((m.week for m in matchups if m.season == season), default=0)
    this_season = wf.by_season.get(season)
    if this_season and this_season.matchups:
        record = f"tested on this season's past weeks: {this_season.text()}"
    else:
        record = f"tested on the seasons since {WALK_FORWARD_FROM}: {wf.overall.text()}"
    model = train(matchups)
    model = Model(
        model.weights,
        model.scales,
        model.trained_on,
        trained_through=f"{season} week {through_week}" if through_week else f"{season - 1} season",
        promoted=promoted,
        record=record,
    )
    lines = [f"learned model: {why}", f"since {WALK_FORWARD_FROM}: {wf.overall.text()}"]
    lines += [f"{s}: {t.text()}" for s, t in sorted(wf.by_season.items())]
    lines.append("weights: " + ", ".join(f"{f} {w:+.2f}" for f, w in zip(FEATURES, model.weights, strict=True)))
    stamp = now.astimezone(UTC).isoformat(timespec="seconds")
    row: ModelRow = {
        "model_id": stamp,
        "trained_at": stamp,
        "season": season,
        "through_week": through_week,
        "model_json": model.to_json(),
        "promoted": int(promoted),
        "report": "\n".join(lines),
    }
    db.upsert("models", [row])
    return row
