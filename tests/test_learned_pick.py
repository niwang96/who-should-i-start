"""The learned model's pick in packets, AI answers, fallbacks and the evaluation (`startsit.learn`)."""

import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from test_decide import answer, budgeted, make_packet
from test_evaluate import rec, week7
from test_evidence import game, seeded  # noqa: F401 (fixture)

from startsit import evaluate
from startsit.decide import (
    MODEL_FALLBACK_PICK,
    SYSTEM_PROMPT,
    baseline_decision,
    build_prompt,
    cap_confidence,
    decide,
    record_recommendation,
    validate,
)
from startsit.evidence import EvidencePacket, Learned, build_packet
from startsit.learn import FEATURES, Model
from startsit.llm import FakeProvider

AS_OF = datetime(2026, 10, 24, tzinfo=UTC)


def model(promoted=True, projection_weight=-1.0):
    """Favors the lower projection: the opposite of the experts, so its pick is easy to spot."""
    return Model((projection_weight, *(0.0,) * (len(FEATURES) - 1)), (1.0,) * len(FEATURES), 500, promoted=promoted)


def led(packet: EvidencePacket, pick="SMITH", probability=0.8) -> EvidencePacket:
    return replace(packet, learned=Learned(pick, probability, True, 500))


def test_packets_carry_the_model_inputs_and_its_pick(seeded):  # noqa: F811
    packet = build_packet(seeded, ["SMITH", "NACUA"], "half", 2026, 7, as_of=AS_OF, model=model())
    smith = packet.players[0]
    assert smith.features["projection"] == 13.1 and smith.features["rank"] == -16.2
    assert smith.features["questionable"] == 0.0 and smith.features["usage"] is not None
    assert packet.learned is not None and packet.learned.pick == "SMITH" and packet.learned.confidence == "high"
    assert packet.model_in_charge and packet.start_pick == "SMITH" and not packet.start_open
    assert "Baseline pick from our learned model" in packet.verdict()
    assert "Smith, a 100% chance to outscore Puka Nacua" in packet.verdict()
    assert EvidencePacket.from_json(packet.to_json()) == packet


def test_in_shadow_mode_the_packet_text_is_unchanged(seeded):  # noqa: F811
    plain = build_packet(seeded, ["SMITH", "NACUA"], "half", 2026, 7, as_of=AS_OF)
    shadow = build_packet(seeded, ["SMITH", "NACUA"], "half", 2026, 7, as_of=AS_OF, model=model(promoted=False))
    assert plain.learned is None and shadow.learned is not None and shadow.learned.pick == "SMITH"
    assert shadow.to_text() == plain.to_text() and shadow.start_pick == plain.baseline_pick == "NACUA"


def test_no_learned_pick_for_more_than_two_players(seeded):  # noqa: F811
    packet = build_packet(seeded, ["SMITH", "NACUA", "HALL"], "half", 2026, 7, as_of=AS_OF, model=model())
    assert packet.learned is None


def test_the_ai_starts_from_the_models_pick_when_it_is_in_charge():
    packet = led(make_packet())  # the experts favor Nacua (P2)
    assert "Baseline pick: P1" in build_prompt(packet) and "learned model" in SYSTEM_PROMPT
    decision, problems = validate(answer(pick="P1", confidence="high"), packet)
    assert problems == [] and decision is not None and decision.baseline_pick == "SMITH"
    # Nacua is now the pick against the baseline: it needs a definite fact (E2 is news about Smith).
    _, problems = validate(answer(pick="P2", disagreement="The experts like him [E3]."), packet)
    assert any("definite fact" in p for p in problems)


@pytest.mark.parametrize(("probability", "expected"), [(0.8, "high"), (0.65, "medium"), (0.55, "low")])
def test_confidence_follows_the_models_chance(probability, expected):
    packet = led(make_packet(), probability=probability)
    decision, _ = validate(answer(pick="P1", confidence="high"), packet)
    assert decision is not None and cap_confidence(decision, packet).confidence == expected


def test_the_fallback_is_the_models_pick(db):
    packet = led(make_packet(), probability=0.65)
    decision = decide(db, packet, None)
    assert (decision.pick, decision.source, decision.confidence) == ("SMITH", "baseline", "medium")
    assert MODEL_FALLBACK_PICK in decision.note
    reason = baseline_decision(packet, "").factors[0].text
    assert reason == (
        "Our model, trained on past results, gives DeVonta Smith a 65% chance to outscore Puka Nacua in half-PPR "
        "scoring."
    )


def test_the_record_keeps_the_experts_pick_as_the_baseline_and_logs_the_models(db):
    packet = led(make_packet())
    decision = decide(db, packet, budgeted(db, FakeProvider(responses=[answer(pick="P1", confidence="high")])))
    assert decision.source == "llm" and decision.baseline_pick == "SMITH"
    rec_id = record_recommendation(db, packet, decision, "v1")
    row = db.query("SELECT pick, baseline_pick, learned_pick FROM recommendations WHERE rec_id = ?", (rec_id,))[0]
    assert row == {"pick": "SMITH", "baseline_pick": "NACUA", "learned_pick": "SMITH"}


@pytest.fixture
def scored(db):
    db.upsert("games", [game(7, "PHI", "DAL")])
    db.upsert("player_weeks", [week7("A", "PHI", 20.0), week7("B", "DAL", 12.0)])
    players = {"A": "PHI", "B": "DAL"}
    db.upsert(
        "recommendations",
        [
            # The model was in charge and the AI took its pick over the experts' B: right.
            rec("model", players, "A", "B", learned_pick="A", decision_json=json.dumps({"baseline_pick": "A"})),
            # Shadow mode: the model's pick is scored, though the AI followed the experts.
            rec("shadow", players, "B", "B", learned_pick="A", decision_json=json.dumps({"baseline_pick": "B"})),
        ],
    )
    evaluate.score_pending(db, datetime(2026, 10, 27, tzinfo=UTC))
    return db


def test_the_learned_pick_is_scored_and_model_overrides_are_labeled(scored):
    report = evaluate.build_report(scored, 2026)
    users = report.totals["users"]
    assert str(users.learned) == "2/2 (100%)" and str(users.learned_all) == "2/2 (100%)"
    assert str(users.overrides_by_kind["model"]) == "1/1 (100%)"
    [override] = report.overrides("users")
    assert override.override_kind == "model" and override.learned_pick == "Player A" and override.learned_hit == 1
    assert "learned 2/2 (100%)" in evaluate.report_text(report)


def test_the_evaluation_cli_prints_the_models_report(tmp_path, monkeypatch, capsys):
    import sys

    from startsit.db import Database

    path = tmp_path / "s.db"
    with Database(str(path)) as db:
        db.upsert(
            "models",
            [
                dict(
                    model_id="2026-12-08T10:00:00+00:00",
                    trained_at="2026-12-08T10:00:00+00:00",
                    season=2026,
                    through_week=13,
                    model_json=model().to_json(),
                    promoted=0,
                    report="learned model: shadow mode",
                )
            ],
        )
    monkeypatch.setattr(sys, "argv", ["evaluate", "--db", str(path)])
    evaluate.main()
    assert "Learned model (trained 2026-12-08T10:00:00+00:00):\nlearned model: shadow mode" in capsys.readouterr().out
