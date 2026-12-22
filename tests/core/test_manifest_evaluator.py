"""Real-DB tests for src/core/manifest_evaluator.py."""

import json

from src.core.manifest_evaluator import ManifestEvaluator
from src.database.models import (
    ManifestModel,
    ManifestRuleModel,
    MidiCaptureSessionModel,
    MidiDeviceModel,
    MidiFileModel,
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleModel,
)


def _project(session, name="p"):
    p = ProjectModel(name=name, project_type=ProjectType.SAMPLE_PACK)
    session.add(p)
    session.commit()
    return p


def _manifest(session, project_id):
    m = ManifestModel(project_id=project_id)
    session.add(m)
    session.commit()
    return m


def _rule(session, manifest_id, tags, target=1, name="r", category="c"):
    r = ManifestRuleModel(
        manifest_id=manifest_id,
        name=name,
        category=category,
        target_count=target,
        required_tags_json=json.dumps(tags),
    )
    session.add(r)
    session.commit()
    return r


def _sample(session, project_id, name, tags):
    rec = RecordingModel(project_id=project_id, name=name + "_rec", file_path=f"/{name}.wav")
    session.add(rec)
    session.commit()
    s = SampleModel(
        recording_id=rec.id,
        name=name,
        file_path=f"/{name}.wav",
        metadata_json=json.dumps(tags) if tags is not None else None,
    )
    session.add(s)
    session.commit()
    return s


_DEV_N = [0]


def _midi(session, project_id, channel, device_tags):
    cs = MidiCaptureSessionModel(
        project_id=project_id,
        name="cs",
        status="completed",
    )
    session.add(cs)
    session.commit()
    _DEV_N[0] += 1
    dev = MidiDeviceModel(
        name=f"dev{_DEV_N[0]}_{channel}",
        metadata_json=json.dumps(device_tags)
        if device_tags is not None
        else None,
    )
    session.add(dev)
    session.commit()
    m = MidiFileModel(
        capture_session_id=cs.id,
        device_id=dev.id,
        channel=channel,
        file_data="AAAA",
    )
    session.add(m)
    session.commit()
    return m


class TestEmptyStates:
    def test_no_manifest(self, session):
        ev = ManifestEvaluator(session)
        out = ev.evaluate_project(1)
        assert out == {
            "total_progress": 0,
            "rule_results": [],
            "unassigned_assets": [],
            "error": "No manifest found for this project",
        }

    def test_manifest_no_rules(self, session):
        p = _project(session)
        _manifest(session, p.id)
        out = ManifestEvaluator(session).evaluate_project(p.id)
        assert out == {
            "total_progress": 100,
            "rule_results": [],
            "unassigned_assets": [],
            "message": "Manifest has no rules",
        }


class TestMatching:
    def test_sample_fulfills_rule(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        rule = _rule(session, m.id, {"kind": "kick"}, target=2)
        s = _sample(session, p.id, "k1", {"kind": "Kick"})  # case-insensitive
        out = ManifestEvaluator(session).evaluate_project(p.id)
        rr = out["rule_results"][0]
        assert rr["rule_id"] == rule.id
        assert rr["name"] == "r"
        assert rr["category"] == "c"
        assert rr["target_count"] == 2
        assert rr["match_count"] == 1
        assert rr["progress"] == 50
        assert rr["is_fulfilled"] is False
        assert rr["matches"] == [
            {"id": s.id, "name": "k1", "type": "sample", "tags": {"kind": "Kick"}}
        ]
        assert out["unassigned_assets"] == []
        assert out["total_progress"] == 50

    def test_fulfilled_boundary_exact(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "kick"}, target=2)
        _sample(session, p.id, "k1", {"kind": "kick"})
        _sample(session, p.id, "k2", {"kind": "kick"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        rr = out["rule_results"][0]
        assert rr["is_fulfilled"] is True
        assert rr["progress"] == 100
        assert out["total_progress"] == 100

    def test_over_match_caps_at_100(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "kick"}, target=1)
        _sample(session, p.id, "k1", {"kind": "kick"})
        _sample(session, p.id, "k2", {"kind": "kick"})
        _sample(session, p.id, "k3", {"kind": "kick"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        assert out["rule_results"][0]["match_count"] == 3
        assert out["rule_results"][0]["progress"] == 100

    def test_target_zero_gives_100(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "kick"}, target=0)
        out = ManifestEvaluator(session).evaluate_project(p.id)
        rr = out["rule_results"][0]
        assert rr["progress"] == 100
        assert rr["is_fulfilled"] is True

    def test_total_progress_is_mean_of_rules(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "kick"}, target=2, name="r1")
        _rule(session, m.id, {"kind": "snare"}, target=1, name="r2")
        _sample(session, p.id, "k1", {"kind": "kick"})
        # r1 -> 50, r2 -> 0; mean = 25
        out = ManifestEvaluator(session).evaluate_project(p.id)
        assert out["total_progress"] == 25

    def test_unassigned_assets_listed(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "kick"})
        _sample(session, p.id, "hat", {"kind": "hat"})
        midi = _midi(session, p.id, 3, {"kind": "hat"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        un = out["unassigned_assets"]
        assert {a["type"] for a in un} == {"sample", "midi"}
        assert un[0]["name"] == "hat"
        assert un[1]["name"] == "MIDI Channel 3"
        assert un[1]["id"] == midi.id
        assert un[1]["tags"] == {"kind": "hat"}

    def test_midi_matches_via_session_tags(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "melody"})
        midi = _midi(session, p.id, 0, {"kind": "melody"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        rr = out["rule_results"][0]
        assert rr["match_count"] == 1
        assert rr["matches"][0] == {
            "id": midi.id,
            "name": "MIDI Channel 0",
            "type": "midi",
            "tags": {"kind": "melody"},
        }
        assert out["unassigned_assets"] == []

    def test_other_projects_assets_ignored(self, session):
        p = _project(session, "p1")
        other = _project(session, "p2")
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "kick"})
        _sample(session, other.id, "k_other", {"kind": "kick"})
        _midi(session, other.id, 1, {"kind": "kick"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        assert out["rule_results"][0]["match_count"] == 0
        assert out["unassigned_assets"] == []


class TestMatchesTags:
    def test_empty_required_never_matches(self, session):
        ev = ManifestEvaluator(session)
        assert ev._matches_tags({"a": 1}, {}) is False
        assert ev._matches_tags({"a": 1}, None) is False

    def test_missing_key(self, session):
        ev = ManifestEvaluator(session)
        assert ev._matches_tags({"a": 1}, {"b": 1}) is False

    def test_case_insensitive_strings(self, session):
        ev = ManifestEvaluator(session)
        assert ev._matches_tags({"k": "KICK"}, {"k": "kick"}) is True

    def test_non_string_exact_match(self, session):
        ev = ManifestEvaluator(session)
        assert ev._matches_tags({"n": 60}, {"n": 60}) is True
        assert ev._matches_tags({"n": 60}, {"n": 61}) is False

    def test_string_vs_nonstring_uses_exact(self, session):
        ev = ManifestEvaluator(session)
        assert ev._matches_tags({"k": "60"}, {"k": 60}) is False
        assert ev._matches_tags({"k": 60}, {"k": "60"}) is False

    def test_multi_key_all_must_match(self, session):
        ev = ManifestEvaluator(session)
        tags = {"a": 1, "b": "x"}
        assert ev._matches_tags(tags, {"a": 1, "b": "x"}) is True
        assert ev._matches_tags(tags, {"a": 1, "b": "y"}) is False

    def test_non_dict_required_tags_no_match(self, session):
        # required_tags_json may decode to a non-dict (e.g. '123');
        # that must not crash or match.
        ev = ManifestEvaluator(session)
        assert ev._matches_tags({"a": 1}, 123) is False
        assert ev._matches_tags({"a": 1}, ["a"]) is False


class TestCorruptTags:
    def test_invalid_required_tags_json_never_matches(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        r = ManifestRuleModel(
            manifest_id=m.id,
            name="bad",
            target_count=1,
            required_tags_json="{not json",
        )
        session.add(r)
        session.commit()
        _sample(session, p.id, "k1", {"kind": "kick"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        rr = out["rule_results"][0]
        assert rr["match_count"] == 0
        assert rr["progress"] == 0
        assert rr["is_fulfilled"] is False

    def test_numeric_required_tags_no_crash(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        r = ManifestRuleModel(
            manifest_id=m.id,
            name="num",
            target_count=1,
            required_tags_json="123",
        )
        session.add(r)
        session.commit()
        _sample(session, p.id, "k1", {"kind": "kick"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        assert out["rule_results"][0]["match_count"] == 0

    def test_progress_fraction_arithmetic(self, session):
        # int(mc/tc * 100) vs *101 differ at 2/3: 66 vs 67.
        p = _project(session)
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "kick"}, target=3)
        _sample(session, p.id, "k1", {"kind": "kick"})
        _sample(session, p.id, "k2", {"kind": "kick"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        assert out["rule_results"][0]["progress"] == 66

    def test_unassigned_dicts_exact(self, session):
        p = _project(session)
        m = _manifest(session, p.id)
        _rule(session, m.id, {"kind": "kick"})
        s = _sample(session, p.id, "hat", {"kind": "hat"})
        midi = _midi(session, p.id, 3, {"kind": "hat"})
        out = ManifestEvaluator(session).evaluate_project(p.id)
        assert out["unassigned_assets"] == [
            {
                "id": s.id,
                "name": "hat",
                "type": "sample",
                "tags": {"kind": "hat"},
            },
            {
                "id": midi.id,
                "name": "MIDI Channel 3",
                "type": "midi",
                "tags": {"kind": "hat"},
            },
        ]
