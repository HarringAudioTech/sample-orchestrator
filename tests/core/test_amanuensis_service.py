"""Tests for AmanuensisService — render/export services mocked, real IR + DB."""
import pytest

pytest.importorskip("amanuensis", reason="amanuensis dependency temporarily removed")

import base64
import logging
from fractions import Fraction

import pytest
from amanuensis.ir import ControlEvent, NoteEvent, Part, RationalSpan, ScoreIR
from amanuensis.ir.parts import ScoreMetadata
from amanuensis.ir.pitch import ScaleDegreePitch, TuningCatalog
from amanuensis.ir.time import TimeMap
from sqlalchemy.exc import SQLAlchemyError

from src.core.amanuensis_service import AmanuensisService
from src.database.models import (
    MidiCaptureSessionModel,
    MidiDeviceModel,
    MidiFileModel,
)

MOD = "src.core.amanuensis_service"


def _pitch():
    return ScaleDegreePitch(scale_id="c", mode_id="major", degree_index=0)


def _note(start, dur, part_id="p1", nid="n"):
    return NoteEvent(
        id=nid,
        part_id=part_id,
        span=RationalSpan(start=Fraction(start), duration=Fraction(dur)),
        realized_pitch=_pitch(),
    )


def _control(start, part_id="p1"):
    return ControlEvent(
        id="c",
        part_id=part_id,
        span=RationalSpan(start=Fraction(start), duration=Fraction(0)),
        control_kind="cc",
        value=1.0,
    )


def _score(events):
    part = Part(id="p1", name="p", events=events)
    return ScoreIR(
        metadata=ScoreMetadata(),
        time_map=TimeMap(tempo_segments=[], meter_segments=[]),
        tuning_catalog=TuningCatalog(specs={}),
        parts=[part],
    )


@pytest.fixture
def svc(session, mocker):
    s = AmanuensisService(session)
    s.render_svc = mocker.Mock()
    s.export_svc = mocker.Mock()
    s.export_svc.export_midi.return_value = (None, None, None)
    return s


class TestGenerateWrappers:
    def test_monophonic_default_engine(self, svc, mocker):
        spy = mocker.patch.object(svc, "_render_and_save", return_value={"x": 1})
        assert svc.generate_monophonic_loop(3, "lbl") == {"x": 1}
        spy.assert_called_once_with(3, "lbl", "bass")

    def test_polyphonic_default_engine(self, svc, mocker):
        spy = mocker.patch.object(svc, "_render_and_save", return_value={"x": 1})
        svc.generate_polyphonic_loop(3, "lbl", extra=1)
        spy.assert_called_once_with(3, "lbl", "kapellmeister", extra=1)

    def test_variations_labels_and_seeds(self, svc, mocker):
        spy = mocker.patch.object(
            svc, "_render_and_save", side_effect=lambda *a, **k: a
        )
        out = svc.generate_variations(1, "base", "eng", count=3, base_seed=10)
        assert [r[1] for r in out] == ["base_var1", "base_var2", "base_var3"]
        seeds = [
            c.kwargs["seed"] for c in spy.call_args_list
        ]
        assert seeds == [10, 11, 12]

    def test_variations_defaults(self, svc, mocker):
        spy = mocker.patch.object(
            svc, "_render_and_save", side_effect=lambda *a, **k: a
        )
        out = svc.generate_variations(1, "b", "e")
        assert len(out) == 4
        assert spy.call_args_list[0].kwargs["seed"] == 42


class TestBarsToBeats:
    @pytest.mark.parametrize(
        ("bars", "meter", "expected"),
        [(4, "4/4", 16), (4, "3/4", 12), (4, "6/8", 12), (2, "12/8", 12), (2, "2/2", 8)],
    )
    def test_meters(self, svc, bars, meter, expected):
        assert svc._bars_to_beats(bars, meter) == expected


class TestSnapToGrid:
    @pytest.mark.parametrize(
        ("v", "g", "expected"),
        [
            (Fraction(1, 3), Fraction(1, 4), Fraction(1, 4)),
            (Fraction(1, 8), Fraction(1, 4), Fraction(0)),
            (Fraction(1, 2), Fraction(1, 4), Fraction(1, 2)),
            (Fraction(5, 8), Fraction(1, 4), Fraction(1, 2)),
        ],
    )
    def test_snap(self, svc, v, g, expected):
        assert svc._snap_to_grid(v, g) == expected


class TestLoopFitness:
    def test_no_parts(self, svc):
        s = _score([])
        s.parts = []
        assert svc._score_loop_fitness(s, Fraction(4)) == 0.0

    def test_no_notes(self, svc):
        s = _score([])
        assert svc._score_loop_fitness(s, Fraction(4)) == 0.0

    def test_perfect_loop(self, svc):
        # 4 quarter notes over 4-beat loop: all clean, downbeat, tail filled
        s = _score([
            _note(0, 1), _note(1, 1), _note(2, 1), _note(3, 1, nid="n4")
        ])
        assert svc._score_loop_fitness(s, Fraction(4)) == pytest.approx(1.0)

    def test_dirty_no_downbeat_no_tail(self, svc):
        # single note past loop end, starts at 2 (>1/16), no tail (<3)
        s = _score([_note(4, 1)])  # starts at loop end → dirty, no downbeat, no tail
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(0.0)

    def test_partial_boundary(self, svc):
        # one clean note + one dirty, downbeat present, no tail
        s = _score([_note(0, 1), _note(1, 5, nid="n2")])
        f = svc._score_loop_fitness(s, Fraction(4))
        # 0.4*(1/2 clean) + 0.3 downbeat + 0.3 tail (note2 extends past 3/4 mark)
        assert f == pytest.approx(0.8)

    def test_zero_loop_dur_no_div_error(self, svc):
        s = _score([_note(0, 1)])
        f = svc._score_loop_fitness(s, Fraction(0))
        assert f == pytest.approx(0.4 * 0 + 0.3)  # boundary 0? start+dur=1>0


class TestQuantize:
    def test_snap_and_keep(self, svc):
        n = _note(Fraction(3, 16), Fraction(1, 4))
        out, dropped, clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), Fraction(1, 4), True
        )
        assert (dropped, clipped) == (0, 0)
        assert out.parts[0].events[0].span.start == Fraction(1, 4)

    def test_unchanged_event_same_object(self, svc):
        n = _note(Fraction(1, 4), Fraction(1, 4))
        out, _d, _c = svc._quantize_to_loop(
            _score([n]), Fraction(4), Fraction(1, 4), True
        )
        assert out.parts[0].events[0] is n

    def test_clip_strict(self, svc):
        n = _note(Fraction(3), Fraction(2))  # ends at 5 > 4
        out, dropped, clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), None, True
        )
        assert (dropped, clipped) == (0, 1)
        ev = out.parts[0].events[0]
        assert ev.span.start + ev.span.duration == Fraction(4)

    def test_clip_nonstrict_within_grid(self, svc):
        # strict=False: end 4.125 > 4 but overshoot 1/8 < grid 1/4 → clipped
        n = _note(Fraction(3), Fraction(9, 8))
        _out, dropped, clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), Fraction(1, 4), False
        )
        assert (dropped, clipped) == (0, 1)

    def test_no_clip_nonstrict_beyond_grid(self, svc):
        # strict=False: end 6 > 4, overshoot 2 >= grid → not clipped
        n = _note(Fraction(3), Fraction(3))
        _out, dropped, clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), Fraction(1, 4), False
        )
        assert (dropped, clipped) == (0, 0)

    def test_drop_zero_duration(self, svc):
        # start snaps to 4, end already at 4 → new_dur 0 → dropped
        # start 3.875 snaps to 4; strict clip pins end to 4 → zero dur
        n = _note(Fraction(31, 8), Fraction(1, 8))
        out, dropped, _clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), Fraction(1, 4), True
        )
        assert dropped == 1
        assert len(out.parts[0].events) == 0

    def test_control_event_strict_dropped(self, svc):
        c = _control(Fraction(4))  # at loop end
        out, dropped, _c = svc._quantize_to_loop(
            _score([c]), Fraction(4), None, True
        )
        assert dropped == 1
        assert len(out.parts[0].events) == 0

    def test_control_event_kept(self, svc):
        c = _control(Fraction(2))
        out, _dropped, _c = svc._quantize_to_loop(
            _score([c]), Fraction(4), None, True
        )
        assert out.parts[0].events[0] is c

    def test_control_event_nonstrict_at_boundary(self, svc):
        c = _control(Fraction(4))
        out, dropped, _c = svc._quantize_to_loop(
            _score([c]), Fraction(4), None, False
        )
        assert dropped == 0
        assert out.parts[0].events[0] is c


class TestRenderAndSave:
    def _ok_score(self):
        return _score([
            _note(0, 1), _note(1, 1), _note(2, 1), _note(3, 1, nid="n4")
        ])

    def test_happy_path(self, svc, session, tmp_path, mocker, caplog):
        svc.render_svc.render.return_value = (self._ok_score(), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        midi_dir = tmp_path / "midi"
        midi_dir.mkdir()
        (midi_dir / "lbl_s42.mid").write_bytes(b"MThd-fake")

        with caplog.at_level(logging.INFO, logger=MOD):
            out = svc._render_and_save(1, "lbl", "bass")

        assert out["filename"] == "lbl_s42.mid"
        assert out["fitness"] == 1.0
        assert out["attempts"] == 1
        assert out["tempo"] == 120.0
        assert out["key"] == "C"
        assert out["meter"] == "4/4"
        assert out["bars"] == 4
        assert out["duration_beats"] == 16

        svc.export_svc.export_midi.assert_called_once()
        kw = svc.export_svc.export_midi.call_args.kwargs
        assert kw["uniform_velocity"] == 100
        assert kw["include_tempo_track"] is False
        assert kw["strip_pitch_bends"] is False
        assert kw["inject_expression"] is False
        assert kw["apply_articulations"] is False
        assert kw["auto_program_change"] is False

        dev = session.query(MidiDeviceModel).filter_by(name="Amanuensis").one()
        assert dev.is_available is True
        cs = session.get(MidiCaptureSessionModel, out["session_id"])
        assert cs.project_id == 1
        assert cs.status == "completed"
        assert cs.name.startswith("Amanuensis Generation lbl ")
        mf = session.get(MidiFileModel, out["midi_file_id"])
        assert mf.channel == 0
        assert base64.b64decode(mf.file_data) == b"MThd-fake"

    def test_export_options_merge(self, svc, tmp_path, mocker):
        svc.render_svc.render.return_value = (self._ok_score(), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "x_s42.mid").write_bytes(b"m")
        svc._render_and_save(
            1, "x", "bass", export_options={"uniform_velocity": 64, "extra": 1}
        )
        kw = svc.export_svc.export_midi.call_args.kwargs
        assert kw["uniform_velocity"] == 64
        assert kw["extra"] == 1
        assert kw["include_tempo_track"] is False

    def test_retries_until_fitness(self, svc, tmp_path, mocker):
        bad = _score([_note(4, 1)])  # start at loop end → dropped → fitness 0
        svc.render_svc.render.side_effect = [
            (bad, None),
            (self._ok_score(), None),
        ]
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        out = svc._render_and_save(1, "l", "bass", seed=42)
        assert out["attempts"] == 2
        seeds = [c.kwargs["seed"] for c in svc.render_svc.render.call_args_list]
        assert seeds == [42, 1042]

    def test_render_kwargs(self, svc, tmp_path, mocker):
        svc.render_svc.render.return_value = (self._ok_score(), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        svc._render_and_save(
            1, "l", "bass", key="D", meter="3/4", tempo=90.0, bars=2,
            chords=[{"c": 1}], engine_options={"o": 2},
        )
        kw = svc.render_svc.render.call_args
        assert kw.args[0] == "bass"
        assert kw.kwargs["key"] == "D"
        assert kw.kwargs["meter"] == "3/4"
        assert kw.kwargs["tempo"] == 90.0
        assert kw.kwargs["duration_beats"] == 6
        assert kw.kwargs["chords"] == [{"c": 1}]
        assert kw.kwargs["engine_options"] == {"o": 2}

    def test_all_attempts_fail_raises(self, svc, mocker, caplog):
        svc.render_svc.render.side_effect = RuntimeError("eng dead")
        with caplog.at_level(logging.ERROR, logger=MOD):
            with pytest.raises(RuntimeError, match="eng dead"):
                svc._render_and_save(1, "l", "bass", max_tweak_passes=2)
        msgs = [r.getMessage() for r in caplog.records]
        assert msgs == [
            "Error during Amanuensis rendering attempt 0: eng dead",
            "Error during Amanuensis rendering attempt 1: eng dead",
            "Error during Amanuensis rendering attempt 2: eng dead",
        ]

    def test_no_attempts_runtime_error(self, svc):
        with pytest.raises(
            RuntimeError,
            match=r"^Failed to generate MIDI loop 'l' after 0 attempts\.$",
        ):
            svc._render_and_save(1, "l", "bass", max_tweak_passes=-1)

    def test_generate_log_message(self, svc, tmp_path, mocker, caplog):
        svc.render_svc.render.return_value = (self._ok_score(), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        with caplog.at_level(logging.INFO, logger=MOD):
            svc._render_and_save(7, "l", "fret")
        assert (
            "Generating MIDI loop 'l' with engine 'fret' for project 7"
            in [r.getMessage() for r in caplog.records]
        )

    def test_db_error_rolls_back(self, svc, session, tmp_path, mocker, caplog):
        svc.render_svc.render.return_value = (self._ok_score(), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        mocker.patch.object(
            session, "commit", side_effect=SQLAlchemyError("db dead")
        )
        with (
            caplog.at_level(logging.ERROR, logger=MOD),
            pytest.raises(SQLAlchemyError),
        ):
            svc._render_and_save(1, "l", "bass")
        assert any(
            r.getMessage() == "Database error while saving generated MIDI: db dead"
            for r in caplog.records
        )

    def test_existing_amanuensis_device_reused(self, svc, session, tmp_path, mocker):
        dev = (
            session.query(MidiDeviceModel).filter_by(name="Amanuensis").first()
        )
        if dev is None:
            dev = MidiDeviceModel(
                name="Amanuensis", description="x", is_available=True
            )
            session.add(dev)
            session.commit()
        svc.render_svc.render.return_value = (self._ok_score(), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        svc._render_and_save(1, "l", "bass")
        assert (
            session.query(MidiDeviceModel).filter_by(name="Amanuensis").count()
            == 1
        )

    def test_no_quantize_when_disabled(self, svc, tmp_path, mocker):
        svc.render_svc.render.return_value = (self._ok_score(), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        spy = mocker.spy(svc, "_quantize_to_loop")
        svc._render_and_save(1, "l", "bass", quantize_grid=None, loop_strict=False)
        spy.assert_not_called()


class TestDefaultsAndBoundaries:
    def test_init_services_constructed(self, session):
        from amanuensis.services.export_service import ExportService
        from amanuensis.services.render_service import RenderService

        s = AmanuensisService(session)
        assert isinstance(s.render_svc, RenderService)
        assert isinstance(s.export_svc, ExportService)

    def test_midi_dir_parents_created(self, svc, tmp_path, mocker):
        svc.render_svc.render.return_value = (
            _score([_note(0, 1), _note(1, 1), _note(2, 1), _note(3, 1, nid="n4")]),
            None,
        )
        deep = tmp_path / "a" / "b"  # two missing levels → parents=False fails
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=deep
        )

        def _write(score, midi_dir, filename, **kw):
            (midi_dir / filename).write_bytes(b"m")
            return None, None, None

        svc.export_svc.export_midi.side_effect = _write
        svc._render_and_save(1, "l", "bass")
        assert (deep / "midi").is_dir()

    def test_default_quantize_grid_and_strict(self, svc, tmp_path, mocker):
        svc.render_svc.render.return_value = (_score([_note(0, 1)]), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        spy = mocker.spy(svc, "_quantize_to_loop")
        svc._render_and_save(1, "l", "bass")
        args = spy.call_args.args
        assert args[1] == Fraction(16, 4)  # loop_dur for 4 bars of 4/4
        assert args[2] == Fraction(1, 4)  # default grid
        assert args[3] is True  # default loop_strict

    def test_default_max_tweak_passes(self, svc, tmp_path, mocker):
        bad = _score([_note(4, 1)])  # dropped → fitness 0
        svc.render_svc.render.return_value = (bad, None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        out = svc._render_and_save(1, "l", "bass")
        assert out["attempts"] == 3  # 1 + default 2 passes

    def test_quantize_when_grid_only(self, svc, tmp_path, mocker):
        svc.render_svc.render.return_value = (_score([_note(0, 1)]), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        spy = mocker.spy(svc, "_quantize_to_loop")
        svc._render_and_save(
            1, "l", "bass", quantize_grid=Fraction(1, 4), loop_strict=False
        )
        spy.assert_called_once()

    def test_no_quantize_counts_zero(self, svc, tmp_path, mocker):
        svc.render_svc.render.return_value = (_score([_note(0, 1)]), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        out = svc._render_and_save(
            1, "l", "bass", quantize_grid=None, loop_strict=False
        )
        assert out["events_dropped"] == 0
        assert out["events_clipped"] == 0

    def test_equal_fitness_keeps_first(self, svc, tmp_path, mocker):
        # both scores fitness 0.4 (clean note, no downbeat, no tail) < 0.7
        a = _score([_note(2, 1)])
        b = _score([_note(2, 1)])
        a.parts[0].name = "score-a"
        b.parts[0].name = "score-b"
        svc.render_svc.render.side_effect = [(a, None), (b, None), (b, None)]
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        svc._render_and_save(1, "l", "bass")
        assert svc.export_svc.export_midi.call_args.args[0].parts[0].name == "score-a"

    def test_exact_min_fitness_breaks(self, svc, tmp_path, mocker):
        # note(0,1) alone: boundary clean 0.4 + downbeat 0.3 + tail 0 = 0.7
        svc.render_svc.render.return_value = (_score([_note(0, 1)]), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        out = svc._render_and_save(1, "l", "bass")
        assert out["attempts"] == 1
        assert svc.render_svc.render.call_count == 1

    def test_device_description_exact(self, svc, session, tmp_path, mocker):
        svc.render_svc.render.return_value = (_score([_note(0, 1)]), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        svc._render_and_save(1, "l", "bass")
        dev = session.query(MidiDeviceModel).filter_by(name="Amanuensis").one()
        assert dev.description == "Internal generative MIDI engine"

    def test_session_name_format(self, svc, session, tmp_path, mocker):
        import re

        svc.render_svc.render.return_value = (_score([_note(0, 1)]), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        out = svc._render_and_save(1, "l", "bass")
        cs = session.get(MidiCaptureSessionModel, out["session_id"])
        assert re.fullmatch(
            r"Amanuensis Generation l \d{8}_\d{6}", cs.name
        )

    def test_success_log_exact(self, svc, tmp_path, mocker, caplog):
        svc.render_svc.render.return_value = (_score([_note(0, 1)]), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        with caplog.at_level(logging.INFO, logger=MOD):
            out = svc._render_and_save(1, "l", "bass")
        msgs = [r.getMessage() for r in caplog.records]
        assert (
            f"Successfully generated and saved MIDI loop 'l' "
            f"(ID: {out['midi_file_id']})" in msgs
        )

    def test_full_result_keys(self, svc, tmp_path, mocker):
        svc.render_svc.render.return_value = (_score([_note(0, 1)]), None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        out = svc._render_and_save(9, "l", "bass", key="G", tempo=99.0)
        assert out["project_id"] == 9
        assert out["label"] == "l"
        assert out["file_path"] == str(tmp_path / "midi" / "l_s42.mid")
        assert out["fitness"] == 0.7
        assert out["events_dropped"] == 0
        assert out["events_clipped"] == 0
        assert out["midi_file_id"] is not None
        assert out["session_id"] is not None

    def test_fitness_rounded_to_four(self, svc, tmp_path, mocker):
        # no quantize → dirty boundary: 0.4*(2/3)+0.3+0.3 = 0.8666...
        s = _score([
            _note(0, 1), _note(1, 1, nid="n2"), _note(0, 10, nid="n3")
        ])
        svc.render_svc.render.return_value = (s, None)
        mocker.patch(
            f"{MOD}.ProjectManager.get_project_dir", return_value=tmp_path
        )
        (tmp_path / "midi").mkdir()
        (tmp_path / "midi" / "l_s42.mid").write_bytes(b"m")
        out = svc._render_and_save(
            1, "l", "bass", quantize_grid=None, loop_strict=False
        )
        assert out["fitness"] == 0.8667


class TestFitnessBoundaries:
    def test_downbeat_at_exactly_sixteenth(self, svc):
        # start == 1/16 counts as downbeat (<= boundary)
        s = _score([_note(Fraction(1, 16), 1)])
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(0.7)  # 0.4 + 0.3 downbeat + 0 tail

    def test_downbeat_just_past_sixteenth(self, svc):
        s = _score([_note(Fraction(1, 16) + Fraction(1, 1000), 1)])
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(0.4)

    def test_tail_ends_before_three_quarter(self, svc):
        # note ending at 2.7 (between 3/5*4=2.4 and 3): not in tail
        s = _score([_note(1, Fraction(17, 10), nid="n1")])
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(0.4)

    def test_tail_end_exactly_at_tail_start(self, svc):
        # end == 3 → `>` false → not tail; `>=` mutant counts it
        s = _score([_note(Fraction(5, 2), Fraction(1, 2))])
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(0.4)

    def test_tail_coverage_capped(self, svc):
        # 5 tail notes → 5/max(1,1)=5 capped at 1.0 → 0.4+0+0.3=0.7
        # (mutant cap 2.0 → coverage 2 → 0.4+0.6=1.0)
        s = _score([
            _note(3, 1, nid=f"n{i}") for i in range(5)
        ])
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(0.7)

    def test_tail_division_ratio(self, svc):
        # 8 notes, 1 in tail → 1/max(1,2)=0.5 tail → 0.4+0.3+0.15=0.85
        notes = [_note(i % 3, 1, nid=f"n{i}") for i in range(7)]
        notes.append(_note(3, 1, nid="tail"))
        s = _score(notes)
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(0.4 + 0.3 + 0.3 * 0.5)

    def test_tail_five_notes_floor_division(self, svc):
        # 5 notes, 1 tail → //4=1 → 1.0 capped; /4=1.25 → 0.8
        notes = [_note(0, 1, nid=f"n{i}") for i in range(4)]
        notes.append(_note(3, 1, nid="tail"))
        s = _score(notes)
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(1.0)

    def test_tail_nine_notes_floor_division(self, svc):
        # 9 notes, 1 tail → //4=2 → 0.5; //5=1 → 1.0
        notes = [_note(0, 1, nid=f"n{i}") for i in range(8)]
        notes.append(_note(3, 1, nid="tail"))
        s = _score(notes)
        f = svc._score_loop_fitness(s, Fraction(4))
        assert f == pytest.approx(0.4 + 0.3 + 0.3 * 0.5)

    def test_fractional_loop_dur(self, svc):
        # loop_dur 1/2: real `>0` computes tail; mutant `>1` returns 0
        s = _score([_note(0, Fraction(1, 2))])
        f = svc._score_loop_fitness(s, Fraction(1, 2))
        # boundary clean + downbeat + tail(end .5>3/8, start 0<.5 → tail)
        assert f == pytest.approx(1.0)


class TestQuantizeBoundaries:
    def test_grid_zero_no_snap(self, svc):
        n = _note(Fraction(3, 16), Fraction(1, 4))
        out, _dropped, _clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), Fraction(0), True
        )
        assert out.parts[0].events[0].span.start == Fraction(3, 16)

    def test_strict_end_at_loop_no_clip(self, svc):
        n = _note(Fraction(3), Fraction(1))  # end == 4
        _out, _dropped, clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), None, True
        )
        assert clipped == 0

    def test_nonstrict_end_at_loop_no_clip(self, svc):
        n = _note(Fraction(3), Fraction(1))  # end == 4, strict False
        _out, _dropped, clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), Fraction(1, 4), False
        )
        assert clipped == 0

    def test_nonstrict_overshoot_equal_grid_no_clip(self, svc):
        n = _note(Fraction(3), Fraction(5, 4))  # end 4.25, overshoot == grid
        _out, _dropped, clipped = svc._quantize_to_loop(
            _score([n]), Fraction(4), Fraction(1, 4), False
        )
        assert clipped == 0

    def test_two_clipped_counted(self, svc):
        notes = [_note(Fraction(3), Fraction(2), nid="a"),
                 _note(Fraction(3), Fraction(3), nid="b")]
        _out, _dropped, clipped = svc._quantize_to_loop(
            _score(notes), Fraction(4), None, True
        )
        assert clipped == 2

    def test_two_dropped_counted(self, svc):
        notes = [_note(Fraction(4), Fraction(1), nid="a"),
                 _note(Fraction(5), Fraction(1), nid="b")]
        _out, dropped, _clipped = svc._quantize_to_loop(
            _score(notes), Fraction(4), None, True
        )
        assert dropped == 2

    def test_drop_continues_to_next_event(self, svc):
        # first event dropped, second must still be processed
        notes = [_note(Fraction(4), Fraction(1), nid="a"),
                 _note(Fraction(1), Fraction(1), nid="b")]
        out, dropped, _clipped = svc._quantize_to_loop(
            _score(notes), Fraction(4), None, True
        )
        assert dropped == 1
        assert len(out.parts[0].events) == 1

    def test_control_drop_continues(self, svc):
        evs = [_control(Fraction(4)), _note(Fraction(1), Fraction(1), nid="b")]
        out, dropped, _clipped = svc._quantize_to_loop(
            _score(evs), Fraction(4), None, True
        )
        assert dropped == 1
        assert len(out.parts[0].events) == 1

    def test_two_control_drops_counted(self, svc):
        evs = [
            _control(Fraction(4)),
            _control(Fraction(5)),
            _note(Fraction(1), Fraction(1), nid="b"),
        ]
        out, dropped, _clipped = svc._quantize_to_loop(
            _score(evs), Fraction(4), None, True
        )
        assert dropped == 2
        assert len(out.parts[0].events) == 1
