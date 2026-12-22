"""Mutation-focused tests for src.database.models JSON properties and defaults."""

import pytest

from src.database.models import (
    LoopGenerationConfigModel,
    LoopRenderingConfigModel,
    ManifestRuleModel,
    MidiDeviceModel,
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleModel,
    SampleStatus,
    SampleType,
)


class TestJsonDictField:
    """meta_data-style properties across all models share _json_dict_field."""

    @pytest.mark.parametrize(
        "model_cls,kwargs",
        [
            (ProjectModel, {"name": "p", "project_type": ProjectType.SAMPLE_PACK}),
            (RecordingModel, {"project_id": 1, "name": "r", "file_path": "/f"}),
            (SampleModel, {"recording_id": 1, "name": "s", "file_path": "/f"}),
            (MidiDeviceModel, {"name": "d"}),
        ],
    )
    def test_meta_data_parsing(self, model_cls, kwargs):
        m = model_cls(**kwargs)
        assert m.meta_data == {}
        m.metadata_json = '{"a": 1}'
        assert m.meta_data == {"a": 1}
        m.metadata_json = "not json"
        assert m.meta_data == {}
        m.metadata_json = "[1, 2]"  # valid JSON, wrong type
        assert m.meta_data == {}
        m.metadata_json = ""  # falsy
        assert m.meta_data == {}

    def test_engine_options(self):
        m = LoopGenerationConfigModel(name="g")
        assert m.engine_options == {}
        m.engine_options_json = '{"x": 2}'
        assert m.engine_options == {"x": 2}
        m.engine_options_json = "{bad"
        assert m.engine_options == {}

    def test_patch_data(self):
        m = LoopRenderingConfigModel(name="r")
        assert m.patch_data == {}
        m.patch_data_json = '{"k": "v"}'
        assert m.patch_data == {"k": "v"}
        m.patch_data_json = "{bad"
        assert m.patch_data == {}

    def test_required_tags(self):
        m = ManifestRuleModel(manifest_id=1, song_name="s", section="a")
        assert m.required_tags == {}
        m.required_tags_json = '{"t": true}'
        assert m.required_tags == {"t": True}
        m.required_tags_json = "{bad"
        assert m.required_tags == {}

    def test_chords(self):
        m = LoopGenerationConfigModel(name="g")
        assert m.chords == []
        m.chords_json = '[{"c": "Cmaj"}]'
        assert m.chords == [{"c": "Cmaj"}]
        m.chords_json = "{bad"
        assert m.chords == []
        m.chords_json = '{"not": "a list"}'
        assert m.chords == []


class TestModelDefaults:
    def test_project_type_is_required_enum(self):
        p = ProjectModel(name="x", project_type=ProjectType.VIRTUAL_INSTRUMENT)
        assert p.project_type == ProjectType.VIRTUAL_INSTRUMENT

    def test_recording_default_status(self):
        r = RecordingModel(project_id=1, name="r", file_path="/f")
        assert r.status == "uploaded"

    def test_sample_defaults(self):
        s = SampleModel(recording_id=1, name="s", file_path="/f")
        assert s.sample_type == SampleType.ONE_SHOT.value
        assert s.status == SampleStatus.PENDING.value
