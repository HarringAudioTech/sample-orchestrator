"""Schema-contract tests for src.database.models.

Model declarations are verified through SQLAlchemy table introspection and
Pydantic validation rather than DB round-trips.
"""
import pytest
from sqlalchemy import String, Text
from sqlalchemy import inspect as sa_inspect

from src.database.models import (
    ConstructionKitProjectModel,
    LoopGenerationConfigModel,
    LoopRenderingConfigModel,
    ManifestModel,
    ManifestRuleModel,
    MidiCaptureSessionModel,
    MidiDeviceModel,
    MidiFileModel,
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleMappingItemModel,
    SampleModel,
    SamplePackModel,
    SamplePackStatus,
    SampleStatus,
    SampleType,
    VelocityGroupModel,
    VirtualInstrumentModel,
)


class TestEnums:
    def test_project_type_values(self):
        assert {t.value for t in ProjectType} == {
            "sample_pack", "virtual_instrument", "construction_kit"
        }

    def test_sample_pack_status_values(self):
        assert {s.value for s in SamplePackStatus} == {
            "pending", "processing", "completed", "failed"
        }

    def test_sample_status_values(self):
        assert {s.value for s in SampleStatus} == {
            "pending", "processing", "processed", "failed"
        }

    def test_sample_type_values(self):
        assert {t.value for t in SampleType} == {
            "one_shot", "loop", "ambient", "fill", "transition"
        }


class TestTableNames:
    @pytest.mark.parametrize(
        "model,table",
        [
            (ProjectModel, "projects"),
            (RecordingModel, "recordings"),
            (SampleModel, "samples"),
            (VelocityGroupModel, "velocity_groups"),
            (SampleMappingItemModel, "sample_mapping_items"),
            (MidiDeviceModel, "midi_devices"),
            (MidiCaptureSessionModel, "midi_capture_sessions"),
            (MidiFileModel, "midi_files"),
            (LoopGenerationConfigModel, "loop_generation_configs"),
            (LoopRenderingConfigModel, "loop_rendering_configs"),
            (ManifestModel, "manifests"),
            (ManifestRuleModel, "manifest_rules"),
        ],
    )
    def test_tablename(self, model, table):
        assert model.__tablename__ == table


class TestAliases:
    def test_legacy_aliases(self):
        assert VirtualInstrumentModel is ProjectModel
        assert ConstructionKitProjectModel is ProjectModel
        assert SamplePackModel is ProjectModel


class TestFieldConstraints:
    def test_name_column_lengths(self):
        """max_length maps to the VARCHAR length in the DDL."""
        assert ProjectModel.__table__.c["name"].type.length == 255
        assert RecordingModel.__table__.c["name"].type.length == 255
        assert RecordingModel.__table__.c["file_path"].type.length == 512
        assert SampleModel.__table__.c["name"].type.length == 255

    def test_midi_device_name_unique(self):
        col = MidiDeviceModel.__table__.c["name"]
        assert col.unique is True
        assert col.nullable is False
        assert isinstance(col.type, String)

    def test_metadata_json_is_text_column(self):
        for model in (ProjectModel, RecordingModel, SampleModel, MidiDeviceModel):
            assert isinstance(model.__table__.c["metadata_json"].type, Text)
            assert model().metadata_json is None if model is not MidiDeviceModel else True

    def test_file_format_max_length(self):
        assert RecordingModel.__table__.c["file_format"].type.length == 10
        assert RecordingModel.__table__.c["status"].type.length == 50
        assert SampleModel.__table__.c["sample_type"].type.length == 50

    def test_project_type_column_not_nullable(self):
        assert ProjectModel.__table__.c["project_type"].nullable is False
        assert isinstance(ProjectModel.__table__.c["project_type"].type, String)
        assert ProjectModel.__table__.c["project_type"].type.length == 50

    def test_channel_column_not_nullable(self):
        assert MidiFileModel.__table__.c["channel"].nullable is False
        assert MidiFileModel.__table__.c["file_data"].nullable is False
        assert isinstance(MidiFileModel.__table__.c["file_data"].type, Text)


class TestDefaults:
    def test_recording_defaults(self):
        r = RecordingModel(project_id=1, name="r", file_path="/f")
        assert r.status == "uploaded"
        assert r.file_format is None
        assert r.sample_rate is None
        assert r.channels is None
        assert r.duration is None
        assert r.file_size_bytes is None

    def test_sample_defaults(self):
        s = SampleModel(recording_id=1, name="s", file_path="/f")
        assert s.sample_type == SampleType.ONE_SHOT.value
        assert s.status == SampleStatus.PENDING.value

    def test_velocity_group_default_name(self):
        g = VelocityGroupModel(project_id=1)
        assert g.name == "default"

    def test_gen_config_defaults(self):
        c = LoopGenerationConfigModel(name="g")
        assert c.engine_id == "bass"
        assert c.tempo == 120.0
        assert c.key == "C"
        assert c.meter == "4/4"
        assert c.bars == 4
        assert c.seed == 42
        assert c.engine_options_json is None
        assert c.chords_json is None

    def test_render_config_defaults(self):
        c = LoopRenderingConfigModel(name="r")
        assert c.capture_tail_seconds == 2.0
        assert c.patch_data_json is None
        assert c.audio_device_index is None

    def test_manifest_rule_defaults(self):
        r = ManifestRuleModel(manifest_id=1, song_name="s", section="a")
        assert r.required_tags_json is None


class TestForeignKeys:
    @pytest.mark.parametrize(
        "model,col,ref",
        [
            (RecordingModel, "project_id", "projects.id"),
            (SampleModel, "recording_id", "recordings.id"),
            (VelocityGroupModel, "project_id", "projects.id"),
            (SampleMappingItemModel, "sample_id", "samples.id"),
            (SampleMappingItemModel, "velocity_group_id", "velocity_groups.id"),
            (MidiFileModel, "capture_session_id", "midi_capture_sessions.id"),
            (MidiFileModel, "device_id", "midi_devices.id"),
            (MidiCaptureSessionModel, "project_id", "projects.id"),
            (ManifestModel, "project_id", "projects.id"),
            (ManifestRuleModel, "manifest_id", "manifests.id"),
        ],
    )
    def test_fk(self, model, col, ref):
        fks = {str(fk.column) + "" if False else f"{fk.column.table.name}.{fk.column.name}"
               for fk in model.__table__.c[col].foreign_keys}
        assert ref in fks


class TestRelationships:
    @pytest.mark.parametrize(
        "model,rel,target",
        [
            (ProjectModel, "recordings", "RecordingModel"),
            (ProjectModel, "velocity_groups", "VelocityGroupModel"),
            (ProjectModel, "manifest", "ManifestModel"),
            (RecordingModel, "project", "ProjectModel"),
            (RecordingModel, "samples", "SampleModel"),
            (SampleModel, "recording", "RecordingModel"),
            (SampleModel, "sample_mapping_items", "SampleMappingItemModel"),
            (MidiCaptureSessionModel, "midi_files", "MidiFileModel"),
            (MidiFileModel, "device", "MidiDeviceModel"),
            (MidiFileModel, "capture_session", "MidiCaptureSessionModel"),
            (ManifestModel, "rules", "ManifestRuleModel"),
        ],
    )
    def test_relationship_exists(self, model, rel, target):
        relationships = sa_inspect(model).relationships
        assert rel in relationships
        assert relationships[rel].mapper.class_.__name__ == target

    def test_manifest_uses_uselist_false(self):
        rel = sa_inspect(ProjectModel).relationships["manifest"]
        assert rel.uselist is False

    @pytest.mark.parametrize(
        "model,rel,uselist",
        [
            (RecordingModel, "samples", True),
            (MidiCaptureSessionModel, "midi_files", True),
            (ManifestModel, "rules", True),
        ],
    )
    def test_collection_relationships_use_uselist_true(self, model, rel, uselist):
        assert sa_inspect(model).relationships[rel].uselist is uselist


class TestColumnTypesAndLengths:
    """Column type/length declarations are the persistence contract."""

    def test_description_columns_are_text(self):
        for model in (ProjectModel, MidiDeviceModel):
            assert isinstance(model.__table__.c["description"].type, Text)

    def test_sample_columns_lengths(self):
        assert SampleModel.__table__.c["file_path"].type.length == 512
        assert SampleModel.__table__.c["status"].type.length == 50

    def test_velocity_group_name_length(self):
        assert VelocityGroupModel.__table__.c["name"].type.length == 255

    def test_midi_name_column_lengths(self):
        assert MidiDeviceModel.__table__.c["name"].type.length == 255
        assert MidiCaptureSessionModel.__table__.c["name"].type.length == 255

    def test_loop_config_column_lengths(self):
        assert LoopGenerationConfigModel.__table__.c["name"].type.length == 255
        assert LoopGenerationConfigModel.__table__.c["engine_id"].type.length == 100
        assert LoopGenerationConfigModel.__table__.c["key"].type.length == 10
        assert LoopGenerationConfigModel.__table__.c["meter"].type.length == 10
        assert LoopRenderingConfigModel.__table__.c["name"].type.length == 255
        assert ManifestRuleModel.__table__.c["name"].type.length == 255

    def test_json_columns_are_text(self):
        assert isinstance(LoopGenerationConfigModel.__table__.c["engine_options_json"].type, Text)
        assert isinstance(LoopGenerationConfigModel.__table__.c["chords_json"].type, Text)
        assert isinstance(LoopRenderingConfigModel.__table__.c["patch_data_json"].type, Text)

    def test_capture_session_status_length(self):
        assert MidiCaptureSessionModel.__table__.c["status"].type.length == 50

    def test_render_config_midi_port(self):
        assert LoopRenderingConfigModel.__table__.c["midi_port"].type.length == 255
        assert LoopRenderingConfigModel.model_fields["midi_port"].is_required()

    def test_manifest_rule_columns(self):
        col = ManifestRuleModel.__table__.c["required_tags_json"]
        assert isinstance(col.type, Text)
        assert col.nullable is False
        assert ManifestRuleModel.model_fields["required_tags_json"].is_required()
        assert ManifestRuleModel.__table__.c["category"].type.length == 100


class TestServerDefaults:
    """server_default timestamps still require a value at validation time."""

    @pytest.mark.parametrize(
        "model",
        [
            ProjectModel,
            RecordingModel,
            SampleModel,
            VelocityGroupModel,
            SampleMappingItemModel,
            MidiDeviceModel,
            MidiCaptureSessionModel,
            MidiFileModel,
            LoopGenerationConfigModel,
            LoopRenderingConfigModel,
            ManifestModel,
            ManifestRuleModel,
        ],
    )
    def test_timestamp_fields_have_no_python_default(self, model):
        for field in ("created_at", "updated_at"):
            if field in model.model_fields:
                assert model.model_fields[field].is_required(), (
                    f"{model.__name__}.{field} must be required "
                    "(DB supplies server_default)"
                )

    def test_midi_device_is_available_default(self):
        assert MidiDeviceModel.model_fields["is_available"].default is True
        assert MidiDeviceModel(name="d").is_available is True


class TestRequiredFieldsAndDefaults:
    def test_optional_int_fields_default_none(self):
        p = ProjectModel(name="p", project_type=ProjectType.SAMPLE_PACK)
        assert p.base_note is None
        assert p.round_robins is None
        m = SampleMappingItemModel(sample_id=1, velocity_group_id=1)
        assert m.key_range_start is None
        assert m.key_range_end is None
        assert m.root_note is None

    def test_velocity_range_defaults(self):
        g = VelocityGroupModel(project_id=1)
        assert g.low_vel == 0
        assert g.high_vel == 127
        assert VelocityGroupModel.model_fields["low_vel"].default == 0
        assert VelocityGroupModel.model_fields["high_vel"].default == 127

    def test_channel_is_required(self):
        assert MidiFileModel.model_fields["channel"].is_required()

    def test_target_count_default(self):
        assert ManifestRuleModel.model_fields["target_count"].default == 1
        r = ManifestRuleModel(manifest_id=1)
        assert r.target_count == 1
