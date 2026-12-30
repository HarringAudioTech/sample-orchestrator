"""
Database models for sample-orchestrator using SQLModel.

This module defines SQLModel classes for projects, recordings, and samples.
SQLModel unifies Pydantic models and SQLAlchemy models.
"""

# pylint: disable=no-member,not-callable
from __future__ import annotations

import datetime
import enum
import json
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, String, Text, func
from sqlalchemy.orm import relationship
from sqlmodel import Field, Relationship, SQLModel


def _json_dict_field(value: str | None) -> Dict[str, Any]:
    """Parse a JSON text column into a dict; corrupt or non-dict JSON yields {}."""
    if value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _json_list_field(value: str | None) -> List[Dict[str, Any]]:
    """Parse a JSON text column into a list; corrupt or non-list JSON yields []."""
    if value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


class ProjectType(str, enum.Enum):
    """Enum for project types."""

    SAMPLE_PACK = "sample_pack"
    VIRTUAL_INSTRUMENT = "virtual_instrument"
    CONSTRUCTION_KIT = "construction_kit"


class SamplePackStatus(str, enum.Enum):
    """Status of a sample pack."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SampleStatus(str, enum.Enum):
    """Processing status of an audio sample."""

    PENDING = "pending"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


class SampleType(str, enum.Enum):
    """Type classification for audio samples."""

    ONE_SHOT = "one_shot"
    LOOP = "loop"
    AMBIENT = "ambient"
    FILL = "fill"
    TRANSITION = "transition"


class ProjectBase(SQLModel):
    name: str = Field(max_length=255)
    description: Optional[str] = Field(default=None, sa_column=Column(Text))
    project_type: ProjectType = Field(sa_column=Column(String(50), nullable=False))
    metadata_json: Optional[str] = Field(default=None, sa_column=Column(Text))

    # Optional fields for VirtualInstrument (Single Table Inheritance)
    base_note: Optional[int] = None
    round_robins: Optional[int] = None


class ProjectModel(ProjectBase, table=True):
    __tablename__ = "projects"

    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    # Relationships
    recordings: List["RecordingModel"] = Relationship(
        sa_relationship=relationship(
            "RecordingModel",
            back_populates="project",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    velocity_groups: List["VelocityGroupModel"] = Relationship(
        sa_relationship=relationship(
            "VelocityGroupModel",
            back_populates="project",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    manifest: Optional[ManifestModel] = Relationship(
        sa_relationship=relationship(
            "ManifestModel",
            back_populates="project",
            cascade="all, delete-orphan",
            uselist=False,
        )
    )

    processing_jobs: List["ProcessingJobModel"] = Relationship(
        sa_relationship=relationship(
            "ProcessingJobModel",
            back_populates="project",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    loop_candidates: List["LoopCandidateModel"] = Relationship(
        sa_relationship=relationship(
            "LoopCandidateModel",
            back_populates="project",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    loop_clusters: List["LoopClusterModel"] = Relationship(
        sa_relationship=relationship(
            "LoopClusterModel",
            back_populates="project",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    loop_relation_edges: List["LoopRelationEdgeModel"] = Relationship(
        sa_relationship=relationship(
            "LoopRelationEdgeModel",
            back_populates="project",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    @property
    def meta_data(self) -> Dict[str, Any]:
        """Parse and return metadata JSON as a dictionary."""
        return _json_dict_field(self.metadata_json)


# Type aliases for compatibility with legacy code
VirtualInstrumentModel = ProjectModel
ConstructionKitProjectModel = ProjectModel
SamplePackModel = ProjectModel


class RecordingBase(SQLModel):
    project_id: int = Field(foreign_key="projects.id")
    parent_recording_id: Optional[int] = Field(
        default=None, foreign_key="recordings.id"
    )
    chunk_index: Optional[int] = Field(default=None)
    source_start_time: Optional[float] = Field(default=None)
    source_end_time: Optional[float] = Field(default=None)
    padded_start_time: Optional[float] = Field(default=None)
    padded_end_time: Optional[float] = Field(default=None)
    recording_role: str = Field(default="upload", max_length=32)
    is_materialized: bool = Field(default=True)
    bpm_confidence: Optional[float] = Field(default=None)
    bpm_override: Optional[float] = Field(default=None)
    needs_bpm_review: bool = Field(default=False)
    name: str = Field(max_length=255)
    file_path: str = Field(default="", max_length=512)
    file_size_bytes: Optional[int] = None
    duration: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    status: Optional[str] = Field(default="uploaded", max_length=50)
    file_format: Optional[str] = Field(default=None, max_length=10)
    metadata_json: Optional[str] = Field(default=None, sa_column=Column(Text))


class RecordingModel(RecordingBase, table=True):
    __tablename__ = "recordings"

    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )

    # Relationships
    project: ProjectModel = Relationship(
        sa_relationship=relationship("ProjectModel", back_populates="recordings")
    )
    samples: List["SampleModel"] = Relationship(
        sa_relationship=relationship(
            "SampleModel",
            back_populates="recording",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    @property
    def duration_seconds(self) -> Optional[float]:
        """Compatibility alias for templates displaying recording duration."""
        return self.duration

    @property
    def is_passage_chunk(self) -> bool:
        """Return True when this recording is a derived silence-split passage."""
        return self.recording_role == "passage_chunk"

    @property
    def is_virtual_span(self) -> bool:
        """Return True when this passage reads from its parent upload without its own WAV."""
        return self.is_passage_chunk and not self.is_materialized

    @property
    def effective_span_start(self) -> float:
        """Return the span start time (preferring padded bounds when present)."""
        if self.padded_start_time is not None:
            return float(self.padded_start_time)
        return float(self.source_start_time or 0.0)

    @property
    def effective_span_end(self) -> Optional[float]:
        """Return the span end time (preferring padded bounds when present)."""
        if self.padded_end_time is not None:
            return float(self.padded_end_time)
        return self.source_end_time

    @property
    def meta_data(self) -> Dict[str, Any]:
        """Parse and return metadata JSON as a dictionary."""
        return _json_dict_field(self.metadata_json)


class SampleBase(SQLModel):
    recording_id: int = Field(foreign_key="recordings.id")
    name: str = Field(max_length=255)
    file_path: str = Field(max_length=512)
    start_time: Optional[float] = None
    duration: Optional[float] = None
    sample_type: Optional[str] = Field(default=SampleType.ONE_SHOT.value, max_length=50)
    status: Optional[str] = Field(default=SampleStatus.PENDING.value, max_length=50)
    metadata_json: Optional[str] = Field(default=None, sa_column=Column(Text))


class SampleModel(SampleBase, table=True):
    __tablename__ = "samples"

    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )

    # Relationships
    recording: RecordingModel = Relationship(
        sa_relationship=relationship("RecordingModel", back_populates="samples")
    )
    sample_mapping_items: List["SampleMappingItemModel"] = Relationship(
        sa_relationship=relationship(
            "SampleMappingItemModel",
            back_populates="sample",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    @property
    def meta_data(self) -> Dict[str, Any]:
        """Parse and return metadata JSON as a dictionary."""
        return _json_dict_field(self.metadata_json)


class VelocityGroupModel(SQLModel, table=True):
    __tablename__ = "velocity_groups"

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id")
    name: str = Field(default="default", max_length=255)
    low_vel: int = Field(default=0)
    high_vel: int = Field(default=127)

    # Relationships
    project: ProjectModel = Relationship(
        sa_relationship=relationship("ProjectModel", back_populates="velocity_groups")
    )
    sample_mapping_items: List[SampleMappingItemModel] = Relationship(
        sa_relationship=relationship(
            "SampleMappingItemModel", back_populates="velocity_group"
        )
    )


class SampleMappingItemModel(SQLModel, table=True):
    __tablename__ = "sample_mapping_items"

    id: Optional[int] = Field(default=None, primary_key=True)
    sample_id: int = Field(foreign_key="samples.id")
    velocity_group_id: Optional[int] = Field(
        default=None, foreign_key="velocity_groups.id"
    )

    key_range_start: Optional[int] = None
    key_range_end: Optional[int] = None
    root_note: Optional[int] = None
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )

    # Relationships
    sample: SampleModel = Relationship(
        sa_relationship=relationship(
            "SampleModel", back_populates="sample_mapping_items"
        )
    )
    velocity_group: Optional[VelocityGroupModel] = Relationship(
        sa_relationship=relationship(
            "VelocityGroupModel", back_populates="sample_mapping_items"
        )
    )


class MidiDeviceModel(SQLModel, table=True):
    __tablename__ = "midi_devices"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(
        max_length=255, sa_column=Column(String(255), unique=True, nullable=False)
    )
    description: Optional[str] = Field(default=None, sa_column=Column(Text))
    is_available: bool = Field(default=True)
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )
    metadata_json: Optional[str] = Field(default=None, sa_column=Column(Text))

    @property
    def meta_data(self) -> Dict[str, Any]:
        """Parse and return metadata JSON as a dictionary."""
        return _json_dict_field(self.metadata_json)


class MidiCaptureSessionModel(SQLModel, table=True):
    __tablename__ = "midi_capture_sessions"

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id")
    name: str = Field(max_length=255)
    status: str = Field(
        max_length=50
    )  # pending, recording, completed, failed, completed_empty
    start_time: Optional[datetime.datetime] = None
    end_time: Optional[datetime.datetime] = None
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    # Relationships
    midi_files: List["MidiFileModel"] = Relationship(
        sa_relationship=relationship(
            "MidiFileModel",
            back_populates="capture_session",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )


class MidiFileModel(SQLModel, table=True):
    __tablename__ = "midi_files"

    id: Optional[int] = Field(default=None, primary_key=True)
    capture_session_id: int = Field(foreign_key="midi_capture_sessions.id")
    device_id: int = Field(foreign_key="midi_devices.id")
    channel: int = Field()  # -1 for system messages, 0-15 for MIDI channels
    file_data: str = Field(sa_column=Column(Text, nullable=False))  # base64 encoded
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )

    # Relationships
    capture_session: MidiCaptureSessionModel = Relationship(
        sa_relationship=relationship(
            "MidiCaptureSessionModel", back_populates="midi_files"
        )
    )
    device: "MidiDeviceModel" = Relationship(
        sa_relationship=relationship("MidiDeviceModel")
    )


class LoopGenerationConfigModel(SQLModel, table=True):
    __tablename__ = "loop_generation_configs"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(max_length=255)
    engine_id: str = Field(default="bass", max_length=100)
    key: str = Field(default="C", max_length=10)
    meter: str = Field(default="4/4", max_length=10)
    tempo: float = Field(default=120.0)
    bars: int = Field(default=4)
    seed: int = Field(default=42)
    engine_options_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    chords_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    @property
    def engine_options(self) -> Dict[str, Any]:
        return _json_dict_field(self.engine_options_json)

    @property
    def chords(self) -> List[Dict[str, str]]:
        return _json_list_field(self.chords_json)


class LoopRenderingConfigModel(SQLModel, table=True):
    __tablename__ = "loop_rendering_configs"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(max_length=255)
    midi_port: str = Field(max_length=255)
    audio_device_index: Optional[int] = None
    capture_tail_seconds: float = Field(default=2.0)
    patch_data_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    @property
    def patch_data(self) -> Dict[str, Any]:
        return _json_dict_field(self.patch_data_json)


class ManifestModel(SQLModel, table=True):
    __tablename__ = "manifests"

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id")
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    # Relationships
    project: ProjectModel = Relationship(
        sa_relationship=relationship("ProjectModel", back_populates="manifest")
    )
    rules: List["ManifestRuleModel"] = Relationship(
        sa_relationship=relationship(
            "ManifestRuleModel",
            back_populates="manifest",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )


class ManifestRuleModel(SQLModel, table=True):
    __tablename__ = "manifest_rules"

    id: Optional[int] = Field(default=None, primary_key=True)
    manifest_id: int = Field(foreign_key="manifests.id")
    name: str = Field(max_length=255)
    required_tags_json: str = Field(sa_column=Column(Text, nullable=False))
    target_count: int = Field(default=1)
    category: Optional[str] = Field(default=None, max_length=100)
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    # Relationships
    manifest: ManifestModel = Relationship(
        sa_relationship=relationship("ManifestModel", back_populates="rules")
    )

    @property
    def required_tags(self) -> Dict[str, Any]:
        """Parse and return required tags JSON as a dictionary."""
        return _json_dict_field(self.required_tags_json)


class PipelineProfileModel(SQLModel, table=True):
    __tablename__ = "pipeline_profiles"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(
        max_length=120, sa_column=Column(String(120), unique=True, nullable=False)
    )
    is_default: bool = Field(default=False)
    description: Optional[str] = Field(default=None, sa_column=Column(Text))
    chunking_config_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    extraction_config_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    grouping_config_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    @property
    def chunking_config(self) -> Dict[str, Any]:
        """Parse and return chunking configuration JSON as a dictionary."""
        return _json_dict_field(self.chunking_config_json)

    @property
    def extraction_config(self) -> Dict[str, Any]:
        """Parse and return loop extraction configuration JSON as a dictionary."""
        return _json_dict_field(self.extraction_config_json)

    @property
    def grouping_config(self) -> Dict[str, Any]:
        """Parse and return grouping configuration JSON as a dictionary."""
        return _json_dict_field(self.grouping_config_json)


class ProcessingJobModel(SQLModel, table=True):
    __tablename__ = "processing_jobs"

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id")
    recording_id: Optional[int] = Field(default=None, foreign_key="recordings.id")
    parent_job_id: Optional[int] = Field(default=None, foreign_key="processing_jobs.id")
    stage_name: Optional[str] = Field(default=None, max_length=64)
    profile_id: Optional[int] = Field(default=None, foreign_key="pipeline_profiles.id")
    worker_pid: Optional[int] = Field(default=None)
    job_type: str = Field(max_length=64)
    status: str = Field(default="queued", max_length=32)
    progress: float = Field(default=0.0)
    message: Optional[str] = Field(default=None, sa_column=Column(Text))
    params_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    result_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    error_message: Optional[str] = Field(default=None, sa_column=Column(Text))
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    # Relationships
    project: ProjectModel = Relationship(
        sa_relationship=relationship("ProjectModel", back_populates="processing_jobs")
    )

    @property
    def params(self) -> Dict[str, Any]:
        """Parse and return job parameters JSON as a dictionary."""
        return _json_dict_field(self.params_json)

    @property
    def result(self) -> Dict[str, Any]:
        """Parse and return job result JSON as a dictionary."""
        return _json_dict_field(self.result_json)


class LoopCandidateModel(SQLModel, table=True):
    __tablename__ = "loop_candidates"

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id")
    upload_recording_id: int = Field(foreign_key="recordings.id")
    passage_recording_id: Optional[int] = Field(
        default=None, foreign_key="recordings.id"
    )
    extraction_job_id: Optional[int] = Field(
        default=None, foreign_key="processing_jobs.id"
    )
    extraction_pass: int = Field(default=1)
    start_time: float
    end_time: float
    source_start_time: float
    source_end_time: float
    duration: float
    duration_bars: float
    bpm: float
    fragment_duration: Optional[float] = Field(default=None)
    stretch_factor: Optional[float] = Field(default=None)
    target_duration: Optional[float] = Field(default=None)
    seam_slide_source_end: Optional[float] = Field(default=None)
    seam_score: float = Field(default=0.0)
    musicality_score: float = Field(default=0.0)
    overall_score: float = Field(default=0.0)
    is_static_drone: bool = Field(default=False)
    scores_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    fingerprint_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    seam_settings_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    seam_customized: bool = Field(default=False)
    boundary_edited: bool = Field(default=False)
    triage_status: str = Field(default="unreviewed", max_length=32)
    user_notes: Optional[str] = Field(default=None, sa_column=Column(Text))
    sample_id: Optional[int] = Field(default=None, foreign_key="samples.id")
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    # Relationships
    project: ProjectModel = Relationship(
        sa_relationship=relationship("ProjectModel", back_populates="loop_candidates")
    )

    @property
    def scores(self) -> Dict[str, Any]:
        """Parse and return candidate scores JSON as a dictionary."""
        return _json_dict_field(self.scores_json)

    @property
    def fingerprint(self) -> Dict[str, Any]:
        """Parse and return compact audio fingerprint JSON as a dictionary."""
        return _json_dict_field(self.fingerprint_json)

    @property
    def seam_settings(self) -> Dict[str, Any]:
        """Parse and return persisted seam settings JSON as a dictionary."""
        return _json_dict_field(self.seam_settings_json)

    @property
    def is_protected(self) -> bool:
        """Return True when user curation/edits require preserving this candidate."""
        return (
            self.triage_status in ("kept", "starred", "exported")
            or self.seam_customized
            or self.boundary_edited
            or bool((self.user_notes or "").strip())
            or self.sample_id is not None
        )


class LoopClusterModel(SQLModel, table=True):
    __tablename__ = "loop_clusters"

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id")
    upload_recording_id: int = Field(foreign_key="recordings.id")
    passage_recording_id: Optional[int] = Field(
        default=None, foreign_key="recordings.id"
    )
    representative_candidate_id: Optional[int] = Field(
        default=None, foreign_key="loop_candidates.id"
    )
    representative_pinned: bool = Field(default=False)
    label: Optional[str] = Field(default=None, max_length=255)
    cluster_size: int = Field(default=1)
    has_pass2_members: bool = Field(default=False)
    cross_passage: bool = Field(default=False)
    metadata_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )
    updated_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    # Relationships
    project: ProjectModel = Relationship(
        sa_relationship=relationship("ProjectModel", back_populates="loop_clusters")
    )
    members: List["LoopClusterMemberModel"] = Relationship(
        sa_relationship=relationship(
            "LoopClusterMemberModel",
            back_populates="cluster",
            cascade="all, delete-orphan",
            uselist=True,
        )
    )

    @property
    def meta_data(self) -> Dict[str, Any]:
        """Parse and return cluster metadata JSON as a dictionary."""
        return _json_dict_field(self.metadata_json)


class LoopClusterMemberModel(SQLModel, table=True):
    __tablename__ = "loop_cluster_members"

    id: Optional[int] = Field(default=None, primary_key=True)
    cluster_id: int = Field(foreign_key="loop_clusters.id")
    candidate_id: int = Field(foreign_key="loop_candidates.id")
    role: str = Field(default="variant", max_length=32)
    primary_relation: Optional[str] = Field(default=None, max_length=64)
    relation_summary: Optional[str] = Field(default=None, max_length=255)
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )

    # Relationships
    cluster: LoopClusterModel = Relationship(
        sa_relationship=relationship("LoopClusterModel", back_populates="members")
    )


class LoopRelationEdgeModel(SQLModel, table=True):
    __tablename__ = "loop_relation_edges"

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id")
    upload_recording_id: int = Field(foreign_key="recordings.id")
    source_candidate_id: int = Field(foreign_key="loop_candidates.id")
    target_candidate_id: int = Field(foreign_key="loop_candidates.id")
    relation_type: str = Field(max_length=64)
    confidence: float = Field(default=0.0)
    detector_name: str = Field(max_length=64)
    detector_version: str = Field(default="1", max_length=32)
    metadata_json: Optional[str] = Field(default=None, sa_column=Column(Text))
    created_at: datetime.datetime = Field(
        sa_column=Column(DateTime, server_default=func.now())
    )

    # Relationships
    project: ProjectModel = Relationship(
        sa_relationship=relationship(
            "ProjectModel", back_populates="loop_relation_edges"
        )
    )

    @property
    def meta_data(self) -> Dict[str, Any]:
        """Parse and return relation edge metadata JSON as a dictionary."""
        return _json_dict_field(self.metadata_json)
