"""Mutation-focused tests for src.utils.soundfile_utils.

Fakes the soundfile.SoundFile boundary and asserts exact return values,
setattr attribute names, and log record messages.
"""
import logging
from unittest.mock import MagicMock

import soundfile  # type: ignore # pylint: disable=import-error

from src.utils import soundfile_utils


class _FakeSF:
    """Minimal SoundFile stand-in: records setattr calls, can fail per attr."""

    def __init__(self, fail: dict[str, Exception] | None = None):
        self._fail = fail or {}
        self.set_calls: list[tuple[str, str]] = []
        self.flush_calls = 0

    def __setattr__(self, name, value):
        if name in ("_fail", "set_calls", "flush_calls"):
            object.__setattr__(self, name, value)
        elif name in self._fail:
            raise self._fail[name]
        else:
            self.set_calls.append((name, value))
            object.__setattr__(self, name, value)

    def flush(self):
        self.flush_calls += 1


def _mock_sf(mocker, sf_obj=None, side_effect=None):
    """Patches soundfile.SoundFile to return sf_obj as a context manager."""
    cm = MagicMock()
    cm.__enter__.return_value = sf_obj
    cm.__exit__.return_value = False
    return mocker.patch.object(
        soundfile_utils.soundfile, "SoundFile",
        return_value=cm, side_effect=side_effect,
    )


class TestWriteStandardMetadata:
    def test_all_writes_fail_returns_false(self, mocker):
        """When every tag write fails, the result is False (not vacuously true)."""
        sf = _FakeSF(fail={"title": AttributeError("ro")})
        _mock_sf(mocker, sf)
        assert soundfile_utils.write_standard_metadata("f.wav", title="t") is False

    def test_partial_failure_returns_true(self, mocker):
        sf = _FakeSF(fail={"title": AttributeError("ro")})
        _mock_sf(mocker, sf)
        assert soundfile_utils.write_standard_metadata(
            "f.wav", title="t", artist="a"
        ) is True
        assert sf.set_calls == [("artist", "a")]

    def test_writes_use_correct_attribute_names(self, mocker):
        """copyright_str must write 'copyright'; license_str must write 'license'."""
        sf = _FakeSF()
        _mock_sf(mocker, sf)
        soundfile_utils.write_standard_metadata(
            "f.wav", copyright_str="c", license_str="l",
            title="t", genre="g", date="d",
        )
        assert [n for n, _ in sf.set_calls] == [
            "title", "copyright", "license", "genre", "date",
        ]

    def test_flush_called_only_when_attempted(self, mocker):
        sf = _FakeSF()
        _mock_sf(mocker, sf)
        soundfile_utils.write_standard_metadata("f.wav")
        assert sf.flush_calls == 0

        soundfile_utils.write_standard_metadata("f.wav", title="t")
        assert sf.flush_calls == 1

    def test_no_args_returns_true(self, mocker):
        _mock_sf(mocker, _FakeSF())
        assert soundfile_utils.write_standard_metadata("f.wav") is True

    def test_libsndfile_error_returns_false_and_logs(self, mocker, caplog):
        _mock_sf(mocker, side_effect=soundfile.LibsndfileError(1))
        with caplog.at_level(logging.ERROR, logger="src.utils.soundfile_utils"):
            assert soundfile_utils.write_standard_metadata("f.wav", title="t") is False
        assert any(
            r.message == "LibsndfileError in write_standard_metadata for f.wav: Format not recognised."
            for r in caplog.records
        )

    def test_generic_error_returns_false_and_logs(self, mocker, caplog):
        _mock_sf(mocker, side_effect=OSError("disk gone"))
        with caplog.at_level(logging.ERROR, logger="src.utils.soundfile_utils"):
            assert soundfile_utils.write_standard_metadata("f.wav", title="t") is False
        assert any(
            r.message == "Generic exception in write_standard_metadata for f.wav: disk gone"
            for r in caplog.records
        )

    def test_attribute_error_logs_warning(self, mocker, caplog):
        sf = _FakeSF(fail={"title": AttributeError("ro")})
        _mock_sf(mocker, sf)
        with caplog.at_level(logging.WARNING, logger="src.utils.soundfile_utils"):
            soundfile_utils.write_standard_metadata("f.wav", title="t")
        assert any(
            r.message == (
                "Failed to set metadata tag 'title' on SoundFile object for f.wav. "
                "The attribute might be read-only or not supported by the format."
            )
            for r in caplog.records
        )

    def test_os_error_during_write_logs_error(self, mocker, caplog):
        sf = _FakeSF(fail={"title": OSError("io fail")})
        _mock_sf(mocker, sf)
        with caplog.at_level(logging.ERROR, logger="src.utils.soundfile_utils"):
            assert soundfile_utils.write_standard_metadata("f.wav", title="t") is False
        assert any(
            r.message == "Error setting metadata tag 'title' in f.wav: io fail"
            for r in caplog.records
        )

    def test_success_debug_log(self, mocker, caplog):
        _mock_sf(mocker, _FakeSF())
        with caplog.at_level(logging.DEBUG, logger="src.utils.soundfile_utils"):
            soundfile_utils.write_standard_metadata("f.wav", title="t")
        assert any(
            r.message == "Successfully set metadata tag 'title' in f.wav"
            for r in caplog.records
        )
        assert any(
            r.message == "Metadata flush called for f.wav" for r in caplog.records
        )


class TestReadStandardMetadata:
    def test_returns_dict_from_copy_metadata(self, mocker):
        sf_obj = MagicMock()
        sf_obj.copy_metadata.return_value = {"title": "T", "artist": "A"}
        _mock_sf(mocker, sf_obj)
        assert soundfile_utils.read_standard_metadata("f.wav") == {
            "title": "T", "artist": "A"
        }

    def test_falls_back_to_manual_read(self, mocker):
        """Non-dict copy_metadata result triggers the manual attribute loop."""
        sf_obj = MagicMock(spec=["copy_metadata"] + list(soundfile_utils._METADATA_ATTRS))
        sf_obj.copy_metadata.return_value = "not a dict"
        for attr in soundfile_utils._METADATA_ATTRS:
            setattr(sf_obj, attr, None)
        sf_obj.title = "T"
        sf_obj.comment = "C"
        _mock_sf(mocker, sf_obj)
        meta = soundfile_utils.read_standard_metadata("f.wav")
        assert meta == {"title": "T", "comment": "C"}

    def test_no_copy_metadata_attr_uses_manual_read(self, mocker):
        """An sf_obj lacking copy_metadata must not raise AttributeError."""
        sf_obj = MagicMock(spec=list(soundfile_utils._METADATA_ATTRS))
        for attr in soundfile_utils._METADATA_ATTRS:
            setattr(sf_obj, attr, None)
        sf_obj.title = "T"
        _mock_sf(mocker, sf_obj)
        assert soundfile_utils.read_standard_metadata("f.wav") == {"title": "T"}

    def test_uncallable_copy_metadata_uses_manual_read(self, mocker):
        sf_obj = MagicMock(spec=list(soundfile_utils._METADATA_ATTRS))
        for attr in soundfile_utils._METADATA_ATTRS:
            setattr(sf_obj, attr, None)
        sf_obj.copy_metadata = 42  # present but not callable
        sf_obj.genre = "Jazz"
        _mock_sf(mocker, sf_obj)
        assert soundfile_utils.read_standard_metadata("f.wav") == {"genre": "Jazz"}

    def test_empty_copy_metadata_falls_back(self, mocker):
        sf_obj = MagicMock(spec=["copy_metadata"] + list(soundfile_utils._METADATA_ATTRS))
        sf_obj.copy_metadata.return_value = {}
        for attr in soundfile_utils._METADATA_ATTRS:
            setattr(sf_obj, attr, None)
        sf_obj.date = "2024"
        _mock_sf(mocker, sf_obj)
        assert soundfile_utils.read_standard_metadata("f.wav") == {"date": "2024"}

    def test_all_attrs_returned(self, mocker):
        """Every standard tag name is read back when set.

        The expected keys are literal: asserting against _METADATA_ATTRS
        directly would chase a mutated constant.
        """
        expected = {
            "title": "v_title", "artist": "v_artist", "comment": "v_comment",
            "software": "v_software", "copyright": "v_copyright",
            "album": "v_album", "license": "v_license",
            "tracknumber": "v_tracknumber", "genre": "v_genre", "date": "v_date",
        }
        sf_obj = MagicMock(spec=["copy_metadata"] + list(expected))
        sf_obj.copy_metadata.return_value = {}
        for attr, val in expected.items():
            setattr(sf_obj, attr, val)
        _mock_sf(mocker, sf_obj)
        assert soundfile_utils.read_standard_metadata("f.wav") == expected

    def test_manual_read_log_messages(self, mocker, caplog):
        sf_obj = MagicMock(spec=["copy_metadata"] + list(soundfile_utils._METADATA_ATTRS))
        sf_obj.copy_metadata.return_value = "not a dict"
        for attr in soundfile_utils._METADATA_ATTRS:
            setattr(sf_obj, attr, None)
        _mock_sf(mocker, sf_obj)
        with caplog.at_level(logging.DEBUG, logger="src.utils.soundfile_utils"):
            soundfile_utils.read_standard_metadata("f.wav")
        msgs = [r.message for r in caplog.records]
        assert "Using copy_metadata() for f.wav" in msgs
        assert (
            "copy_metadata() for f.wav did not return a dict, trying manual."
            in msgs
        )
        assert "Manually reading metadata tags for f.wav" in msgs

    def test_attr_read_error_logged_and_skipped(self, mocker, caplog):
        """A tag that raises on read is skipped, others still returned."""

        class _SF:
            copy_metadata = None

            @property
            def title(self):
                raise RuntimeError("tag boom")

            artist = "A"

        for attr in soundfile_utils._METADATA_ATTRS:
            if not hasattr(_SF, attr):
                setattr(_SF, attr, None)
        _mock_sf(mocker, _SF())
        with caplog.at_level(logging.DEBUG, logger="src.utils.soundfile_utils"):
            meta = soundfile_utils.read_standard_metadata("f.wav")
        assert meta["artist"] == "A"
        assert "title" not in meta
        assert any(
            r.message == "Could not read metadata tag 'title' from f.wav: tag boom"
            for r in caplog.records
        )

    def test_read_error_returns_empty_dict(self, mocker, caplog):
        _mock_sf(mocker, side_effect=OSError("gone"))
        with caplog.at_level(logging.ERROR, logger="src.utils.soundfile_utils"):
            assert soundfile_utils.read_standard_metadata("f.wav") == {}
        assert any(
            r.message == "Generic exception in read_standard_metadata for f.wav: gone"
            for r in caplog.records
        )

    def test_read_libsndfile_error_logs(self, mocker, caplog):
        _mock_sf(mocker, side_effect=soundfile.LibsndfileError(2))
        with caplog.at_level(logging.ERROR, logger="src.utils.soundfile_utils"):
            assert soundfile_utils.read_standard_metadata("f.wav") == {}
        assert any(
            r.message == "LibsndfileError in read_standard_metadata for f.wav: System error."
            for r in caplog.records
        )
