"""
Utility functions for interacting with standard audio file metadata
using soundfile's high-level API.
"""
import logging

import soundfile  # type: ignore # pylint: disable=import-error

logger = logging.getLogger(__name__)

# Standard tags exposed as attributes by soundfile.SoundFile.
_METADATA_ATTRS = (
    "title", "artist", "comment", "software", "copyright",
    "album", "license", "tracknumber", "genre", "date",
)

def write_standard_metadata(
    file_path: str,
    title: str | None = None,
    artist: str | None = None,
    comment: str | None = None,
    software: str | None = None,
    copyright_str: str | None = None,
    album: str | None = None,
    license_str: str | None = None,
    tracknumber: str | None = None,
    genre: str | None = None,
    date: str | None = None, # Added date based on common tags
) -> bool:
    """
    Writes standard metadata tags to an audio file using soundfile's high-level API.
    Returns True if successful, False otherwise.
    """
    succeeded = False
    attempted = False

    try:
        with soundfile.SoundFile(file_path, 'r+') as sf_obj:
            metadata_map = {
                "title": title,
                "artist": artist,
                "comment": comment,
                "software": software,
                "copyright": copyright_str, # SoundFile uses 'copyright'
                "album": album,
                "license": license_str,     # SoundFile uses 'license'
                "tracknumber": tracknumber,
                "genre": genre,
                "date": date,
            }

            for attr_name, value in metadata_map.items():
                if value is not None:
                    attempted = True
                    try:
                        setattr(sf_obj, attr_name, value)
                        logger.debug("Successfully set metadata tag '%s' in %s", attr_name, file_path)
                        succeeded = True
                    except AttributeError:
                        logger.warning(
                            "Failed to set metadata tag '%s' on SoundFile object for %s. "
                            "The attribute might be read-only or not supported by the format.",
                            attr_name, file_path
                        )
                    except (OSError, RuntimeError, TypeError) as e:
                        logger.error(
                            "Error setting metadata tag '%s' in %s: %s",
                            attr_name, file_path, e
                        )

            if attempted: # Only flush if we attempted to write something
                sf_obj.flush()
                logger.info("Metadata flush called for %s", file_path)

        # Successful if at least one attribute was attempted and set,
        # or if no attributes were attempted (vacuously true).
        return succeeded or not attempted

    except soundfile.LibsndfileError as e:
        logger.error("LibsndfileError in write_standard_metadata for %s: %s", file_path, e)
        return False
    except (OSError, RuntimeError) as e:
        logger.error("Generic exception in write_standard_metadata for %s: %s", file_path, e)
        return False

def read_standard_metadata(file_path: str) -> dict:
    """
    Reads standard metadata tags from an audio file.
    Attempts to use sf_obj.copy_metadata() if available, otherwise reads known tags.
    """
    metadata = {}
    try:
        with soundfile.SoundFile(file_path, 'r') as sf_obj:
            # Check if copy_metadata method exists (newer soundfile versions)
            if hasattr(sf_obj, 'copy_metadata') and callable(sf_obj.copy_metadata):
                logger.debug("Using copy_metadata() for %s", file_path)
                # copy_metadata might not exist or might not be callable in older versions
                # or if the file format doesn't support rich metadata copying this way.
                # It typically returns a dict-like object or a custom metadata object.
                # We'll try to convert it to a plain dict.
                copied_meta = sf_obj.copy_metadata()
                if copied_meta: # Ensure it's not None or empty
                    if isinstance(copied_meta, dict):
                        return copied_meta
                    # If it's not a dict, iterate known attributes (as a fallback)
                    # or try to convert if it's a known type (e.g., soundfile.Metadata)
                    # For simplicity, we'll just fall through to manual attribute reading
                    # if it's not directly a dict.
                    logger.info("copy_metadata() for %s did not return a dict, trying manual.", file_path)


            # Manually read known standard tags if copy_metadata wasn't suitable/available
            # These are common attributes exposed by SoundFile objects
            logger.debug("Manually reading metadata tags for %s", file_path)
            for attr_name in _METADATA_ATTRS:
                try:
                    value = getattr(sf_obj, attr_name, None)
                    if value is not None:
                        metadata[attr_name] = value
                except (AttributeError, RuntimeError) as e:
                    logger.debug(
                        "Could not read metadata tag '%s' from %s: %s",
                        attr_name, file_path, e
                    )
    except soundfile.LibsndfileError as e:
        logger.error("LibsndfileError in read_standard_metadata for %s: %s", file_path, e)
    except (OSError, RuntimeError) as e:
        logger.error("Generic exception in read_standard_metadata for %s: %s", file_path, e)
    return metadata
