import os
import shutil
import xml.etree.ElementTree as ET

import soundfile as sf

from src.core.instrument_data import InstrumentData
from src.core.project import Project
from src.database.models import (
    SampleModel,
    SampleType,
)


class DecentSamplerPresetGenerator:
    """Generates Decent Sampler preset files (.dspreset) and associated file structure.

    This class takes a Project (containing sample data) and InstrumentData (metadata)
    to create a self-contained instrument preset for the Decent Sampler plugin.
    It handles directory creation, copying of sample files and artwork, and
    generation of the XML-based .dspreset file.

    Attributes:
        project: The `Project` object, which provides access to the underlying
                 database models for recordings and samples.
        instrument_data: An `InstrumentData` object containing metadata for the
                         instrument, such as name, author, and UI image path.
        output_base_dir: The root directory where the instrument's folder structure
                         will be created.
    """

    def __init__(
        self, project: Project, instrument_data: InstrumentData, output_base_dir: str
    ) -> None:
        """Initializes the DecentSamplerPresetGenerator with project data and output directory.

        Args:
            project: The `Project` object containing the sample data and structure.
            instrument_data: The `InstrumentData` object with metadata for the instrument.
            output_base_dir: The base path where the instrument's output directory
                             will be created.
        """
        self.project: Project = project
        self.instrument_data: InstrumentData = instrument_data
        self.output_base_dir: str = output_base_dir

    def _sanitize_filename(self, name: str) -> str:
        """Sanitizes a string for use as a filename or directory name.

        This method performs the following operations:
        1. Replaces all occurrences of spaces (" ") with underscores ("_").
        2. Converts the entire string to lowercase.

        Args:
            name (str): The input string to be sanitized.

        Returns:
            str: The sanitized string, suitable for file or directory names.
        """
        return name.replace(" ", "_").lower()

    def generate_preset(self) -> None:
        """Generates the complete Decent Sampler instrument preset and file structure.

        This method orchestrates the entire process of creating a Decent Sampler
        instrument. It performs the following steps:
        1. Sanitizes the instrument name to create a filesystem-friendly name.
        2. Creates the main instrument directory and subdirectories for 'Samples'
           and 'Artwork'.
        3. Copies the UI background image (if specified and found) into the
           'Artwork' directory.
        4. Generates the .dspreset XML file by:
            - Creating the root <DecentSampler> element.
            - Creating and appending the <ui> element (including background image).
            - Creating and appending the <groups> element (which involves copying
              sample files into the 'Samples' directory and creating <sample> tags).
        5. Writes the generated XML structure to a .dspreset file in the main
           instrument directory.

        Prints informational messages, warnings, and error messages to standard
        output during the generation process. File operations (directory creation,
        file copying, file writing) are susceptible to `OSError` exceptions, which
        are caught and reported. An error in creating base directories will halt
        the process. Errors in copying artwork or individual samples, or writing
        the final preset file, will be reported but the process may attempt to
        continue with other parts if feasible.

        Args:
            None.

        Returns:
            None.
        """
        instrument_name_fs: str = self._sanitize_filename(self.instrument_data.name)
        instrument_dir: str = os.path.join(self.output_base_dir, instrument_name_fs)
        samples_dir: str = os.path.join(instrument_dir, "Samples")
        artwork_dir = os.path.join(instrument_dir, "Artwork")

        try:
            os.makedirs(instrument_dir, exist_ok=True)
            os.makedirs(samples_dir, exist_ok=True)
            os.makedirs(artwork_dir, exist_ok=True)
            print(f"INFO: Created instrument directory: {instrument_dir}")
            print(f"INFO: Created Samples directory: {samples_dir}")
            print(f"INFO: Created Artwork directory: {artwork_dir}")
        except OSError as e:
            print(f"ERROR: Could not create instrument directories: {e}")
            return  # Stop if base directories can't be made

        # Copy Artwork
        artwork_copied_successfully = False  # pragma: no mutate
        # (any falsy init is equivalent here; the truthy-init mutation is
        #  covered by the missing-artwork test)
        if self.instrument_data.ui_background_image_path:
            source_artwork_path: str = self.instrument_data.ui_background_image_path
            artwork_filename: str = os.path.basename(source_artwork_path)
            dest_artwork_path: str = os.path.join(artwork_dir, artwork_filename)
            if os.path.exists(source_artwork_path):
                try:
                    shutil.copy2(source_artwork_path, dest_artwork_path)
                    print(
                        f"INFO: Copied artwork: {source_artwork_path} to {dest_artwork_path}"
                    )
                    artwork_copied_successfully = True  # Set flag on success
                except OSError as e:
                    print(f"ERROR: Could not copy artwork file {artwork_filename}: {e}")
                    # artwork_copied_successfully remains False
            else:
                print(f"WARNING: Artwork source file not found: {source_artwork_path}")
                # artwork_copied_successfully remains False

        # Create XML structure
        # Samples are copied within _create_groups_element, which needs
        # samples_dir
        root_element: ET.Element = self._create_root_element()
        ui_element: ET.Element = self._create_ui_element(
            artwork_output_dir=artwork_dir,
            artwork_successfully_copied=artwork_copied_successfully,
        )
        root_element.append(ui_element)

        groups_element: ET.Element = self._create_groups_element(samples_dir)
        root_element.append(groups_element)

        # Write .dspreset file
        dspreset_filename: str = instrument_name_fs + ".dspreset"
        dspreset_path: str = os.path.join(instrument_dir, dspreset_filename)
        try:
            tree: ET.ElementTree = ET.ElementTree(root_element)
            # ET.indent(tree, space="\t", level=0) # For pretty printing,
            # Python 3.9+
            tree.write(dspreset_path, encoding="UTF-8", xml_declaration=True)
            print(f"INFO: Generated preset file: {dspreset_path}")
        except OSError as e:
            print(f"ERROR: Could not write .dspreset file: {e}")

    def _create_root_element(self) -> ET.Element:
        """Creates the root <DecentSampler> XML element for the preset.

        This element serves as the top-level container for the entire preset
        definition. It includes a mandatory `minVersion` attribute indicating
        the minimum version of Decent Sampler required to interpret the preset.
        Optionally, if a version is specified in the `instrument_data`, a
        `version` attribute is also added to the root element.

        Args:
            None.

        Returns:
            xml.etree.ElementTree.Element: The configured root <DecentSampler>
            XML element.
        """
        root: ET.Element = ET.Element("DecentSampler")
        root.set("minVersion", "1.0.0")
        if self.instrument_data.version:
            root.set("version", self.instrument_data.version)
        # Consider adding author and website as comments or custom tags if desired,
        # though not standard in DecentSampler format for the root.
        # root.append(ET.Comment(f"Author: {self.instrument_data.author}"))
        # if self.instrument_data.website:
        #     root.append(ET.Comment(f"Website: {self.instrument_data.website}"))
        return root

    def _create_ui_element(
        self,
        artwork_output_dir: str | None = None,
        artwork_successfully_copied: bool = False,
    ) -> ET.Element:
        """Creates the <ui> XML element for the Decent Sampler preset.

        This element defines the user interface of the instrument. If a UI
        background image is specified in `instrument_data` and was successfully
        copied to the 'Artwork' directory, a <tab> element named "main" is
        created with a <background> sub-element pointing to this image.
        The image path in the XML is relative to the .dspreset file.

        Args:
            artwork_output_dir (Optional[str]): The absolute path to the 'Artwork'
                directory. Currently, this argument is noted for potential future
                use but does not directly affect the image path written to the XML,
                as the XML path is relative. Defaults to None.
            artwork_successfully_copied (bool): A flag indicating whether the
                artwork file was successfully copied. If False, or if no
                UI background image path is set in `instrument_data`, the
                background image tag will not be added. Defaults to False.

        Returns:
            xml.etree.ElementTree.Element: The configured <ui> XML element,
            potentially including a background image definition.
        """
        ui_element: ET.Element = ET.Element("ui")
        if (
            self.instrument_data.ui_background_image_path
            and artwork_successfully_copied
        ):
            source_artwork_path: str = self.instrument_data.ui_background_image_path
            artwork_filename: str = os.path.basename(source_artwork_path)
            # XML path should be relative to the .dspreset file location
            relative_image_path: str = os.path.join("Artwork", artwork_filename)

            tab_element: ET.Element = ET.SubElement(ui_element, "tab")
            tab_element.set("name", "main")  # Default tab name
            background_element: ET.Element = ET.SubElement(tab_element, "background")
            background_element.set("image", relative_image_path)
        return ui_element

    def _create_groups_element(self, samples_output_dir: str) -> ET.Element:
        """Creates the <groups> XML element based on velocity groups and sample mappings.

        This method constructs the <groups> section of the .dspreset file by:
        1. Collecting all samples from the project that have a mapping item.
        2. Grouping these samples by their assigned `velocity_group_id`.
        3. Creating a `<group>` XML element for each `VelocityGroupModel` in the project.
           - The group's `name`, `loVel`, and `hiVel` are set from the velocity group data.
        4. For each sample within a velocity group, it creates a `<sample>` element:
           - Copies the audio file to the 'Samples' directory.
           - Sets attributes like `path`, `rootNote`, `loKey`, and `hiKey` from the
             sample's mapping data.
        5. Any samples that are mapped but not assigned to a velocity group are placed
           in a default group with a full velocity range (0-127).

        Args:
            samples_output_dir (str): The absolute path to the 'Samples' directory
                where sample audio files will be copied.

        Returns:
            xml.etree.ElementTree.Element: The configured <groups> XML element.
        """
        groups_element = ET.Element("groups")
        project_model = self.project.project_model

        if not project_model or not hasattr(project_model, "velocity_groups"):
            print(
                "INFO: Project is not a virtual instrument or has no velocity groups."
            )
            return groups_element

        # Collect all samples; those without mapping items are placed in the
        # default group with default key ranges.
        all_samples = [s for rec in project_model.recordings for s in rec.samples]

        # Group samples by their velocity_group_id
        samples_by_group = {}
        unassigned_samples = []
        for sample in all_samples:
            mapping_item = (
                sample.sample_mapping_items[0] if sample.sample_mapping_items else None
            )
            group_id = mapping_item.velocity_group_id if mapping_item else None
            if group_id:
                if group_id not in samples_by_group:
                    samples_by_group[group_id] = []
                samples_by_group[group_id].append(sample)
            else:
                unassigned_samples.append(sample)

        # Create groups for each velocity layer
        for vel_group in project_model.velocity_groups:
            group_element = ET.SubElement(groups_element, "group", name=vel_group.name)
            group_element.set("loVel", str(vel_group.low_vel))
            group_element.set("hiVel", str(vel_group.high_vel))

            for sample_model in samples_by_group.get(vel_group.id, []):
                self._add_sample_to_group(
                    group_element, sample_model, samples_output_dir
                )

        # Create a default group for unassigned samples
        if unassigned_samples:
            default_group = ET.SubElement(groups_element, "group", name="Unassigned")
            default_group.set("loVel", "0")
            default_group.set("hiVel", "127")
            for sample_model in unassigned_samples:
                self._add_sample_to_group(
                    default_group, sample_model, samples_output_dir
                )

        return groups_element

    def _add_sample_to_group(
        self,
        group_element: ET.Element,
        sample_model: SampleModel,
        samples_output_dir: str,
    ):
        """Copies a sample file and adds its XML representation to a group element."""
        source_sample_path = sample_model.file_path
        sample_filename = os.path.basename(source_sample_path)
        dest_sample_path = os.path.join(samples_output_dir, sample_filename)

        if not os.path.exists(source_sample_path):
            print(
                f"WARNING: Sample source file not found, skipping: {source_sample_path}"
            )
            return

        try:
            shutil.copy2(source_sample_path, dest_sample_path)
        except OSError as e:
            print(f"ERROR: Could not copy sample file {sample_filename}: {e}")
            return

        sample_element = ET.SubElement(group_element, "sample")
        xml_sample_path = os.path.join("Samples", sample_filename)
        sample_element.set("path", xml_sample_path)

        mapping_item = (
            sample_model.sample_mapping_items[0]
            if sample_model.sample_mapping_items
            else None
        )
        root_note_str = str((mapping_item.root_note if mapping_item else None) or 60)

        sample_element.set("rootNote", root_note_str)
        sample_element.set(
            "loKey",
            str(
                (mapping_item.key_range_start if mapping_item else None)
                or root_note_str
            ),
        )
        sample_element.set(
            "hiKey",
            str(
                (mapping_item.key_range_end if mapping_item else None) or root_note_str
            ),
        )

        if sample_model.sample_type == SampleType.LOOP.value:
            self._set_loop_attributes(sample_element, sample_model, dest_sample_path)

    @staticmethod
    def _set_loop_attributes(
        sample_element: ET.Element,
        sample_model: SampleModel,
        dest_sample_path: str,
    ) -> None:
        """Emit Decent Sampler loop attributes for a loop-type sample.

        File-relative ``loop_start``/``loop_end`` sample frames are read from
        the sample's stored metadata when present (written by the slicing
        stage); otherwise the whole file is looped.
        """
        meta = sample_model.meta_data
        loop_start = meta.get("loop_start")
        loop_end = meta.get("loop_end")
        if loop_start is None or loop_end is None:
            loop_start = 0
            try:
                loop_end = sf.info(dest_sample_path).frames - 1
            except (OSError, RuntimeError):
                duration = sample_model.duration or 0.0
                rate = meta.get("sample_rate") or 0
                loop_end = int(duration * rate) - 1
        sample_element.set("loopEnabled", "true")
        sample_element.set("loopStart", str(max(int(loop_start), 0)))
        sample_element.set("loopEnd", str(max(int(loop_end), 0)))
