import os
from loguru import logger

from openff.units import unit
import numpy as np

from modelforge.curate import Record, SourceDataset
from modelforge.curate.datasets.curation_baseclass import DatasetCuration


class OMol25Curation(DatasetCuration):
    def __init__(
            self,
            source_dataset_dir: str,
            dataset_name: str = "omol25",
            local_cache_dir: str = "./datasets_cache",
            version_select: str = "latest",
    ):
        """Source dataset is in a shared directory, while the cache needs to stay local."""
        self.source_dataset_dir = source_dataset_dir
        super().__init__(
            dataset_name=dataset_name,
            local_cache_dir=local_cache_dir,
            version_select=version_select,
        )

    def _init_dataset_parameters(self):
        from importlib import resources

        import toml
        import yaml

        from modelforge.curate.datasets import yaml_files

        yaml_file = str(resources.files(yaml_files) / "omol25_curation.yaml")
        toml_file = str(resources.files(yaml_files) / "omol25_filter.toml")
        logger.debug(f"Loading config data from {yaml_file}")
        with open(yaml_file, "r") as file:
            data_inputs = yaml.safe_load(file)

        assert data_inputs["dataset_name"] == "omol25"

        if self.version_select == "latest":
            self.version_select = data_inputs["latest"]
            logger.debug(f"Latest version: {self.version_select}")

        self.source_dataset_paths = [
            os.path.join(self.source_dataset_dir, path)
            for path in data_inputs[self.version_select]["source_dataset_paths"]
        ]
        self.dataset_md5_checksums = data_inputs[self.version_select][
            "dataset_md5_checksums"
        ]

        # read filter related configs as a dictionary
        logger.debug(f"Loading pre-filtering config from {toml_file}")
        with open(toml_file, "r") as file:
            self.dataset_filter = toml.load(file)

        # the prefilter permitted elements should stay in this namespace
        # the curation base class will handle another element filter when saving to hdf5
        prefilter_permitted_elements = self.dataset_filter["compound_property"]["elements"]["include"]
        self._prefilter_permitted_atomic_numbers = set(
            self._convert_element_list_to_atomic_numbers(
                prefilter_permitted_elements,
            ).tolist()
        )

        logger.debug(
            f"Dataset: {self.version_select} version: {data_inputs[self.version_select]["version"]}"
        )

    def _pass_prefilter(self, row: dict) -> bool:
        """
        Takes a row of configuration and verify if the row pass the pre-filtering criteria.

        Parameters
        ----------
        row : dict
            the row passed to the filters
        Returns
        -------
        bool
            if the row pass the pre-filtering criteria
        """
        metadata = self.dataset_filter["metadata"]
        compound_property = self.dataset_filter["compound_property"]
        data = row["data"]

        # metadata prefilter
        categories = metadata["category"]
        if categories:
            if data["data_id"] not in categories:
                return False

        # compound property
        if self._prefilter_permitted_atomic_numbers:
            if not set(row["numbers"].tolist()).issubset(
                    self._prefilter_permitted_atomic_numbers
            ):
                return False

        total_charges = compound_property["total_charge"]["total_charge"]
        if total_charges:
            if data["charge"] not in total_charges:
                return False

        spin_multiplicities = compound_property["total_charge"]["spin_multiplicity"]
        if spin_multiplicities:
            if data["spin"] not in spin_multiplicities:
                return False

        maximum_number_of_atoms = compound_property["number_of_atoms"][
            "maximum_number_of_atoms"
        ]
        if maximum_number_of_atoms:
            if data["num_atoms"] > maximum_number_of_atoms:
                return False

        # otherwise passed all filters
        return True

    def _process_downloaded(
            self,
            source_dataset_paths: list,
    ) -> SourceDataset:
        import zlib

        import lmdb
        from ase.io.jsonio import decode
        from tqdm import tqdm

        from modelforge.curate import (
            AtomicNumbers,
            Energies,
            Forces,
            MetaData,
            Positions,
            SpinMultiplicitiesPerSystem,
            TotalCharge,
        )

        dataset = SourceDataset(
            name=self.dataset_name,
            local_db_dir=self.local_cache_dir,
            append_property=True,
        )

        # same molecules in different categories will be 2 records
        # same atom list (order matters), same record
        record_names = {}

        for path in source_dataset_paths:
            env = lmdb.open(
                path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )

            with env.begin() as transaction:
                for key, value in tqdm(transaction.cursor(), total=env.stat()["entries"]):
                    if not key.isdigit():
                        continue
                    row = decode(zlib.decompress(value).decode())

                    # apply prefilter
                    if not self._pass_prefilter(row):
                        continue

                    data = row["data"]
                    ev_to_kjmol = 96.485332125  # conversion factor
                    properties = [
                        Positions(
                            value=row["positions"].reshape(1, -1, 3), units="angstrom"
                        ),
                        Energies(value=np.array([[row["energy"]]]) * ev_to_kjmol, units=unit.kilojoules_per_mole),
                        Forces(
                            value=row["forces"].reshape(1, -1, 3) * ev_to_kjmol,
                            units=unit.kilojoules_per_mole / unit.angstrom,
                        ),
                        TotalCharge(
                            value=np.array([[data["charge"]]]),
                            units="elementary_charge",
                        ),
                        SpinMultiplicitiesPerSystem(value=np.array([[data["spin"]]])),
                    ]

                    # create a key for the molecule
                    molecule_key = (data["data_id"], tuple(row["numbers"].tolist()))

                    if molecule_key not in record_names:
                        name = f"{data['data_id']}_{data['composition']}_m{len(record_names)}"
                        record_names[molecule_key] = name
                        record = Record(name=name, append_property=True)
                        record.add_properties(
                            [
                                AtomicNumbers(value=row["numbers"].reshape(-1, 1)),
                                MetaData(name="composition", value=data["composition"]),
                                MetaData(name="category", value=data["data_id"]),
                            ]
                            + properties
                        )
                        dataset.add_record(record)
                    else:
                        dataset.add_properties(
                            name=record_names[molecule_key], properties=properties
                        )
            env.close()

        return dataset

    def process(self) -> None:
        """
        OMol25 dataset must be downloaded already before the curation, since the downloaded dataset
        will be split into several subsets, and this curation process requires specified paths to
        the dataset files. This function then extract the list of files recorded by the yaml file
        and writes and hdf5 file.

        OMol25 is already split into the training, validation, and test subsets on the source repository,
        so the curation should be done on them separately.

        Examples
        --------
        >>> omol25_val_data = OMol25Curation(source_dataset_paths=["neutral_val/data0000.aselmdb", ])
        >>> omol25_val_data.process()

        """

        self.dataset = self._process_downloaded(
            self.source_dataset_paths,
        )