from loguru import logger

from modelforge.curate import SourceDataset
from modelforge.curate.datasets.curation_basecass import DatasetCuration

class OMol25Curation(DatasetCuration):
    def _init_dataset_parameters(self):
        from importlib import resources
        from modelforge.curate.datasets import yaml_files
        import yaml

        yaml_file = resources.files(yaml_files) / "omol25_curation.yaml"
        logger.debug(f"Loading config data from {yaml_file}")
        with open(yaml_file, "r") as file:
            data_inputs = yaml.safe_load(file)

        assert data_inputs["dataset_name"].startwith("omol25")

        if self.version_select == "latest":
            self.version_select = data_inputs["latest"]
            logger.debug(f"Latest version: {self.version_select}")

        self.source_dataset_paths = data_inputs[self.version_select][
            "source_dataset_paths"
        ]
        self.dataset_md5_checksums = data_inputs[self.version_select][
            "dataset_md5_checksums"
        ]
        self.dataset_filenames = data_inputs[self.version_select]["dataset_filenames"]
        self.dataset_lengths = data_inputs[self.version_select]["dataset_lengths"]

        logger.debug(
            f"Dataset: {self.version_select} version: {data_inputs[self.version_select]["version"]}"
        )

    def _calculate_reference_charge(self, smiles: str) -> unit.Quantity:
        pass

    def _process_source_dataset(
            self,
            local_path_dir: str,
            name: str,
    ) -> SourceDataset:

        dataset = SourceDataset()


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
        >>> omol25_val_data = OMol25Curation(local_cache_dir="~/datasets/omol25")
        >>> omol25_val_data.process()

        """

        self.dataset = self._process_source_dataset()