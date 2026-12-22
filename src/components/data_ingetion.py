import io
import sys
from pathlib import PurePosixPath

import pandas as pd
from databricks.sdk import WorkspaceClient
from sklearn.model_selection import GroupShuffleSplit


from src.exception import CustomException
from src.logger import logging


logger = logging.getLogger(__name__)

VOLUME_PATH = PurePosixPath('/Volumes/workspace/default/hospital-readdmission_data')


class DataIngestConfig:
    def __init__(self, artifact_dir=VOLUME_PATH / 'artifact'):
        self.source_path = VOLUME_PATH / 'raw' / 'diabetic_data.csv'
        self.train_data_path = PurePosixPath(artifact_dir) / 'train_data' / 'train.csv'
        self.test_data_path = PurePosixPath(artifact_dir) / 'test_data' / 'test.csv'


class DataIngestion:
    def __init__(self, config=None):
        self.config = config if config is not None else DataIngestConfig()

    def data_ingestion(self):
        logger.info('Data ingestion started')

        try:
            workspace = WorkspaceClient()
            logger.info('Databricks client initialized')

            logger.info('Reading CSV from %s', self.config.source_path)
            response = workspace.files.download(str(self.config.source_path))
            with response.contents as source:
                data = pd.read_csv(io.BytesIO(source.read()))
            logger.info('CSV loaded successfully: %d rows, %d columns', *data.shape)


            logger.info("Patient-level train-test split initiated")

            if data["patient_nbr"].isna().any():
                raise ValueError("Missing patient IDs detected")

            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=0.2,
                random_state=42
            )

            train_index, test_index = next(
                splitter.split(data, groups=data["patient_nbr"])
            )

            train_data = data.iloc[train_index]
            test_data = data.iloc[test_index]

            train_patients = set(train_data["patient_nbr"])
            test_patients = set(test_data["patient_nbr"])

            if train_patients.intersection(test_patients):
                raise ValueError("Patient overlap detected between train and test data")

            logger.info("Patient overlap validation passed")
            logger.info("Unique training patients: %d", len(train_patients))
            logger.info("Unique testing patients: %d", len(test_patients))
            logger.info('Split completed: %d training rows, %d testing rows',
                        len(train_data), len(test_data))


            workspace.files.create_directory(str(self.config.train_data_path.parent))
            logger.info('Training directory ready')


            workspace.files.create_directory(str(self.config.test_data_path.parent))
            logger.info('Testing directory ready')


            with io.BytesIO(train_data.to_csv(index=False).encode('utf-8')) as train_csv:
                workspace.files.upload(str(self.config.train_data_path), train_csv, overwrite=True)
            logger.info('Saved %d training rows', len(train_data))


            with io.BytesIO(test_data.to_csv(index=False).encode('utf-8')) as test_csv:
                workspace.files.upload(str(self.config.test_data_path), test_csv, overwrite=True)
            logger.info('Saved %d testing rows', len(test_data))

            logger.info('Data ingestion completed successfully')
            return self.config.train_data_path, self.config.test_data_path

        except Exception as error:
            custom_error = CustomException(error, sys)
            logger.exception('Data ingestion failed: %s', custom_error)
            raise custom_error from error


if __name__ == '__main__':
    ingestion = DataIngestion()
    ingestion.data_ingestion()
