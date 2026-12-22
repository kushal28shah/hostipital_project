import io
import sys
from pathlib import PurePosixPath

import joblib
import pandas as pd
from databricks.sdk import WorkspaceClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.components.data_ingetion import DataIngestConfig, VOLUME_PATH
from src.exception import CustomException
from src.logger import logging
from src.utils import prepare_features


logger = logging.getLogger(__name__)

TARGET_COLUMN = "readmitted"
IDENTIFIER_COLUMNS = ["encounter_id", "patient_nbr"]
NUMERIC_COLUMNS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]


class DataTransformationConfig:
    def __init__(self, artifact_dir=VOLUME_PATH / "artifact"):
        ingestion_config = DataIngestConfig(artifact_dir)
        self.train_data_path = ingestion_config.train_data_path
        self.test_data_path = ingestion_config.test_data_path
        self.preprocessor_path = PurePosixPath(artifact_dir) / "preprocessor" / "preprocessor.pkl"


class DataTransformation:
    def __init__(self, config=None):
        self.config = config if config is not None else DataTransformationConfig()

    def get_data_transformer_object(self, feature_columns):
        categorical_columns = [
            column for column in feature_columns if column not in NUMERIC_COLUMNS
        ]

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, categorical_columns),
        ])

        return Pipeline([
            ("prepare_features", FunctionTransformer(
                prepare_features,
                kw_args={"numeric_columns": NUMERIC_COLUMNS,
                         "categorical_columns": categorical_columns},
            )),
            ("preprocessor", preprocessor),
        ])

    def data_transformation(self):
        logger.info("Data transformation started")

        try:
            workspace = WorkspaceClient()
            logger.info("Reading training data from %s", self.config.train_data_path)
            response = workspace.files.download(str(self.config.train_data_path))
            with response.contents as source:
                train_data = pd.read_csv(io.BytesIO(source.read()), keep_default_na=False,
                                         na_values=["?", ""])

            logger.info("Reading testing data from %s", self.config.test_data_path)
            response = workspace.files.download(str(self.config.test_data_path))
            with response.contents as source:
                test_data = pd.read_csv(io.BytesIO(source.read()), keep_default_na=False,
                                        na_values=["?", ""])
            logger.info("Loaded train shape %s and test shape %s", train_data.shape, test_data.shape)

            excluded_columns = IDENTIFIER_COLUMNS + [TARGET_COLUMN]
            X_train = train_data.drop(columns=excluded_columns)
            X_test = test_data.drop(columns=excluded_columns)
            y_train = train_data[TARGET_COLUMN]
            y_test = test_data[TARGET_COLUMN]

            if X_train.columns.tolist() != X_test.columns.tolist():
                raise ValueError("Training and testing feature columns do not match")
            if y_train.isna().any() or y_test.isna().any():
                raise ValueError("Missing readmission target values detected")

            logger.info("Building preprocessing pipeline for %d input features", X_train.shape[1])
            preprocessor = self.get_data_transformer_object(X_train.columns.tolist())

            logger.info("Fitting and transforming training data")
            X_train_transformed = preprocessor.fit_transform(X_train)
            logger.info("Training data transformed: %s", X_train_transformed.shape)

            logger.info("Transforming testing data with fitted preprocessor")
            X_test_transformed = preprocessor.transform(X_test)
            logger.info("Testing data transformed: %s", X_test_transformed.shape)

            logger.info("Saving fitted preprocessor to %s", self.config.preprocessor_path)
            workspace.files.create_directory(str(self.config.preprocessor_path.parent))
            with io.BytesIO() as pickle_file:
                joblib.dump(preprocessor, pickle_file, compress=3)
                pickle_file.seek(0)
                workspace.files.upload(str(self.config.preprocessor_path), pickle_file, overwrite=True)
            logger.info("Preprocessor saved successfully; data transformation completed")

            return X_train_transformed, X_test_transformed, y_train, y_test, self.config.preprocessor_path

        except Exception as error:
            custom_error = CustomException(error, sys)
            logger.exception("Data transformation failed: %s", custom_error)
            raise custom_error from error

    def transform_user_input(self, user_input):
        try:
            logger.info("Loading fitted preprocessor from %s", self.config.preprocessor_path)
            workspace = WorkspaceClient()
            response = workspace.files.download(str(self.config.preprocessor_path))
            with response.contents as source:
                preprocessor = joblib.load(io.BytesIO(source.read()))

            logger.info("Transforming user input")
            transformed_data = preprocessor.transform(user_input)
            logger.info("User input transformed: %s", transformed_data.shape)
            return transformed_data

        except Exception as error:
            custom_error = CustomException(error, sys)
            logger.exception("User input transformation failed: %s", custom_error)
            raise custom_error from error


if __name__ == "__main__":
    transformation = DataTransformation()
    transformation.data_transformation()
