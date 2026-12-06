import boto3
from botocore.exceptions import ClientError
import cv2
import numpy as np

from extractor_engine.eff_logger import eff_logger


def s3_file_exists(bucket_name: str, key: str) -> bool:
    """
    Check if a file exists on AWS S3.

    Args:
        bucket_name (str): Name of the S3 bucket.
        key (str): Key (path) of the file in the bucket.

    Returns:
        bool: True if the file exists, False otherwise.
    """
    s3 = boto3.client("s3")
    try:
        s3.head_object(Bucket=bucket_name, Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] == "404":
            return False
        raise


def s3_open_image_file(bucket_name: str, key: str) -> np.ndarray:
    """
    Open an image file from S3 and load it using OpenCV.

    Args:
        bucket_name (str): Name of the S3 bucket.
        key (str): Key (path) of the image file in the bucket.

    Returns:
        numpy.ndarray: Loaded image as a NumPy array.

    Raises:
        ClientError: If the download fails.
        ValueError: If the image cannot be opened.
    """

    s3 = boto3.client("s3")
    try:
        response = s3.get_object(Bucket=bucket_name, Key=key)
        img_bytes = response["Body"].read()
        img_array = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("Failed to decode image file.")
        eff_logger.info(f"open s3 image file {bucket_name}:{key} successfully")
        return img
    except ClientError as e:
        eff_logger.error(f"Failed to open image file from {bucket_name}/{key}: {e}")
        raise
    except Exception as ex:
        eff_logger.error(f"Failed to parse image file: {ex}")
        raise


def s3_upload_file(bucket_name: str, file_path: str, key: str) -> None:
    """
    Upload a file to AWS S3.

    Args:
        bucket_name (str): Name of the S3 bucket.
        file_path (str): Local path to the file to upload.
        key (str): Key (path) in the bucket where the file will be stored.

    Raises:
        ClientError: If the upload fails.
    """
    s3 = boto3.client("s3")
    try:
        s3.upload_file(file_path, bucket_name, key)
        eff_logger.info(f"File {file_path} uploaded to {bucket_name}/{key}")
    except ClientError as e:
        eff_logger.error(f"Failed to upload {file_path} to {bucket_name}/{key}: {e}")
        raise


def s3_download_file(bucket_name: str, key: str, local_path: str) -> None:
    """
    Download a file from AWS S3.

    Args:
        bucket_name (str): Name of the S3 bucket.
        key (str): Key (path) of the file in the bucket.
        local_path (str): Local path where the file will be saved.

    Raises:
        ClientError: If the download fails.
    """
    s3 = boto3.client("s3")
    try:
        s3.download_file(bucket_name, key, local_path)
        eff_logger.info(f"File {key} downloaded from {bucket_name} to {local_path}")
    except ClientError as e:
        eff_logger.error(f"Failed to download {key} from {bucket_name}: {e}")
        raise
