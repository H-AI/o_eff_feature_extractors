"""aws s3 functions."""
import os
import sys
from typing import Union

import boto3

from .script_helper import create_dir
from ..eff_logger import eff_logger


__all__ = ["S3Finder", "parse_aws_path", "is_aws_s3_path", "AwsS3Mapper"]


def parse_aws_path(path):
    """Parse aws path with format of `s3://`.

    Args:
        path: s3 path

    Returns:buckte name and rest path
    """
    # if not is_aws_s3_path(path):
    #     return None, None
    path = path.replace("s3://", "")
    return split_s3_file_root_and_path(path)


def split_s3_file_root_and_path(s3_full_path):
    """Split s3 path into bucket and key.

    Args:
        s3_full_path (str): s3 full path

    Returns:
        tuple: (bucket, key)
    """
    if s3_full_path is None:
        return None, None
    else:
        return s3_full_path.split(os.sep)[0], os.sep.join(
            s3_full_path.split(os.sep)[1:]
        )


def parse_aws_paths(paths):
    """Parse aws path.

    :param paths: list of aws path with s3:// or not
    :return:  list of (bucket, path)
    """
    addresses = []
    for path in paths:
        bucket, path = parse_aws_path(path)
        addresses.append((bucket, path))
    return addresses


def is_aws_s3_path(path):
    return path is not None and len(path) > 5 and path[0:5] == "s3://"


def format_aws_dir_path(dir):
    assert len(dir) > 0
    if dir[0] == "/":
        dir = dir[1:-1]
    if dir[-1] == "/":
        dir = dir[0:-1]
    return dir


class S3Finder:
    def __init__(self, bucket_name) -> None:
        self.bucket_name = bucket_name
        s3resource = boto3.resource("s3")
        self.s3resource = s3resource
        self.client = None
        self.bucket = s3resource.Bucket(bucket_name)
        s3resource.meta.client.head_bucket(Bucket=bucket_name)

    @classmethod
    def from_s3_path(cls, s3_path):
        assert is_aws_s3_path(s3_path)
        bucket, path = parse_aws_paths([s3_path])[0]
        return cls(bucket)

    def make_public(self, file):
        object_acl = self.s3resource.ObjectAcl(self.bucket_name, file)
        response = object_acl.put(ACL="public-read")
        return response

    def lsprint(self, file_set, dir_set):
        dir_list = list(dir_set)
        dir_list.sort()
        for dir in dir_list:
            print(dir)
        file_set = list(file_set)
        file_set.sort()
        for file in file_set:
            print(file)

    def list_dir_set(self, path, page_size=sys.maxsize):
        """Search items under path.

        :param path: aws path
        :return: file sets, dir sets
        """
        path = format_aws_dir_path(path)
        dir_set = set()
        file_set = set()
        items = self.bucket.objects.filter(Prefix=path)
        for indx, object_summary in enumerate(items):
            if indx > page_size:
                break
            key = object_summary.key
            parent_dir = os.path.dirname(key)
            if parent_dir == path or key == path:
                file_set.add(os.path.basename(key))
            else:
                dir_set.add(os.path.basename(parent_dir))
        return file_set, dir_set

    def list_dir(self, path, page_size=1000):
        """list dir of path."""
        file_set, dir_set = self.list_dir_set(path, page_size=page_size)
        self.lsprint(file_set, dir_set)

    def download_file(self, aws_path, local_path) -> object:
        """Download image in aws s3 to local.

        :param aws_path: path in aws
        :param local_path:
        :return:
        """
        try:
            self.bucket.download_file(aws_path, local_path)
        except boto3.exceptions.botocore.exceptions.ClientError:
            eff_logger.warning(f"File not exist {aws_path}")

    def upload_file(self, aws_path, local_path):
        try:
            self.s3resource.meta.client.upload_file(
                local_path, self.bucket_name, aws_path
            )
            eff_logger.info(
                "successfully upload to %s/%s", self.bucket_name, aws_path
            )
        except Exception as e:
            eff_logger.warning("Failed uploading due to %s", str(e))

    def download_dir(self, aws_path, local_path):
        if not os.path.isdir(local_path):
            os.mkdir(local_path)

        bucket = self.bucket
        for obj in bucket.objects.filter(Prefix=aws_path):
            s3_file = obj.key
            local_file = os.path.join(
                local_path, s3_file.replace(aws_path, "")
            )
            if not os.path.exists(os.path.dirname(local_file)):
                os.makedirs(os.path.dirname(local_file))
            bucket.download_file(s3_file, local_file)

    def download_path(self, aws_path, local_dir):
        """Donwload dir or file.

        Args:
            aws_path: aws s3 path,
                start with no s3://

            local_dir: local dir is always a dir
        """
        aws_path_parts = aws_path.split("/") if aws_path is not None else []
        if len(aws_path_parts) < 1:
            return None

        if not os.path.isdir(local_dir):
            os.mkdir(local_dir)

        file_set, dir_set = self.list_dir_set(aws_path, page_size=10)
        if len(dir_set) < 1:
            # contains only files
            for filename in file_set:
                aws_file_path = (
                    os.path.join(aws_path, filename)
                    if filename not in aws_path_parts
                    else aws_path
                )
                local_file = os.path.join(local_dir, filename)
                self.download_file(aws_file_path, local_file)
        else:
            # contains dir
            self.download_dir(aws_path, local_dir)


class AwsS3Mapper:
    """Map local file to s3 file, and create mapping list."""

    def __init__(self, tileid, local_dir):
        # check and create
        create_dir(local_dir)

        self.tileid = tileid
        self.local_dir = local_dir
        self.map = []

    def append(self, suffix: str, s3_dir: Union[str, None]):
        """Add a new mapping file."""
        s3_dir = "" if s3_dir is None else s3_dir

        filename = self.tileid + suffix
        local_file = os.path.join(self.local_dir, filename)
        s3_file = os.path.join(s3_dir, filename)
        self.map.append((local_file, s3_file))

        return local_file, s3_file

    def get_map(self):
        """Get list of list which contains [local file, s3 file]."""
        return self.map

    def __add__(self, other):
        self.map = self.map + other.map
        return self

    def __len__(self):
        return len(self.map)
