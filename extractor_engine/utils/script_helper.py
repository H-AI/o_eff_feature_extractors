import os
import shutil

from extractor_engine.eff_logger import eff_logger


__all__ = ["create_dir", "empty_folder"]


def create_dir(dir_name):
    """Create dir if not existed.

    Arguments:
        dir_name {[str]} -- dir name
    """
    import errno

    if not os.path.isdir(dir_name):
        try:
            os.makedirs(dir_name)
        except OSError as exp:
            if exp.errno != errno.EEXIST:
                raise


def empty_folder(folder):
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as ex:
            eff_logger.warning(
                "Failed to delete %s. Reason: %s" % (file_path, ex)
            )
