"""Define exceptions and errors used in the pipeline."""


__all__ = [
    "UrlReadException",
    "ImageProcessingError",
    "ModelEmptyError"
]


class UrlReadException(Exception):
    def __init__(self, status_code: str, message="Read from url failed"):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


class ImageProcessingError(Exception):
    def __init__(self, status_code: str, message="Image reading error"):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


class ModelEmptyError(Exception):
    def __init__(self, status_code: str, message="Model Empty Error"):
        self.status_code = status_code
        self.message = message
        super().__init__(message)
