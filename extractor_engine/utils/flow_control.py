import time
from extractor_engine.eff_logger import eff_logger


def retry(exceptions, tries=3, delay=1):
    def decorator(func):
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(tries):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    eff_logger.error(
                        f"Attempt {attempt + 1} failed: {e}. Retrying in "
                        f"{delay} seconds..."
                    )
                    time.sleep(delay)
            eff_logger.error(
                f"All {tries} attempts failed. Returning last exception."
            )
            return last_exception

        return wrapper

    return decorator
