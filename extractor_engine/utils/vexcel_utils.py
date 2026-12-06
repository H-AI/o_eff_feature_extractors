from typing import Tuple, Union
from pathlib import Path
import urllib
from urllib.error import URLError, HTTPError
import urllib.request

from extractor_engine.eff_logger import eff_logger
from extractor_engine.utils.flow_control import retry


def get_vexcel_tile_image(context: Tuple) -> Union[None, Exception]:
    expand_side = 0
    suffix = ""
    max_retries = 2
    wait_seconds = 5

    tile_id, url, save_path, image_size = context[:4]
    if len(context) >= 5:
        expand_side = context[4]
    if len(context) == 7:
        max_retries = context[5]
        wait_seconds = context[6]

    if expand_side > 0:
        image_size += expand_side * 2  # expand boundary on both sides
        suffix = f"_pad{expand_side}"

    @retry(
        exceptions=(ValueError, ConnectionError, URLError, HTTPError),
        tries=max_retries,
        delay=wait_seconds,
    )
    def _get_vexcel_tile_image() -> None:
        response = urllib.request.urlopen(url)
        if response.status == 200:
            if save_path and Path(save_path).is_dir():
                out_imf = Path(save_path) / f"{tile_id}{suffix}.png"
                with open(out_imf, "wb") as fp:
                    fp.write(response.read())
                eff_logger.info(
                    f"✅ Vexel image from OIS server and saved to {out_imf}"
                )
        else:
            eff_logger.warning(
                f"🚩 Failed to get {url} from OIS server: {response.status}"
            )

    return _get_vexcel_tile_image()
