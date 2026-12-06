from typing import Union
import math
import numpy as np
import shapely.geometry as sgeom


class SimpleTileUtil:
    def __init__(self, tile_size: int = 1280, zoom_level: int = 19) -> None:
        self.tile_size = tile_size
        self.zoom_level = zoom_level

    @staticmethod
    def valid_tile_id(tile_id: str) -> bool:
        import re

        tileid_matcher = re.compile("[0-9]{,}_[0-9]{,}")
        return tileid_matcher.match(tile_id)

    def image_xy_to_lonlat(
        self, pt_xy: np.ndarray, tile_upperleft: np.ndarray
    ) -> np.ndarray:
        txx, tyy = tile_upperleft + pt_xy / 256.0
        n = 2.0**self.zoom_level
        lon_deg = txx / n * 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * tyy / n)))
        lat_deg = math.degrees(lat_rad)
        return np.array([lon_deg, lat_deg, 0.0])

    def convert_features_xy_to_lonlat(
        self,
        tile_id: str,
        feature_poly: Union[np.ndarray, sgeom.Polygon, sgeom.LineString],
        return_poly: bool = False,
    ) -> Union[np.ndarray, sgeom.Polygon]:
        if not self.valid_tile_id(tile_id):
            raise ValueError("//E: incorrect tile-id string!")

        if isinstance(feature_poly, sgeom.Polygon):
            feature_poly = np.array(feature_poly.exterior.coords)

        if isinstance(feature_poly, sgeom.LineString):
            feature_poly = np.array(feature_poly.coords)

        tile_id = tile_id.split("_")
        tx = int(tile_id[0]) * (self.tile_size // 256)
        ty = int(tile_id[1]) * (self.tile_size // 256)
        tile_upperleft = np.array((tx, ty))

        lonlat_arr = np.apply_along_axis(
            self.image_xy_to_lonlat, 1, feature_poly, tile_upperleft
        )

        if return_poly:
            return sgeom.Polygon(lonlat_arr)
        return lonlat_arr
