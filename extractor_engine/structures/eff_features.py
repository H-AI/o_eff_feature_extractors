from typing import List, Union
import re
import numpy as np
from shapely import affinity, get_coordinates
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry


__all__ = ["EffFeature"]


class EffFeature:

    POINT = "Point"
    LINE = "LineString"
    POLYGON = "Polygon"

    def __init__(
        self,
        geometry_shape: Union[List, BaseGeometry, None],
        geometry_type: str = "",
        coordinate_name: str = "pixel",
        sfes_tile_id: str = "",
        feature_class: str = "unknown",
        confidence: float = 0.0,
        class_confidence: float = 0.0,
        **entries,
    ) -> None:
        """Initialize fundamental EFF feature class instance."""
        # coords
        self.geometry = None
        self.is_valid = False
        if isinstance(geometry_shape, List):
            coords = np.array(geometry_shape)
            if geometry_type in ["Polygon", "LineString"]:
                if len(coords.shape) == 3 and coords.shape[0] > 0:
                    coords = coords[0]  # single geometry
                if len(coords.shape) == 2:
                    # polygon needs minimally 3 nodes
                    if geometry_type == "Polygon" and coords.shape[0] >= 3:
                        self.geometry = Polygon(coords)
                        self.is_valid = True
                    # linestring needs minimally 2 nodes
                    if geometry_type == "LineString" and coords.shape[0] >= 2:
                        self.geometry = LineString(coords)
                        self.is_valid = True
            elif geometry_type == "Point":
                if len(coords.shape) == 1:
                    self.geometry = Point(coords)
                    self.is_valid = True
            self.type = geometry_type
        else:
            self.geometry = geometry_shape
            self.is_valid = geometry_shape.is_valid
            if isinstance(self.geometry, Polygon):
                self.type = "Polygon"
            elif isinstance(self.geometry, LineString):
                self.type = "LineString"
            elif isinstance(self.geometry, Point):
                self.type = "Point"
            else:
                self.type = ""
                self.is_valid = False

        self.coordinate_name = coordinate_name
        self.tileid = sfes_tile_id
        if self.coordinate_name.lower() == "pixel":
            if not self.valid_tile_id(self.tileid):
                self.is_valid = False

        # additional attributes
        self.fclass = feature_class
        self.fclass_conf = class_confidence
        self.confidence = confidence
        self.add_attribs = entries

    def __str__(self):
        return str(self.__dict__)

    def to_list(self) -> Union[List, None]:
        """Convert geometry coordinates to list of coordinates."""
        data = self.to_numpy()
        if data is not None:
            data = data.tolist()
        return data

    def to_numpy(self) -> Union[np.ndarray, None]:
        """Convert geometry coordinates to array of coordinates."""
        if not self.is_valid:
            return None

        data = get_coordinates(self.geometry)
        if self.type == "Polygon":
            data = data[np.newaxis, ...]  # (1, m 2)
        if self.type == "Point":
            data = data[0]  # (2,)
        return data

    def translate_xy(self, xoff: float, yoff: float):
        self.geometry = affinity.translate(self.geometry, xoff, yoff)

    @staticmethod
    def valid_tile_id(tile_id: str) -> bool:
        """Regex for validate tile id string."""
        tileid_matcher = re.compile("[0-9]{,}_[0-9]{,}")
        return tileid_matcher.match(tile_id)

    def copy(self):
        """Create a copy of the EffFeature instance."""
        return EffFeature(
            geometry_shape=self.geometry,
            geometry_type=self.type,
            coordinate_name=self.coordinate_name,
            sfes_tile_id=self.tileid,
            feature_class=self.fclass,
            confidence=self.confidence,
            class_confidence=self.fclass_conf,
            **self.add_attribs,
        )
