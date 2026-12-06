from collections import namedtuple
import json
from typing import Dict, List, Union

from extractor_engine.structures.eff_features import EffFeature
from .mercator import WGS84ToBingXYMercator


__all__ = ["GeojsonSaver"]


COLOR_RED = "#FF0000"
COLOR_GREEN = "#00FF00"
COLOR_CYAN = "#00FFFF"
GeojsonFeature = namedtuple(
    "GeojsonFeature", ["geometry", "properties", "featuretype"]
)


def geometry_to_feature_str(geometry, properties={}):
    return {"type": "Feature", "properties": properties, "geometry": geometry}


def substance_set_to_feature_str(
    substance_set: Union[EffFeature, list], mercaters: Dict
) -> Dict:
    """Construct fom a substance or a group of substances to feature string.

    Args:
        mercaters (dict): {tileid: DefaultTileMercator}
        substance_set (EffFeature or list): substance or list of substances
    """
    if isinstance(substance_set, list):
        return geometry_to_feature_str(
            {
                "type": "GeometryCollection",
                "geometries": [
                    substance_to_geometry_str(s, mercaters)
                    for s in substance_set
                    if s.is_valid
                ],
            }
        )
    else:
        geometry_str = substance_to_geometry_str(substance_set, mercaters)
        properties = geometry_str["property"]
        geometry_str.pop("property")
        return geometry_to_feature_str(geometry_str, properties=properties)


def substance_to_geometry_str(substance: EffFeature, mercaters: dict):
    """Convert substance to geometry string."""
    if substance.type == "Polygon":
        coord_lonlat = [
            mercaters[substance.tileid].inconvert(coord)
            for coord in substance.to_list()
        ]
    elif substance.type == "Point":
        coord_lonlat = mercaters[substance.tileid].inconvert(
            [substance.to_list()]
        )[0]
    else:
        coord_lonlat = mercaters[substance.tileid].inconvert(
            substance.to_list()
        )

    properties = {
        "conf": str(substance.confidence),
        "class": str(substance.fclass),
        "class-conf": str(substance.fclass_conf),
    }
    for key, val in substance.add_attribs.items():
        properties[str(key)] = str(val)

    featurestr = {
        "type": substance.type,
        "property": properties,
        "coordinates": coord_lonlat,
    }
    return featurestr


def list_of_substances_to_mercators(
    list_of_substances: list, mercator_class=None
) -> dict:
    """Get mercater for each unique tileid."""
    tileids = []
    mercators = {}
    for subs in list_of_substances:
        if isinstance(subs, EffFeature):
            subs = [subs]
        for sub in subs:
            if sub.tileid not in tileids:
                mercators.update({sub.tileid: mercator_class(sub.tileid)})
                tileids.append(sub.tileid)
    return mercators


class GeojsonSaver:
    def __init__(
        self,
        list_of_substances: Union[List, EffFeature],
        mercator_set: Union[WGS84ToBingXYMercator, Dict, None] = None,
    ) -> None:
        """Create geojson saver with substances and mercator_set.

        Args:
            list_of_substances (list): list of
                1. EffFeature obj
                2. list of EffFeature obj
            mercator_set (DefaultMercator or dict ): mercators for each unique
                tileid in substances
        """
        if mercator_set is None:
            mercators = list_of_substances_to_mercators(
                list_of_substances, mercator_class=WGS84ToBingXYMercator
            )
        elif isinstance(mercator_set, WGS84ToBingXYMercator):
            mercators = {mercator_set.tileid: mercator_set}
        else:
            mercators = mercator_set

        self.mercators = mercators
        self.list_of_substances = list_of_substances

    def geojson_data(self):
        list_of_substances = self.list_of_substances
        if len(list_of_substances) < 1:
            return {}

        # list_of_substances = [s for r in list_of_substances for s in r]
        return {
            "type": "FeatureCollection",
            "features": [
                substance_set_to_feature_str(s, self.mercators)
                for s in list_of_substances
            ],
        }

    def save_geojson(self, file):
        data = self.geojson_data()
        with open(file, "w+") as fd:
            json.dump(data, fd)
