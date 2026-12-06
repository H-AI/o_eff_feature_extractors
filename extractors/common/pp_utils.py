from extractor_engine.structures import EffFeature

from .feature_attributes import (
    IsRoadBoundaryGore,
    RoadBoundarySide,
)


def feature_to_substance(tile_id, f_class, feature_xy_list, score_list=None):
    """Convert feature from raw output to substance."""
    if not score_list:
        score_list = [1.0] * len(feature_xy_list)

    substances = []
    for feature_xy, score in zip(feature_xy_list, score_list):
        substance = EffFeature(
            feature_xy,
            geometry_type="Polygon",
            sfes_tile_id=tile_id,
            feature_class=f_class,
            confidence=score,
            class_confidence=1.0,
            roadBoundarySide=RoadBoundarySide.ROAD_BOUNDARY_SIDE_UNDEFINED,
            isRoadBoundaryGore=IsRoadBoundaryGore.ROAD_BOUNDARY_GORE_UNKNOWN,
        )
        if substance.is_valid:
            substances.append(substance)

    return substances
