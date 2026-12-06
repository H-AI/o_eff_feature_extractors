import math
import numpy as np
import utm

from extractor_engine.structures import DefaultExtractingMessage, EffFeature
from extractor_engine.eff_logger import eff_logger


__all__ = [
    "DefaultMercator",
    "WGS84ToUnknowMercator",
    "WGS84ToBingXYMercator",
    "tileid_str_2_list",
    "to_ds_coords",
    "tile_points_pixelxy_to_lonlat_utm",
    "tilePoly_lonlat_to_pixelxy_utm",
]

# ====================================
# global values
# ====================================
TILE_IMAGE_H = 1280
TILE_IMAGE_W = 1280

MIN_LAT = -85.05112878
MAX_LAT = 85.05112878
MIN_LON = -180
MAX_LON = 180
ZMLEVEL = 19

MAX_FEATURES = int(1e5)


# ===================================
# class
# ===================================


class DefaultMercator:
    def __init__(self, crs1="unknow", crs2="unknow"):
        self.crs1 = crs1
        self.crs2 = crs2
        pass

    def __str__(self):
        return "Mercator: %s -> %s" % (self.crs1, self.crs2)

    def convert(self, points: list) -> list:
        """Convert from sfc1 coordiantes to sfc2 coordinates."""
        return points

    def inconvert(self, points: list) -> list:
        """Convert from sfc2 coordinates back to sfc1 coordinates."""
        return points

    def convert_substance(self, substance):
        return self._project_substance(substance, method=self.convert)

    def inconvert_substance(self, substance):
        return self._project_substance(substance, method=self.inconvert)

    def _project_substance(self, substance, method):
        """Convert lonlat substance to other coordinate.

        Args:
            substance (EffFeature):

        Returns (EffFeature): coverted substance
        """
        if substance.is_valid:
            ftype = substance.type
            coord = substance.coordinates_xy

            if ftype == "Point":
                coord = method([coord])[0]
            elif ftype == "Polygon":
                coord = [method(poly) for poly in coord]
            else:
                coord = method(coord)
            substance.coordinates_xy = coord

        return substance


class WGS84ToUnknowMercator(DefaultMercator):
    def __init__(self, crs2):
        super(WGS84ToUnknowMercator, self).__init__("WGS 84", crs2)


class WGS84ToBingXYMercator(DefaultMercator):
    """Mercate from bing coordinate system to WGS 84 or inverse."""

    def __init__(self, tileid, zmlevel=ZMLEVEL, imageh=1280, imagew=1280):
        """

        Args:
            tileid (str): [0-9]{4,5}_[0-9]{4,5}
            zmlevel (int): 0-20
            imageh (int):
            imagew (int):
        """
        self.tileid = tileid
        self.tileid_ds = to_ds_coords(tileid_str_2_list(self.tileid))
        self.zmlevel = zmlevel
        self.imageh = imageh
        self.imagew = imagew
        super(WGS84ToBingXYMercator, self).__init__(
            "WGS 84",
            "Bing Image Coodinates",
        )

    @classmethod
    def from_substance(cls, substance: EffFeature):
        """Create Mercator from substance."""
        return cls(substance.tileid)

    @classmethod
    def from_message(cls, msg: DefaultExtractingMessage):
        """Create Mercator from message object."""
        return cls(msg.tileid)

    def inconvert(self, points_xy: list) -> list:
        """Convert back from bing to WGS 84."""
        if points_xy is None or len(points_xy) < 1:
            return []

        return tile_points_pixelxy_to_lonlat_utm(
            np.float64(points_xy).copy(), self.tileid_ds
        )

    def convert(self, points_lonlat: list) -> list:
        if points_lonlat is None or len(points_lonlat) < 1:
            return []

        points_lonlat = np.array(points_lonlat)[:, :2].copy()
        return tilePoly_lonlat_to_pixelxy_utm(
            np.float64(points_lonlat).copy(), self.tileid_ds
        )


# ===================================
# common
# ===================================


def tileid_str_2_list(img_name):
    """Define.

    Legacy code to get tile index, zoom level
    img_name format : [0-9]*_[0-9]*.png
    """
    img_parts = ".".join(img_name.split(".")[:1]).split("_")[0:2]

    return [int(img_parts[0]), int(img_parts[1])]


# ===================================
# EPSG 3857
# ===================================


def to_ds_coords(lens_coords):
    """Convert lens coords to ds coords.

    :param lens_coords:
    :return:
    """
    tx = int(lens_coords[0]) * 5
    ty = int(lens_coords[1]) * 5
    return tx, ty


def estimate_lonlat_from_xy(x, y, zmlvl=ZMLEVEL):
    x = np.float64(x) / (2**zmlvl) - 0.5
    y = 0.5 - np.float64(y) / (2**zmlvl)
    lon = 360 * x
    lat = 90 - 360 * math.atan(np.exp(-y * 2 * np.pi)) / np.pi
    return lon, lat


def estimate_tile_coord_float(
    lat,
    lon,
    zmlvl,
    MIN_LAT=-85.05112878,
    MAX_LAT=85.05112878,
    MIN_LONG=-180,
    MAX_LONG=180,
):
    """Estimate fractional index of a given lat, lon.

    https://docs.microsoft.com/en-us/bingmaps/articles/bing-maps-tile-system

    :param lat: latitude
    :param lon: lontitude
    :param zmlvl: zoom level
    :param MIN_LAT: defined by bing tile system
    :param MAX_LAT: defined by bing tile system
    :param MIN_LONG: defined by bing tile system
    :param MAX_LONG: defined by bing tile system
    :return: x, y pixel coordinates
    """
    lat = np.clip(lat, MIN_LAT, MAX_LAT).astype("float64")
    lon = np.clip(lon, MIN_LONG, MAX_LONG).astype("float64")
    sine_lat = np.sin(lat * np.pi / 180)
    px_x = ((lon + 180) / 360) * 256 * 2**zmlvl
    px_y = (
        (0.5 - np.log((1 + sine_lat) / (1 - sine_lat)) / (4 * np.pi))
        * 256
        * 2**zmlvl
    )
    return px_x / 256, px_y / 256


def latlon_to_pixel_xy(lat_lons, tile_index, zmlvl):
    """Convert list of lat_lons pts to x, y coord in tile.

    :param lat_lons: list of lat lon pts
    :param tile_index: tile coord (tx, ty)
    :param zmlvl: zoom level
    :return: list of x, y pts
    """
    if not len(lat_lons):
        return []
    tile_index = np.array(tile_index)
    tile_idx_float = np.array(
        [estimate_tile_coord_float(pt[0], pt[1], zmlvl) for pt in lat_lons]
    )
    output = ((tile_idx_float - tile_index) * 256).astype(np.float64)
    return output


def pixel_xy_to_lonlat(xys, tile_index, zmlvl=ZMLEVEL):
    """Convert list of lat_lons pts to x, y coord in tile.

    :param xys: list of xys
    :param tile_index: tile coord (tx, ty)
    :param zmlvl: zoom level
    :return: list of x, y pts
    """
    if not len(xys):
        return []
    epsg3857_xys = np.float64(xys) / 256 + np.float64(tile_index)
    lonlat = np.array(
        [estimate_lonlat_from_xy(pt[0], pt[1], zmlvl) for pt in epsg3857_xys]
    )
    return lonlat


def _epsg3857_polys_to_lonlat_4_geojson(polys, tile_id):
    """Convert polys to epsg3857 and utm in lon lat.

    :param polys:
    :param tile_id:
    :return:
    """
    if len(polys) < 1:
        return []

    epsg3857_lonlat = polys
    epsg3857_lonlat = [
        pixel_xy_to_lonlat(poly, tile_id, ZMLEVEL) for poly in epsg3857_lonlat
    ]
    epsg3857_lonlat = [
        np.float64(poly).tolist() + [poly[0].tolist()]
        for poly in epsg3857_lonlat
    ]

    return epsg3857_lonlat


# ===================================
# UTM
# ===================================


def utm_ori_and_zone(tile_id, zmlevel=ZMLEVEL, h=1280, w=1280):
    """Get ori utm coords, and zone info.

    :param tile_id: tile id from EPSG:3857
    :type tile_id: ist
    :param zmlevel: zmlevel defined in EPSG:3857
    :type zmlevel: float
    :return: lonlat, zone_number, zone_letter
    """
    ori_coord = [[0, 0], [w, 0], [w, h], [0, h]]
    ori_coord = pixel_xy_to_lonlat(ori_coord, tile_id, zmlevel)
    utm_coord = [utm.from_latlon(coord[1], coord[0]) for coord in ori_coord]
    if len(set([(coord[-2], coord[-1]) for coord in utm_coord])) != 1:
        raise ValueError("The tile cut more than one utm zones")

    hemi_sphere = "+south" if ori_coord[0][1] < 0 else "+north"
    utm_ori = utm_coord[0]

    return [utm_ori[0], utm_ori[1]], utm_ori[2], utm_ori[3], hemi_sphere


def estimate_perPixelX_perPixelY(tile_id, H=1280, W=1280, zmlevel=ZMLEVEL):
    """Estimate perpixel x and perpixel y in the tile.

    :param tile_id:
    :param H: Height of the image
    :param W: Width of the image
    :param zmlevel:
    :return: vector of x direction, vector of y direction
    """
    polys = [
        [0, 0],
        [W, 0],
        [W, H],
        [0, H],
        [W / 2, 0],
    ]  # [[0, 0], [W, 0], [W, -H], [0, -H], [0, 0]]
    bbox_lonlat = pixel_xy_to_lonlat(polys, tile_id, zmlevel)
    bbox_latlon = np.roll(bbox_lonlat, 1, axis=1)

    return estimte_perPixelX_perPixelY_frombbox_latlon(bbox_latlon, H, W)


def estimte_perPixelX_perPixelY_frombbox_latlon(bbox_latlon, H, W):
    """Estimate bbox latlon.

    :param bbox_latlon:
    :return:
    """
    utm_meters = [
        list(utm.from_latlon(latlon[0], latlon[1]))[0:2]
        for latlon in bbox_latlon
    ]
    vec_x = np.array(utm_meters[1]) - np.array(utm_meters[0])
    vec_y = -1 * (np.array(utm_meters[3]) - np.array(utm_meters[0]))
    perPixelXv = vec_x / W
    perPixelYv = vec_y / H

    return perPixelXv, perPixelYv


def estimate_lonlat_from_imagexy_utm(
    points,
    tile_origin_UTM,
    perPixelXv,
    perPixelYv,
    zone_number=32,
    zone_letter="U",
    close=False,
):
    """Convert utm pixel to lonlat.

    :param points: polygon points
    :type points: list
    :param tile_origin_UTM: list of origin coords in utm to tile
    :type tile_origin_UTM: list
    :param perPixelXv: unit vector in x direction
    :type perPixelXv: list
    :param perPixelYv: unit vector in y direction
    :type perPixelYv: list
    :param zone_number: zone number of utm
    :param zone_letter: zone letter of utm
    :return:
    """
    if points is None:
        return None

    points = np.reshape(points, (-1, 2))
    if len(points) < 1:
        return points

    # estimate points distance by meter to tile origin
    points[:, 1] = points[:, 1] * -1
    poly_meters = np.reshape(points, (-1, 2, 1)) * np.array(
        [perPixelXv, perPixelYv]
    )
    poly_meters = np.sum(poly_meters, axis=1)

    # estimate points distance by meter to utm origin
    poly_utm = poly_meters + np.float64(
        [tile_origin_UTM[0], tile_origin_UTM[1]]
    )

    # project utm to epsg:4326
    poly_utm_latlon = np.array(
        [
            utm.to_latlon(pt[0], pt[1], zone_number, zone_letter)
            for pt in poly_utm
        ]
    )
    # return lon lat
    poly_utm_lonlat = np.roll(poly_utm_latlon, 1, axis=1)

    if (
        close
        and len(poly_utm_lonlat) >= 2
        and np.linalg.norm(poly_utm_lonlat[0] - poly_utm_lonlat[-1]) > 1e-10
    ):
        poly_utm_lonlat = np.vstack([poly_utm_lonlat, [poly_utm_lonlat[0]]])

    return poly_utm_lonlat.tolist()


def estimate_image_xy_from_utm_lonlat(
    points_lonlat, tile_origin_UTM, perPixelXv, perPixelYv
):
    """Convert utm pixel to lonlat.

    :param points_lonlat:polygon points
    :type points_lonlat: list
    :param tile_origin_UTM: list of origin coords in utm to tile
    :type tile_origin_UTM: list
    :param perPixelXv: unit vector in x direction
    :type perPixelXv: list
    :param perPixelYv:unit vector in y direction
    :type perPixelYv: list
    :return:
    """
    if points_lonlat is None:
        return None

    points = np.reshape(points_lonlat, (-1, 2))
    if len(points) < 1:
        return points

    # project lonlat to utm coords
    poly_utm_meter = np.array(
        [list(utm.from_latlon(pt[1], pt[0]))[0:2] for pt in points_lonlat]
    )

    # transform to image meters
    poly_tile_meter = poly_utm_meter - np.float64(
        [tile_origin_UTM[0], tile_origin_UTM[1]]
    )

    # estimate points distance by meter to tile origin
    Transform_matrix = np.linalg.inv(np.array([perPixelXv, perPixelYv]).T)
    poly_pixel = Transform_matrix.dot(np.transpose(poly_tile_meter)).T

    poly_pixel = np.int32(np.abs(poly_pixel))

    return poly_pixel


def tile_points_pixelxy_to_lonlat_utm(
    points, tile_id, zmlevel=ZMLEVEL, close=False, image_h=1280, image_w=1280
):
    """Convert polys in one tile to lonlat.

    :param close:
    :param points:
    :param tile_id: tile
    :return:
    """
    if len(points) < 1:
        return points
    try:
        # utm zone confirmation
        (
            utm_ori_latlon,
            zone_number,
            zone_letter,
            hemishpere,
        ) = utm_ori_and_zone(tile_id, h=image_h, w=image_w)

        # calculated unit vector in xy directions
        perPixelXv, perPixelYv = estimate_perPixelX_perPixelY(
            tile_id, zmlevel=zmlevel, H=image_h, W=image_w
        )

        # converting each polygons
        final_polys = estimate_lonlat_from_imagexy_utm(
            points,
            utm_ori_latlon,
            perPixelXv,
            perPixelYv,
            zone_number,
            zone_letter,
            close,
        )
    except Exception as e:
        eff_logger.warning("UTM mercator failed due to %s" % str(e))
        final_polys = pixel_xy_to_lonlat(points, tile_id, ZMLEVEL)

    return final_polys


def tilePoly_lonlat_to_pixelxy_utm(points, tile_id):
    """Convert points in one tile to lonlat.

    :param points: points in lon lat format
    :param tile_id:
    :return:
    """
    if len(points) < 1:
        return points
    points_xy = latlon_to_pixel_xy(
        np.roll(points, 1, axis=1), tile_id, ZMLEVEL
    )

    return points_xy
