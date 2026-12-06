from random import randint
import matplotlib as mpl

from .dt2_utils import (
    Visualizer as DefaultVisualizer,
    VisImage,
    ColorMode,
)


__all__ = ["ColorMode", "VisImage", "Visualizer", "RandomColor"]


class RandomColor:

    COLOR_BLACK = (0, 0, 0)
    COLOR_WHITE = (255, 255, 255)

    COLOR_RED = (0, 0, 255)
    COLOR_GREEN = (0, 255, 0)
    COLOR_BLUE = (255, 0, 0)

    COLOR_MAGENTA = (255, 0, 255)
    COLOR_YELLOW = (0, 255, 255)
    COLOR_CYAN = (255, 255, 0)

    COLOR_PURPLE = (128, 0, 128)
    COLOR_OLIVE = (0, 128, 128)
    COLOR_TEAL = (128, 128, 0)

    COLORs = [
        COLOR_BLACK,
        COLOR_WHITE,
        COLOR_RED,
        COLOR_GREEN,
        COLOR_BLUE,
        COLOR_MAGENTA,
        COLOR_YELLOW,
        COLOR_CYAN,
        COLOR_PURPLE,
        COLOR_OLIVE,
        COLOR_TEAL,
    ]

    @staticmethod
    def get_color(rgb_tuple=None):
        if rgb_tuple is None:
            rgb_tuple = (randint(0, 255), (randint(0, 255)), (randint(0, 255)))
            # RandomColor.COLORs[randint(0, len(RandomColor.COLORs) - 1)]

        if max(rgb_tuple) > 1:
            rgb_tuple = tuple(c / 255.0 for c in rgb_tuple)

        rgb_tuple = rgb_tuple[::-1]
        return rgb_tuple


class Visualizer(DefaultVisualizer):
    """Define visualizer.

    Visualizer that draws data about detection/segmentation on images.
    It contains methods like `draw_{text,box,circle,line,binary_mask,polygon}`
    that draw primitive objects to images, as well as high-level wrappers like
    `draw_{instance_predictions,sem_seg,panoptic_seg_predictions,dataset_dict}`
    that draw composite data in some pre-defined style.
    Note that the exact visualization style for the high-level wrappers are
    subject to change.
    Style such as color, opacity, label contents, visibility of labels, or
    even the visibility of objects themselves (e.g. when the object is too
    small) may change according to different heuristics, as long as the results
    still look visually reasonable.
    To obtain a consistent style, implement custom drawing functions with the
    primitive methods instead.
    This visualizer focuses on high rendering quality rather than performance.
    It is not designed to be used for real-time applications.
    """

    # def visualize_grouping_instances(self):
    def __init__(self, img_bgr, scale=1.0, instance_mode=ColorMode.IMAGE):
        super().__init__(
            img_bgr[:, :, ::-1], None, scale=scale, instance_mode=instance_mode
        )

    def draw_substances(
        self,
        substances: list,
        eff_color=RandomColor.get_color(RandomColor.COLOR_CYAN),
        linewidth=1,
        alpha=0.5,
        radius=3,
    ) -> VisImage:
        for sub in substances:
            if not sub.is_valid:
                continue
            coords = sub.to_numpy()
            if sub.type == "LineString":
                self.draw_line(
                    coords[:, 0],
                    coords[:, 1],
                    eff_color,
                    linewidth=linewidth,
                )
            elif sub.type == "Polygon":
                for coor in coords:
                    self.draw_polygon(coor, eff_color, alpha=alpha)
            elif sub.type == "Point":
                coords = coords.tolist()
                self.draw_circle(coords, eff_color, radius=radius)

        return self.output

    def draw_link(
        self, substances: list, use_color=False, end_radius=5, mid_radius=2
    ):
        """Draw LineString with nodes."""
        randomColor = RandomColor()

        for substance in substances:
            link = substance.to_numpy()
            link_width = substance.link_width

            if use_color:
                # random color
                color = randomColor.get_color()
            else:
                # white
                color = randomColor.get_color(randomColor.COLOR_CYAN)
            # line
            self.draw_line(link[:, 0], link[:, 1], color, linewidth=link_width)

        for substance in substances:
            link = substance.to_numpy()

            # draw inner point
            for t in range(1, len(link) - 1):
                self.draw_circle(
                    link[t],
                    randomColor.get_color(randomColor.COLOR_BLUE),
                    radius=mid_radius,
                )
            # draw start/end
            self.draw_circle(
                link[0],
                randomColor.get_color(randomColor.COLOR_RED),
                radius=end_radius,
            )
            self.draw_circle(
                link[-1],
                randomColor.get_color(randomColor.COLOR_RED),
                radius=end_radius,
            )

        return self.output

    def draw_arrow(self, x, y, dx, dy, color, linestyle="-", linewidth=None):
        """Draw arrow shape.

        Args:
            x (float): The x and y coordinates of the arrow base.
            y (float): The x and y coordinates of the arrow base.
            dx (float): The length of the arrow along x and y direction.
            dy (float): The length of the arrow along x and y direction.
            color: color of the line. Refer to `matplotlib.colors` for a full
                list of formats that are accepted.
            linestyle: style of the line. Refer to `matplotlib.lines.Line2D`
                for a full list of formats that are accepted.
            linewidth (float or None): width of the line. When it's None,
                a default value will be computed and used.
        Returns:
            output (VisImage): image object with line drawn.
        """
        if linewidth is None:
            linewidth = self._default_font_size / 3
        # linewidth = max(linewidth, 1)
        self.output.ax.add_patch(
            mpl.patches.FancyArrow(
                x,
                y,
                dx,
                dy,
                width=linewidth,
                color=color,
                linestyle=linestyle,
                head_width=linewidth * 5,
            )
        )
        return self.output

    def draw_circle(self, circle_coord, color, radius=3, fill=True):
        """Draw circle shape.

        Args:
            circle_coord (list(int) or tuple(int)): contains the x and y
                coordinates of the center of the circle.
            color: color of the polygon. Refer to `matplotlib.colors` for a
                full list of formats that are accepted.
            radius (int): radius of the circle.
            fill (bool): fill the circle

        Returns:
            output (VisImage): image object with box drawn.
        """
        x, y = circle_coord
        self.output.ax.add_patch(
            mpl.patches.Circle(
                circle_coord, radius=radius, fill=fill, color=color
            )
        )
        return self.output
