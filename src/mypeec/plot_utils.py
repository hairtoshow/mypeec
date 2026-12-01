from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap, Normalize
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.quiver import Quiver


from typing import Iterable

from .miscellanea import centered_norm ,expandinterval
from .graphclasses_with_nx import circuitGraph
import numpy as np


def make_current_density_linecollection(
    graph: circuitGraph,
    Js: Iterable[float] | None = None,
    Is: Iterable[float] | None = None,
) -> LineCollection:
    """Create a current-density LineCollection for a circuit graph.

    Parameters
    ----------
    graph : circuitGraph
        Circuit graph whose edges and node attributes define the geometry.
    Js : Iterable[float] | None, optional
        Current density for each graph edge. Provide exactly one of ``Js`` or
        ``Is``.
    Is : Iterable[float] | None, optional
        Current for each graph edge. Converted to current density using
        ``graph.calc_Js``. Provide exactly one of ``Is`` or ``Js``.

    Returns
    -------
    LineCollection
        Collection of graph-edge segments colored by current density.

    Notes
    -----
    Geometry uses edge ``forward_edges`` and node ``geom_poss`` attributes
    when present, falling back to edge endpoints and node ``pos`` attributes.
    The chosen input must contain one value per graph edge.
    """
    if Js is not None:
        if Is is not None:
            raise ValueError("Provide either Js or Is, not both")
        current_densities = Js
    elif Is is not None:
        current_densities = graph.calc_Js(Is)
    else:
        raise ValueError("Provide either Js or Is")

    js_values = np.asarray(list(current_densities), dtype=float)
    edge_data_list = list(graph.graph.edges(data=True))
    if js_values.ndim != 1 or len(js_values) != len(edge_data_list):
        raise ValueError(f"Js must contain one current density per edge ({len(edge_data_list)} values)")

    node_data = graph.graph.nodes
    segments = []
    for edge_data in edge_data_list:
        u, v, attrs = edge_data
        try:
            orig_edges = attrs["forward_edges"]
        except KeyError:
            orig_nodes = (u, v)
        else:
            if len(orig_edges) != 1:
                raise ValueError("Each contracted graph edge must map to exactly one geometry edge")
            orig_nodes = orig_edges[0]
        if len(orig_nodes) != 2:
            raise ValueError("Each geometry edge must have exactly two endpoint nodes")

        positions = []
        for node, orig_node in zip((u, v), orig_nodes):
            try:
                geom_poss = node_data[node]["geom_poss"]
            except KeyError:
                positions.append(node_data[node]["pos"])
            else:
                positions.append(geom_poss[orig_node])
        segments.append(positions)

    return LineCollection(segments, cmap="seismic", array=js_values, norm=centered_norm(js_values), linewidth=1.5)



def plot_current_density_linecollection(
    lc: LineCollection,
    fig: Figure,
    ax: Axes,
    cmap: str | Colormap | None = None,
    norm: Normalize | None = None,
) -> Colorbar:
    """Add a current-density line collection and format its plot.

    Parameters
    ----------
    lc : LineCollection
        Line collection to add to the axes.
    fig : matplotlib.figure.Figure
        Figure used to create the colorbar.
    ax : matplotlib.axes.Axes
        Axes on which to draw the collection.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap to use. Defaults to the collection's existing colormap.
    norm : matplotlib.colors.Normalize, optional
        Normalization to apply directly to the signed current-density values.
        Defaults to a zero-centered norm based on the data.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        Colorbar for the current-density values.
    """
    if cmap is not None:
        lc.set_cmap(cmap)
    if norm is None:
        current_densities = lc.get_array()
        if current_densities is not None:
            norm = centered_norm(current_densities)
    if norm is not None:
        lc.set_norm(norm)
    ax.add_collection(lc)
    pts = np.vstack(lc.get_segments())
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    ax.set_xlim(expandinterval(xmin, xmax))
    ax.set_ylim(expandinterval(ymin, ymax))
    # ax.set_aspect("equal", adjustable="box")
    colorbar = fig.colorbar(lc, ax=ax, label="Current density (A/m^2)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Current density along edges")
    return colorbar


def plot_current_density_linecollection_with_arrows(
    lc: LineCollection,
    fig: Figure,
    ax: Axes,
    quiver: Quiver,
    cmap: str | Colormap | None = None,
    norm: Normalize | None = None,
) -> Colorbar:
    """Plot current-density segments with centered arrows and magnitude colors.

    The sign of each collection value sets the arrow direction; its absolute
    value sets the segment and arrow color. ``quiver`` is the arrow collection
    to initialize or update. ``cmap`` defaults to ``"viridis"``.

    Parameters
    ----------
    quiver : matplotlib.quiver.Quiver
        Arrow collection with one entry per line segment.
    """
    segments = lc.get_segments()
    if not segments:
        raise ValueError("The line collection must contain at least one segment")
    current_densities = lc.get_array()
    if current_densities is None:
        raise ValueError("The line collection must have current-density values")

    current_values = np.asarray(current_densities, dtype=float)
    if current_values.ndim != 1 or len(current_values) != len(segments):
        raise ValueError("The line collection must have one current density per segment")
    if quiver.axes is not ax:
        raise ValueError("The quiver must belong to the supplied axes")
    if quiver.N != len(segments):
        raise ValueError("The quiver must contain one arrow per line segment")

    segments_array = np.asarray(segments, dtype=float)
    starts = segments_array[:, 0]
    ends = segments_array[:, -1]
    centers = (starts + ends) / 2
    directions = (ends - starts) * np.sign(current_values)[:, np.newaxis] * 0.3
    magnitudes = np.abs(current_values)

    if norm is None:
        norm = Normalize(vmin=0, vmax=float(np.max(magnitudes)) or 1)

    plot_cmap = "viridis" if cmap is None else cmap

    lc.set_array(magnitudes)
    lc.set_cmap(plot_cmap)
    lc.set_norm(norm)
    quiver.set_offsets(centers)
    quiver.set_UVC(directions[:, 0], directions[:, 1], magnitudes)
    quiver.set_cmap(plot_cmap)
    quiver.set_norm(norm)
    colorbar = plot_current_density_linecollection(
        lc, fig, ax, cmap=plot_cmap, norm=norm
    )
    colorbar.set_label("Current density magnitude (A/m^2)")
    ax.set_title("Current density magnitude along edges")
    return colorbar


def update_lc_colors(
    lc: LineCollection,
    graph: circuitGraph,
    Js: Iterable[float] | None = None,
    Is: Iterable[float] | None = None,
    quiver: Quiver | None = None,
    update_norm: bool = True,
) -> list[LineCollection]:
    """Update collection colors from edge currents or current densities.

    Provide exactly one of ``Js`` or ``Is``. Currents are converted to
    densities using ``graph.calc_Js``. If ``quiver`` is provided, also update
    its arrow directions and color it by current-density magnitude. When
    ``update_norm`` is true, recompute the magnitude-based color normalization.
    """
    if Js is not None:
        if Is is not None:
            raise ValueError("Provide either Js or Is, not both")
        current_densities = Js
    elif Is is not None:
        current_densities = graph.calc_Js(Is)
    else:
        raise ValueError("Provide either Js or Is")

    js_values = np.asarray(list(current_densities), dtype=float)
    edge_count = graph.graph.number_of_edges()
    if js_values.ndim != 1 or len(js_values) != edge_count:
        raise ValueError(f"Expected one current or current density per edge ({edge_count} values)")

    if quiver is None:
        lc.set_array(js_values)
        return [lc]

    segments = lc.get_segments()
    if not segments:
        raise ValueError("The line collection must contain at least one segment")
    if len(segments) != edge_count:
        raise ValueError(f"Expected one line segment per graph edge ({edge_count} values)")
    if quiver.N != edge_count:
        raise ValueError(f"Expected one quiver arrow per graph edge ({edge_count} values)")

    segments_array = np.asarray(segments, dtype=float)
    starts = segments_array[:, 0]
    ends = segments_array[:, -1]
    centers = (starts + ends) / 2
    magnitudes = np.abs(js_values)
    directions = (ends - starts) * np.sign(js_values)[:, np.newaxis] * 0.3
    norm = Normalize(vmin=0, vmax=float(np.max(magnitudes)) or 1)
    lc.set_array(magnitudes)
    if update_norm:
        lc.set_norm(norm)
    quiver.set_offsets(centers)
    quiver.set_UVC(directions[:, 0], directions[:, 1], magnitudes)
    quiver.set_cmap(lc.get_cmap())
    quiver.set_norm(norm if update_norm else lc.norm)
    return [lc]


class LineCollection_circuitGraphPlotter:
    """Manage a circuit graph's current-density line collection and plot.

    Parameters
    ----------
    cgraph : circuitGraph
        Circuit graph used to create the collection and convert currents.

    Attributes
    ----------
    cgraph : circuitGraph
        Read-only reference to the circuit graph.
    lc : LineCollection
        Current-density line collection managed by this plotter.
    quiver : Quiver | None
        Arrow collection used by the arrow plot, when initialized.
    """

    def __init__(self, cgraph: circuitGraph) -> None:
        self._cgraph = cgraph
        self.lc = LineCollection([])
        self.quiver: Quiver | None = None

    @property
    def cgraph(self) -> circuitGraph:
        """Return the circuit graph; the reference cannot be reassigned."""
        return self._cgraph

    def make_current_density_linecollection(
        self,
        Js: Iterable[float] | None = None,
        Is: Iterable[float] | None = None,
    ) -> LineCollection:
        """Create and store a collection from currents or current densities."""
        self.lc = make_current_density_linecollection(self.cgraph, Js=Js, Is=Is)
        return self.lc

    def update_lc_colors(
        self,
        Js: Iterable[float] | None = None,
        Is: Iterable[float] | None = None,
        update_norm: bool = False,
    ) -> list[LineCollection]:
        """Update colors and arrows, optionally recomputing their color norm."""
        return update_lc_colors(
            self.lc,
            self.cgraph,
            Js=Js,
            Is=Is,
            quiver=self.quiver,
            update_norm=update_norm,
        )

    def plot_current_density_linecollection(
        self,
        fig: Figure,
        ax: Axes,
        cmap: str | Colormap | None = None,
        norm: Normalize | None = None,
    ) -> Colorbar:
        """Draw the stored collection on ``ax`` and return its colorbar."""
        return plot_current_density_linecollection(
            self.lc, fig, ax, cmap=cmap, norm=norm
        )

    def plot_current_density_linecollection_with_arrows(
        self,
        fig: Figure,
        ax: Axes,
        cmap: str | Colormap | None = None,
        norm: Normalize | None = None,
    ) -> Colorbar:
        """Draw the stored collection with arrows and return its colorbar."""
        segments = self.lc.get_segments()
        if not segments:
            raise ValueError("The line collection must contain at least one segment")
        quiver = self.quiver
        if quiver is None or quiver.axes is not ax or quiver.N != len(segments):
            centers = np.asarray(
                [(segment[0] + segment[-1]) / 2 for segment in segments],
                dtype=float,
            )
            quiver = ax.quiver(
                centers[:, 0],
                centers[:, 1],
                np.zeros(len(segments)),
                np.zeros(len(segments)),
                pivot="middle",
                angles="xy",
                scale_units="xy",
                scale=1,
            )
            self.quiver = quiver
        return plot_current_density_linecollection_with_arrows(
            self.lc, fig, ax, quiver=quiver, cmap=cmap, norm=norm
        )