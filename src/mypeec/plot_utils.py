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
    plot_current: bool = False,
) -> LineCollection:
    """Create a current or current-density LineCollection for a circuit graph.

    Parameters
    ----------
    graph : circuitGraph
        Circuit graph whose edges and node attributes define the geometry.
    Js : Iterable[float] | None, optional
        Current density for each graph edge. Provide exactly one of ``Js`` or
        ``Is``.
    Is : Iterable[float] | None, optional
        Current for each graph edge. Converted to current density using
        ``graph.calc_Js`` unless ``plot_current`` is true. Provide exactly one
        of ``Is`` or ``Js``.
    plot_current : bool, optional
        Plot ``Is`` directly as current instead of converting it to current
        density. When true, ``Is`` must be provided.

    Returns
    -------
    LineCollection
        Collection of graph-edge segments colored by current or current density.

    Notes
    -----
    Geometry uses edge ``forward_edges`` and node ``geom_poss`` attributes
    when present, falling back to edge endpoints and node ``pos`` attributes.
    The chosen input must contain one value per graph edge.
    """
    if Js is not None:
        if Is is not None:
            raise ValueError("Provide either Js or Is, not both")
        if plot_current:
            raise ValueError("Is must be provided when plotting currents")
        current_densities = Js
    elif Is is not None:
        current_densities = Is if plot_current else graph.calc_Js(Is)
    else:
        raise ValueError("Provide either Js or Is")

    values = np.asarray(list(current_densities), dtype=float)
    edge_data_list = list(graph.graph.edges(data=True))
    if values.ndim != 1 or len(values) != len(edge_data_list):
        raise ValueError(
            "Values must contain one current or current density per edge "
            f"({len(edge_data_list)} values)"
        )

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

    return LineCollection(segments, cmap="seismic", array=values, norm=centered_norm(values), linewidth=1.5)



def plot_current_density_linecollection(
    lc: LineCollection,
    fig: Figure,
    ax: Axes,
    cmap: str | Colormap | None = None,
    norm: Normalize | None = None,
    plot_current: bool = False,
) -> Colorbar:
    """Add a current or current-density line collection and format its plot.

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
        Normalization to apply directly to the signed values.
        Defaults to a zero-centered norm based on the data.
    plot_current : bool, optional
        Label the plotted values as current rather than current density.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        Colorbar for the plotted values.
    """
    if cmap is not None:
        lc.set_cmap(cmap)
    if norm is None:
        values = lc.get_array()
        if values is not None:
            norm = centered_norm(values)
    if norm is not None:
        lc.set_norm(norm)
    ax.add_collection(lc)
    pts = np.vstack(lc.get_segments())
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    ax.set_xlim(expandinterval(xmin, xmax))
    ax.set_ylim(expandinterval(ymin, ymax))
    # ax.set_aspect("equal", adjustable="box")
    value_label = "Current (A)" if plot_current else "Current density (A/m^2)"
    value_name = "Current" if plot_current else "Current density"
    colorbar = fig.colorbar(lc, ax=ax, label=value_label)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{value_name} along edges")
    return colorbar


def plot_current_density_linecollection_with_arrows(
    lc: LineCollection,
    fig: Figure,
    ax: Axes,
    quiver: Quiver,
    cmap: str | Colormap | None = None,
    norm: Normalize | None = None,
    plot_current: bool = False,
) -> Colorbar:
    """Plot current or current-density segments with centered arrows.

    The sign of each collection value sets the arrow direction; its absolute
    value sets the segment and arrow color. ``quiver`` is the arrow collection
    to initialize or update. ``cmap`` defaults to ``"viridis"``.

    Parameters
    ----------
    quiver : matplotlib.quiver.Quiver
        Arrow collection with one entry per line segment.
    plot_current : bool, optional
        Label the plotted values as current rather than current density.
    """
    segments = lc.get_segments()
    if not segments:
        raise ValueError("The line collection must contain at least one segment")
    plotted_values = lc.get_array()
    if plotted_values is None:
        raise ValueError(
            "The line collection must have current or current-density values"
        )

    current_values = np.asarray(plotted_values, dtype=float)
    if current_values.ndim != 1 or len(current_values) != len(segments):
        raise ValueError("The line collection must have one value per segment")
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
        lc, fig, ax, cmap=plot_cmap, norm=norm, plot_current=plot_current
    )
    value_label = "Current" if plot_current else "Current density"
    value_unit = "A" if plot_current else "A/m^2"
    colorbar.set_label(f"{value_label} magnitude ({value_unit})")
    ax.set_title(f"{value_label} magnitude along edges")
    return colorbar


def update_lc_colors(
    lc: LineCollection,
    graph: circuitGraph,
    Js: Iterable[float] | None = None,
    Is: Iterable[float] | None = None,
    quiver: Quiver | None = None,
    update_norm: bool = True,
    plot_current: bool = False,
) -> list[LineCollection]:
    """Update collection colors from edge currents or current densities.

    Provide exactly one of ``Js`` or ``Is``. Currents are converted to
    densities using ``graph.calc_Js`` unless ``plot_current`` is true. In
    current mode, provide ``Is`` and the raw current values are plotted.
    If ``quiver`` is provided, also update its arrow directions and color it
    by the selected value's magnitude. When ``update_norm`` is true, recompute
    the magnitude-based color normalization.
    """
    if Js is not None:
        if Is is not None:
            raise ValueError("Provide either Js or Is, not both")
        if plot_current:
            raise ValueError("Is must be provided when plotting currents")
        current_densities = Js
    elif Is is not None:
        current_densities = Is if plot_current else graph.calc_Js(Is)
    else:
        raise ValueError("Provide either Js or Is")

    values = np.asarray(list(current_densities), dtype=float)
    edge_count = graph.graph.number_of_edges()
    if values.ndim != 1 or len(values) != edge_count:
        raise ValueError(f"Expected one current or current density per edge ({edge_count} values)")

    if quiver is None:
        lc.set_array(values)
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
    magnitudes = np.abs(values)
    directions = (ends - starts) * np.sign(values)[:, np.newaxis] * 0.3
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
    """Manage a circuit graph's current or current-density line collection.

    Parameters
    ----------
    cgraph : circuitGraph
        Circuit graph used to create the collection and convert currents.

    Attributes
    ----------
    cgraph : circuitGraph
        Read-only reference to the circuit graph.
    lc : LineCollection
        Current or current-density line collection managed by this plotter.
    quiver : Quiver | None
        Arrow collection used by the arrow plot, when initialized.
    plot_current : bool
        Whether the managed collection represents current rather than current
        density.
    """

    def __init__(self, cgraph: circuitGraph) -> None:
        self._cgraph = cgraph
        self.lc = LineCollection([])
        self.quiver: Quiver | None = None
        self.plot_current = False

    @property
    def cgraph(self) -> circuitGraph:
        """Return the circuit graph; the reference cannot be reassigned."""
        return self._cgraph

    def make_current_density_linecollection(
        self,
        Js: Iterable[float] | None = None,
        Is: Iterable[float] | None = None,
        plot_current: bool = False,
    ) -> LineCollection:
        """Create and store a collection from currents or current densities."""
        line_collection = make_current_density_linecollection(
            self.cgraph, Js=Js, Is=Is, plot_current=plot_current
        )
        self.lc = line_collection
        self.plot_current = plot_current
        return self.lc

    def update_lc_colors(
        self,
        Js: Iterable[float] | None = None,
        Is: Iterable[float] | None = None,
        update_norm: bool = False,
        plot_current: bool | None = None,
    ) -> list[LineCollection]:
        """Update colors and arrows, optionally recomputing their color norm."""
        current_mode = (
            self.plot_current if plot_current is None else plot_current
        )
        collections = update_lc_colors(
            self.lc,
            self.cgraph,
            Js=Js,
            Is=Is,
            quiver=self.quiver,
            update_norm=update_norm,
            plot_current=current_mode,
        )
        self.plot_current = current_mode
        return collections

    def plot_current_density_linecollection(
        self,
        fig: Figure,
        ax: Axes,
        cmap: str | Colormap | None = None,
        norm: Normalize | None = None,
    ) -> Colorbar:
        """Draw the stored collection on ``ax`` and return its colorbar."""
        return plot_current_density_linecollection(
            self.lc, fig, ax, cmap=cmap, norm=norm,
            plot_current=self.plot_current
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
            self.lc, fig, ax, quiver=quiver, cmap=cmap, norm=norm,
            plot_current=self.plot_current
        )