from matplotlib.collections import LineCollection
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure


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



def plot_current_density_linecollection(lc: LineCollection, fig: Figure, ax: Axes) -> Colorbar:
    """Add a current-density line collection and format its plot.

    Parameters
    ----------
    lc : LineCollection
        Line collection to add to the axes.
    fig : matplotlib.figure.Figure
        Figure used to create the colorbar.
    ax : matplotlib.axes.Axes
        Axes on which to draw the collection.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        Colorbar for the current-density values.
    """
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


def update_lc_colors(
    lc: LineCollection,
    graph: circuitGraph,
    Js: Iterable[float] | None = None,
    Is: Iterable[float] | None = None,
) -> list[LineCollection]:
    """Update collection colors from edge currents or current densities.

    Provide exactly one of ``Js`` or ``Is``. Currents are converted to
    densities using ``graph.calc_Js``.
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

    lc.set_array(js_values)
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
    """

    def __init__(self, cgraph: circuitGraph) -> None:
        self._cgraph = cgraph
        self.lc = LineCollection([])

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
    ) -> list[LineCollection]:
        """Update the stored collection colors from currents or densities."""
        return update_lc_colors(self.lc, self.cgraph, Js=Js, Is=Is)

    def plot_current_density_linecollection(self, fig: Figure, ax: Axes) -> Colorbar:
        """Draw the stored collection on ``ax`` and return its colorbar."""
        return plot_current_density_linecollection(self.lc, fig, ax)