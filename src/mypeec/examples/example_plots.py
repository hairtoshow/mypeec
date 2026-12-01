"""Animate current densities on the example circuit graph.

Run with ``python -m mypeec.examples.example_plots``.
"""

import pickle
import sys
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import Event
from matplotlib.colors import Colormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button

from ..graphclasses_with_nx import circuitGraph
from ..plot_utils import LineCollection_circuitGraphPlotter


class ControlledAnimation(FuncAnimation):
    """A looping FuncAnimation with retained playback controls."""

    buttons: tuple[Button, ...]
    progress_bar: Rectangle | None

    def __init__(
        self,
        figure: Figure,
        *args,
        interval: int = 100,
        **kwargs,
    ) -> None:
        self.figure = figure
        self.interval = interval
        self.buttons = ()
        self.progress_bar = None
        super().__init__(figure, *args, interval=interval, **kwargs)

    def stop(self) -> None:
        """Pause playback without discarding the current frame."""
        if self.event_source is not None:
            self.pause()

    def play(self) -> None:
        """Resume playback."""
        if self.event_source is not None:
            self.resume()

    def replay(self) -> None:
        """Restart playback from the first frame."""
        source = self.event_source
        if source is None:
            return
        source.stop()
        self.frame_seq = self.new_frame_seq()
        if self.progress_bar is not None:
            self.progress_bar.set_width(0)
            self.figure.canvas.draw_idle()
        source.start()


def load_example_data() -> tuple[np.ndarray, circuitGraph]:
    """Load current frames and their circuit graph from packaged resources."""
    package_files = files("mypeec.examples")
    with package_files.joinpath("Is_plot.pkl").open("rb") as file:
        currents = pickle.load(file)
    with package_files.joinpath("gtracked.pkl").open("rb") as file:
        graph = pickle.load(file)

    if not isinstance(currents, np.ndarray):
        raise TypeError("The packaged current data must be a NumPy array")
    if not isinstance(graph, circuitGraph):
        raise TypeError("The packaged graph data must be a circuitGraph")
    return currents, graph


def update_frame(
    frame: int,
    plotter: LineCollection_circuitGraphPlotter,
    current_frames: np.ndarray,
    ax: Axes,
    progress_bar: Rectangle,
    frame_count: int,
) -> list[Artist]:
    """Update the plotted currents and arrows for one animation frame."""
    plotter.update_lc_colors(Is=current_frames[frame], update_norm=False)
    ax.set_title(f"Current density magnitude along edges - frame {frame}")
    progress_bar.set_width((frame + 1) / frame_count)
    quiver = plotter.quiver
    if quiver is None:
        raise RuntimeError("The plotter's arrow collection has not been initialized")
    return [plotter.lc, quiver, progress_bar]


def create_animation(
    currents: np.ndarray,
    graph: circuitGraph,
    *,
    frame_stride: int = 30,
    interval: int = 100,
    cmap: str | Colormap = "seismic",
) -> ControlledAnimation:
    """Create an animation of current density and direction on the graph."""
    if currents.ndim != 2 or currents.shape[1] != graph.graph.number_of_edges():
        raise ValueError("Current frames must contain one current per graph edge")
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")

    selected_currents = currents[::frame_stride]
    if len(selected_currents) == 0:
        raise ValueError("At least one current frame is required")

    total_frames = len(selected_currents)
    print(f"Preparing animation frames: 0/{total_frames}", file=sys.stderr, flush=True)
    current_densities = [graph.calc_Js(frame) for frame in selected_currents]
    print(
        f"Preparing animation frames: {total_frames}/{total_frames}",
        file=sys.stderr,
        flush=True,
    )
    all_current_densities = np.concatenate(current_densities)
    max_magnitude = float(np.max(np.abs(all_current_densities))) or 1.0
    norm = Normalize(vmin=0, vmax=max_magnitude)

    plotter = LineCollection_circuitGraphPlotter(graph)
    plotter.make_current_density_linecollection(Is=selected_currents[0])

    fig, ax = plt.subplots()
    plotter.plot_current_density_linecollection_with_arrows(
        fig, ax, cmap=cmap, norm=norm
    )

    fig.subplots_adjust(bottom=0.26)
    button_width = 0.12
    button_gap = 0.02
    button_left = (1 - (3 * button_width + 2 * button_gap)) / 2
    button_y = 0.085
    button_height = 0.07
    stop_ax = fig.add_axes(
        (button_left, button_y, button_width, button_height)
    )
    play_ax = fig.add_axes(
        (
            button_left + button_width + button_gap,
            button_y,
            button_width,
            button_height,
        )
    )
    replay_ax = fig.add_axes(
        (
            button_left + 2 * (button_width + button_gap),
            button_y,
            button_width,
            button_height,
        )
    )
    stop_button = Button(stop_ax, "Stop")
    play_button = Button(play_ax, "Play")
    replay_button = Button(replay_ax, "Replay")

    progress_ax = fig.add_axes((0.13, 0.05, 0.82, 0.025))
    progress_ax.set_axis_off()
    fig.text(0.04, 0.05, "Progress", va="center")
    progress_ax.add_patch(
        Rectangle((0, 0), 1, 1, facecolor="lightgray", edgecolor="gray")
    )
    progress_bar = Rectangle((0, 0), 0, 1, facecolor="tab:blue")
    progress_ax.add_patch(progress_bar)

    animation = ControlledAnimation(
        fig,
        update_frame,
        fargs=(plotter, selected_currents, ax, progress_bar, len(selected_currents)),
        frames=len(selected_currents),
        interval=interval,
        blit=False,
        repeat=True,
    )

    def stop_animation(event: Event) -> None:
        animation.stop()
        event.canvas.draw_idle()

    def play_animation(event: Event) -> None:
        animation.play()
        event.canvas.draw_idle()

    def replay_animation(event: Event) -> None:
        animation.replay()
        event.canvas.draw_idle()

    stop_button.on_clicked(stop_animation)
    play_button.on_clicked(play_animation)
    replay_button.on_clicked(replay_animation)
    animation.buttons = (stop_button, play_button, replay_button)
    animation.progress_bar = progress_bar
    return animation


def main() -> ControlledAnimation:
    """Display the current-density animation and return its animation object."""
    currents, graph = load_example_data()
    animation = create_animation(currents, graph)
    plt.show(block=True)
    return animation


if __name__ == "__main__":
    main()
