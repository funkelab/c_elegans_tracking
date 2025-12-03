"""Visualize seam cell tracks in both twisted (pixel) and straightened (worm) space.

This script untwists seam cell tracks using convert_gt_track_to_worm_space and
displays them in a dual-space napari viewer.
"""

import argparse

import napari
import napari.layers
from motile_tracker.data_model import SolutionTracks
from motile_tracker.data_views.views.tree_view.tree_widget import TreeWidget
from motile_tracker.data_views.views_coordinator.tracks_viewer import TracksViewer

from c_elegans_utils import Dataset, NodeAttr
from c_elegans_utils.visualization.convert_gt_track_to_worm_space import (
    convert_graph_to_worm_space,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize seam cell tracks in twisted and straightened space"
    )
    parser.add_argument(
        "dataset",
        choices=[
            "lin_26_0208_Pos4",
            "lin_26_0213_Pos3",
            "lin_26_0315_Pos4",
            "post_twitching_neurons",
        ],
        help="Dataset to visualize",
    )
    parser.add_argument(
        "-c", "--cluster", action="store_true", help="Use cluster mount path"
    )
    parser.add_argument(
        "--time-range", nargs=2, type=int, help="Optional time range [start, end]"
    )
    parser.add_argument(
        "--skip-untwisting",
        action="store_true",
        help="Skip untwisting step (use when coordinates are already present)",
    )
    parser.add_argument(
        "-p",
        "--param",
        choices=["arc", "uniform"],
        default="arc",
        help="Parameterization: 'arc' (arc_length) or 'uniform' (default: arc)",
    )
    parser.add_argument(
        "-s",
        "--spacing",
        type=float,
        default=1.0,
        help="Spacing for uniform parameterization (default: 1.0)",
    )
    parser.add_argument(
        "-sw",
        "--surface-weight",
        type=float,
        default=None,
        help="Weight for the surface score to use in ilp",
    )
    args = parser.parse_args()

    # Map short param name to full name
    parameterization = "arc_length" if args.param == "arc" else "uniform"

    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    ds = Dataset(args.dataset, cluster=args.cluster, time_range=args.time_range)

    # Load seam cell tracks
    print("Loading seam cell tracks...")
    seam_cell_graph = ds.seam_cell_tracks

    # Remove edges for virtual seam cells (names starting with 'a' but not 'a0')
    # Virtual cells have no temporal correspondence so show as disconnected points
    virtual_nodes = {
        node
        for node, data in seam_cell_graph.nodes(data=True)
        if "name" in data
        and data["name"].lower().startswith("a")
        and not data["name"].lower().startswith("a0")
    }
    edges_to_remove = [
        (u, v)
        for u, v in seam_cell_graph.edges()
        if u in virtual_nodes or v in virtual_nodes
    ]
    seam_cell_graph.remove_edges_from(edges_to_remove)
    print(f"Disconnected {len(virtual_nodes)} virtual seam cell nodes")

    # Untwist tracks to populate worm_space_loc attribute (unless skipped)
    if args.skip_untwisting:
        print("Skipping untwisting (using existing coordinates)...")
    else:
        print(f"Untwisting seam cell tracks (parameterization={parameterization})...")
        convert_graph_to_worm_space(
            seam_cell_graph,
            ds,
            parameterization=parameterization,
            spacing=args.spacing,
            surface_weight=args.surface_weight,
        )

    # Create viewer and dual-space manager
    viewer = napari.Viewer(title="Seam Cell Tracks")
    tracks_viewer = TracksViewer(viewer)
    tree_widget = TreeWidget(tracks_viewer)
    viewer.window.add_dock_widget(tree_widget)
    solution_tracks = SolutionTracks(
        graph=seam_cell_graph, ndim=4, pos_attr=NodeAttr.worm_space_loc
    )
    tracks_viewer.tracks_list.add_tracks(solution_tracks, "seamcells")

    # Add seam cell names as properties to the points layer
    for layer in viewer.layers:
        if isinstance(layer, napari.layers.Points) and "seamcells" in layer.name:
            # Points are in the same order as nodes in the graph
            names = [
                seam_cell_graph.nodes[node].get("name", "")
                for node in seam_cell_graph.nodes
            ]
            layer.properties = {"name": names}
            layer.text = "name"

    napari.run()


if __name__ == "__main__":
    main()
