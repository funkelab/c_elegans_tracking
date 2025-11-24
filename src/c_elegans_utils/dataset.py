import json
from pathlib import Path
from typing import Any, Optional

import funlib.persistence as fp
import networkx as nx
import numpy as np
import pandas as pd
import zarr

from .graph_attrs import NodeAttr
from .utils import _test_exists


class LatticePointsAccessor:
    """Dict-like accessor for lattice points that loads from CSV on demand."""

    def __init__(self, dataset: "Dataset"):
        self.dataset = dataset

    def __getitem__(self, time: int) -> tuple[np.ndarray, list[str]]:
        """Get lattice points and names for a specific timepoint.

        Args:
            time: The timepoint to load

        Returns:
            Tuple of (lattice_points, base_names) where:
            - lattice_points: array of shape (n_points, 2, 3)
            - base_names: list of point names in head-to-tail order
        """
        return self.dataset._load_lattice_points_from_csv(time)


def _crop_tracks(graph: nx.DiGraph, time_range: tuple[int, int]) -> nx.DiGraph:
    nodes_to_keep = [
        node
        for node, data in graph.nodes(data=True)
        if data["time"] < time_range[1] and data["time"] >= time_range[0]
    ]
    graph = graph.subgraph(nodes_to_keep).copy()
    if time_range[0] > 0:
        for node in nodes_to_keep:
            graph.nodes[node]["time"] = graph.nodes[node]["time"] - time_range[0]
    return graph


class Dataset:
    raw_group = "raw"
    seam_cell_raw_group = "seam_cell_raw"
    seg_group = "CellPose"
    manual_tracks_dir = "manual_tracks"
    seam_cell_tracks_dir = "seam_cell_tracks"
    lattice_points_dir = "lattice_points"
    lattice_points_csv_template = (
        "Seam_Cells/Hand_Annotated/Straightened/"
        "Decon_reg_{time}/straightened_lattice/straightened_lattice.csv"
    )
    seg_centers_file = "CellPoseCenters.csv"

    choices = (
        "post_twitching_neurons",
        "lin_26_0208_Pos4",
        "lin_26_0213_Pos3",
        "lin_26_0315_Pos4",
    )

    def __init__(
        self,
        name: str,
        cluster: bool = False,
        time_range: Optional[tuple[int, int]] = None,
    ) -> None:
        if name not in self.choices:
            raise ValueError(f"Dataset {name} not in valid set")
        self.name = name
        self.cluster = cluster
        self.time_range = time_range
        self.mount_path = Path("/nrs/funke") if cluster else Path("/Volumes/funke")
        self._lattice_points_cache: dict[int, tuple[np.ndarray, list[str]]] = {}
        _test_exists(self._base_path)
        _test_exists(self._zarr_file)

    @property
    def _base_path(self) -> Path:
        return self.mount_path / "data/lightsheet/shroff_c_elegans" / self.name

    @property
    def _zarr_file(self) -> Path:
        return self._base_path / "twisted.zarr"

    def _load_array(self, store: Path) -> np.ndarray:
        _test_exists(store)
        fp_array = fp.open_ds(store)
        if self.time_range:
            arr = fp_array[self.time_range[0] : self.time_range[1]]
        else:
            arr = fp_array[:]
        return arr

    def _save_array(self, store: Path, arr: np.ndarray) -> None:
        fp_array = fp.open_ds(store, mode="a")
        if self.time_range:
            fp_array[self.time_range[0] : self.time_range[1]] = arr
        else:
            fp_array[:] = arr

    def _load_lattice_points(self, store: Path) -> np.ndarray:
        _test_exists(store)
        zarray = zarr.open(store)
        if self.time_range:
            arr = zarray[self.time_range[0] : self.time_range[1]]
        else:
            arr = zarray[:]
        return arr

    def _extract_point_pairs_from_csv(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, list[str]]:
        """Extract lattice point pairs from CSV DataFrame.

        Args:
            df: DataFrame with columns: name, x_voxels, y_voxels, z_voxels

        Returns:
            Tuple of (lattice_points, base_names) where:
            - lattice_points: array of shape (n_points, 2, 3) with coordinates
              in [z, y, x] order, and sides as [right=0, left=1]
            - base_names: list of base names in order (without L/R suffix)
        """
        # Group by base name (strip L/R suffix)
        point_pairs: dict[str, dict[str, list[float]]] = {}
        for _, row in df.iterrows():
            name = str(row["name"])
            if len(name) < 2:
                continue
            base_name = name[:-1]  # Remove L/R suffix
            side = name[-1].lower()  # Extract L or R

            if base_name not in point_pairs:
                point_pairs[base_name] = {}

            # Store coordinates in [z, y, x] order to match existing format
            coords = [row["z_voxels"], row["y_voxels"], row["x_voxels"]]
            point_pairs[base_name][side] = coords

        # Filter to only complete pairs and build arrays
        complete_pairs = {
            name: coords
            for name, coords in point_pairs.items()
            if "l" in coords and "r" in coords
        }

        # Use original CSV order (preserve head-to-tail from file)
        ordered_names = []
        seen = set()
        for _, row in df.iterrows():
            name = str(row["name"])
            if len(name) < 2:
                continue
            base_name = name[:-1]
            if base_name in complete_pairs and base_name not in seen:
                ordered_names.append(base_name)
                seen.add(base_name)

        # Build output arrays
        n_points = len(ordered_names)
        lattice_points = np.zeros((n_points, 2, 3))

        for i, name in enumerate(ordered_names):
            lattice_points[i, 0, :] = complete_pairs[name]["r"]  # right = 0
            lattice_points[i, 1, :] = complete_pairs[name]["l"]  # left = 1

        return lattice_points, ordered_names

    def _load_lattice_points_from_csv(self, time: int) -> tuple[np.ndarray, list[str]]:
        """Load lattice points from CSV for a specific timepoint.

        Args:
            time: The timepoint to load

        Returns:
            Tuple of (lattice_points, base_names)
        """
        # Check cache first
        if time in self._lattice_points_cache:
            return self._lattice_points_cache[time]

        # Build CSV path
        csv_path = self._base_path / self.lattice_points_csv_template.format(time=time)
        _test_exists(csv_path)

        # Load and parse CSV
        df = pd.read_csv(csv_path)
        lattice_points, base_names = self._extract_point_pairs_from_csv(df)

        # Cache result
        self._lattice_points_cache[time] = (lattice_points, base_names)

        return lattice_points, base_names

    def _load_graph(self, json_file: Path) -> nx.DiGraph:
        _test_exists(json_file)
        with open(json_file) as f:
            json_graph = json.load(f)

        graph = nx.node_link_graph(json_graph, directed=True)
        if self.time_range is not None:
            graph = _crop_tracks(graph, self.time_range)
        return graph

    def _save_graph(self, json_file: Path, graph: nx.DiGraph) -> None:
        graph_data = nx.node_link_data(graph)

        def convert_np_types(data: Any) -> Any:
            """Recursively convert numpy types to native Python types."""

            if isinstance(data, dict):
                return {key: convert_np_types(value) for key, value in data.items()}
            elif isinstance(data, list):
                return [convert_np_types(item) for item in data]
            elif isinstance(data, np.ndarray):
                return data.tolist()  # Convert numpy arrays to Python lists
            elif isinstance(data, np.integer):
                return int(data)  # Convert numpy integers to Python int
            elif isinstance(data, np.floating):
                return float(data)  # Convert numpy floats to Python float
            else:
                return data  # Return the data as-is if it's already a native Python type

        graph_data = convert_np_types(graph_data)
        with open(json_file, "w") as f:
            json.dump(graph_data, f)

    def _load_csv(self, csv_file: Path) -> pd.DataFrame:
        _test_exists(csv_file)
        df = pd.read_csv(csv_file)
        if self.time_range is not None and NodeAttr.time in df.columns:
            df = df[df[NodeAttr.time] >= self.time_range[0]]
            df = df[df[NodeAttr.time] < self.time_range[1]]
            df[NodeAttr.time] = df[NodeAttr.time] - self.time_range[0]
        return df

    def _save_csv(self, csv_file: Path, df: pd.DataFrame) -> None:
        df.to_csv(csv_file, index=False)

    @property
    def raw(self) -> np.ndarray:
        return self._load_array(self._zarr_file / self.raw_group)

    @property
    def voxel_size(self) -> tuple[float, float, float]:
        # only include the spatial dimensions (z, y, x)
        store = self._zarr_file / self.raw_group
        _test_exists(store)
        fp_array = fp.open_ds(store)
        vs = fp_array.voxel_size
        if len(vs) == 4:
            vs = vs[1:]
        assert len(vs) == 3
        print("voxel size", vs)
        return tuple(vs)

    @property
    def seam_cell_raw(self) -> np.ndarray:
        return self._load_array(self._zarr_file / self.seam_cell_raw_group)

    @property
    def seg(self) -> np.ndarray:
        return self._load_array(self._zarr_file / self.seg_group)

    @seg.setter
    def seg(self, arr: np.ndarray) -> None:
        self._save_array(self._zarr_file / self.seg_group, arr)

    @property
    def manual_tracks(self) -> nx.DiGraph:
        return self._load_graph(self._zarr_file / self.manual_tracks_dir / "graph.json")

    @manual_tracks.setter
    def manual_tracks(self, graph: nx.DiGraph) -> None:
        self._save_graph(self._zarr_file / self.manual_tracks_dir / "graph.json", graph)

    @property
    def seam_cell_tracks(self) -> nx.DiGraph:
        return self._load_graph(
            self._zarr_file / self.seam_cell_tracks_dir / "graph.json"
        )

    @seam_cell_tracks.setter
    def seam_cell_tracks(self, graph: nx.DiGraph) -> None:
        self._save_graph(
            self._zarr_file / self.seam_cell_tracks_dir / "graph.json", graph
        )

    @property
    def lattice_points(self) -> LatticePointsAccessor:
        """Access lattice points from CSV files.

        Returns an accessor that loads lattice points on demand.
        Usage: lattice_points, names = dataset.lattice_points[time]
        """
        return LatticePointsAccessor(self)

    @property
    def seg_centers(self) -> pd.DataFrame:
        df = self._load_csv(self._zarr_file / self.seg_centers_file)
        return df

    @seg_centers.setter
    def seg_centers(self, df: pd.DataFrame) -> None:
        self._save_csv(self._zarr_file / self.seg_centers_file, df)
