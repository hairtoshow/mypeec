from ruheli_formulas_parallelepipedal_elements import  L_Ruheli, Lpf_np, h
import numpy as np
from scipy.constants import mu_0
import networkx as nx
from typing import Hashable
import pandas as pd



def get_geom_poss_edge(ggraph:nx.Graph, edge: tuple):
    edge_data = ggraph.get_edge_data(*edge)
    if edge_data is None:
        raise ValueError(f"Edge {edge} not found in the graph.")    

    orig_edges = edge_data.get("forward_edges", [edge])
    orig_nodes = orig_edges[0]
    positions = []
    for node, orig_nodes in zip(edge, orig_nodes):
        try:
            positions.append(ggraph.nodes[node]["geom_poss"][orig_nodes])
        except KeyError:
            positions.append(ggraph.nodes[node]["pos"])
    return positions



def self_inductance_edge(ggraph: nx.Graph, edge: tuple):
    # Implementation for calculating self-inductance
    edge_data = ggraph.get_edge_data(*edge)
    if edge_data is None:
        raise ValueError(f"Edge {edge} not found in the graph.")    

    pos1, pos2 = get_geom_poss_edge(ggraph, edge)
    length = np.linalg.norm(np.array(pos2) - np.array(pos1))
    width = edge_data["width"]
    thickness = edge_data["thickness"]


    om = width / thickness if width < thickness else thickness / width

    u = length / width if width < thickness else length / thickness

    L = L_Ruheli(mu_0, u, om) * length 
    return L



def calc_inductance_edgeedge(ggraph: nx.Graph, edge1: tuple, edge2: tuple | None =None):
    if edge2 is None or edge2 == edge1:
        return self_inductance_edge(ggraph, edge1)
    else:   
        pos11, pos12 = get_geom_poss_edge(ggraph, edge1)
        pos21, pos22 = get_geom_poss_edge(ggraph, edge2)

        pos11, pos12, pos21, pos22 = [(*pos, 0) if len(pos) == 2 else pos for pos in [pos11, pos12, pos21, pos22]]

        # center1 = (np.array(pos11) + np.array(pos12)) / 2
        # center2 = (np.array(pos21) + np.array(pos22)) / 2

        delta1 = np.array(pos12) - np.array(pos11)
        delta2 = np.array(pos22) - np.array(pos21)

        length1 = np.linalg.norm(delta1)
        length2 = np.linalg.norm(delta2)

        if length1 == 0 or length2 == 0:
            raise ValueError("Edge segments must have nonzero length.")

        cosine = np.dot(delta1, delta2) / (length1 * length2)
        parallel = np.isclose(abs(cosine), 1.0, atol=1e-8)
        orthogonal = np.isclose(cosine, 0.0, atol=1e-8)
        if orthogonal:
            return 0

        if not parallel:
            raise NotImplementedError(
            "Inductance is implemented only for parallel or orthogonal edges."
            )

        # Build R such that R @ e_z points along edge1, then rotate into
        # the local frame where edge1 is aligned with z.
        direction = delta1 / length1

        if np.isclose(abs(direction[0]), 1.0, atol=1e-8):
            # Edge 1 is parallel to the x-axis.
            if direction[0] > 0:
                R = np.array([
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                ])
            else:
                R = np.array([
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                ])
        elif np.isclose(abs(direction[1]), 1.0, atol=1e-8):
            # Edge 1 is parallel to the y-axis.
            if direction[1] > 0:
                R = np.array([
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, -1.0, 0.0],
                ])
            else:
                R = np.array([
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0],
                ])
        else:
            raise ValueError("Edge 1 must be parallel to the x- or y-axis.")

        delta_c = np.array(pos21) - np.array(pos11)
        delta_c_rotated = np.linalg.inv(R) @ delta_c



        # Continue with the rest of the inductance calculation  

        mask = len(set(edge1).union(set(edge2))) == 3
        return Lpf_np(mu_0, length1, length2, delta_c_rotated[2], delta_c_rotated[0], delta_c_rotated[1], touching=mask, on_overlap="raise")





def retrieve_attributedicts(ggraph:nx.Graph, edges:list[tuple[Hashable, Hashable]] | None=None):
    df_nodes = pd.DataFrame([{"node":node, **data} for node, data in ggraph.nodes(data=True)]).set_index("node")
    df_edges = pd.DataFrame([{"edge":(u,v) , **data} for u, v, data in ggraph.edges(data=True)]).set_index("edge") \
        if edges is None else\
          pd.DataFrame([{"edge":(u,v) , **data} for u, v, data in ggraph.edges(data=True) if (u,v) in edges]).set_index("edge")

    return df_nodes, df_edges 

def edge_positions(row, df_nodes:pd.DataFrame):
    edge = row.name
    forward_edges = row.get("forward_edges")
    orig_nodes = forward_edges[0] if forward_edges else edge

    positions = []
    for node, orig_node in zip(edge, orig_nodes):
        node_data = df_nodes.loc[node]
        geom_poss = node_data.get("geom_poss")

        if isinstance(geom_poss, dict) and orig_node in geom_poss:
            positions.append(geom_poss[orig_node])
        else:
            positions.append(node_data["pos"])

    return pd.Series(positions, index=["pos1", "pos2"])


def get_geom_poss(df_nodes:pd.DataFrame, df_edges:pd.DataFrame):
    return df_edges.apply(lambda row: edge_positions(row, df_nodes), axis=1)


def self_inductance(df_edges: pd.DataFrame, df_pos: pd.DataFrame):
    edges = list(df_edges.index)

    if isinstance(df_pos, pd.DataFrame):
        position_pairs = df_pos.loc[edges, ["pos1", "pos2"]].to_numpy()
    else:
        position_pairs = np.asarray([df_pos[edge] for edge in edges], dtype=float)

    positions = np.asarray(position_pairs.tolist(), dtype=float)
    lengths = np.linalg.norm(positions[:, 1] - positions[:, 0], axis=1)

    widths = df_edges.loc[edges, "width"].to_numpy(dtype=float)
    thicknesses = df_edges.loc[edges, "thickness"].to_numpy(dtype=float)

    smaller_dimension = np.minimum(widths, thicknesses)
    larger_dimension = np.maximum(widths, thicknesses)

    values = L_Ruheli(
        mu_0,
        lengths / smaller_dimension,
        smaller_dimension / larger_dimension,
    ) * lengths

    return pd.Series(np.asarray(values), index=edges, name="self_inductance")


rotation_by_direction = {
    0: np.array([
        [0.0, 0.0,  -1.0],
        [0.0, 1.0,  0.0],
        [1.0, 0.0, 0.0],
    ]),
    1: np.array([
        [1.0,  0.0, 0.0],
        [0.0,  0.0, -1.0],
        [0.0, 1.0, 0.0],
    ]),
    2: np.eye(3),
}






def calc_inductance(
    df_edges: pd.DataFrame,
    df_pos: pd.DataFrame,
) -> np.ndarray:
    edges = list(df_edges.index)
    position_pairs = df_pos.loc[edges, ["pos1", "pos2"]].to_numpy()

    

    # Convert 2D positions to 3D.
    positions = np.asarray(
        [
            [
                np.pad(np.asarray(pos, dtype=float), (0, 3 - len(pos)))
                for pos in pair
            ]
            for pair in position_pairs
        ],
        dtype=float,
    )


    starts = positions[:, 0]
    deltas = positions[:, 1] - starts
    lengths = np.linalg.norm(deltas, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Edge segments must have nonzero length.")

    directions = deltas / lengths[:, None]
    cosines = directions @ directions.T

    n = len(edges)
    result = np.zeros((n, n), dtype=float)

    # Fill the diagonal with self-inductances.
    self_values = self_inductance(df_edges.loc[edges], df_pos.loc[edges])
    result[np.diag_indices(n)] = self_values.to_numpy(dtype=float)

    # Classify axis-aligned edges by their dominant direction component.
    edge_axis = np.argmax(np.abs(directions), axis=1)
    axis_aligned = np.isclose(
        np.max(np.abs(directions), axis=1), 1.0, atol=1e-8
    )

    parallel_x = axis_aligned & (edge_axis == 0)
    parallel_y = axis_aligned & (edge_axis == 1)
    parallel_z = axis_aligned & (edge_axis == 2)

    # Parallel pairs use Lpf_np; orthogonal pairs have zero mutual inductance.
    parallel = np.isclose(cosines, 1.0, atol=1e-8)
    antiparallel = np.isclose(cosines, -1.0, atol=1e-8)

    
    orthogonal = np.isclose(cosines, 0.0, atol=1e-8)
    axis_aligned_pair = axis_aligned[:, None] & axis_aligned[None, :]
    invalid = np.triu(
        ~(axis_aligned_pair & (parallel | antiparallel | orthogonal)),
        k=1,
    )
    if np.any(invalid):
        raise NotImplementedError(
            "Inductance is implemented only for parallel or orthogonal edges."
        )

    
    displacements = starts[None, :, :] - starts[:, None, :]
    
    lks = np.broadcast_to(lengths[:, None], (len(lengths), len(lengths)))
    lms = np.broadcast_to(lengths[None,:], (len(lengths), len(lengths)))


    for axis, axis_parallel in enumerate((parallel_x, parallel_y, parallel_z)):
        direction_pairs = np.triu(axis_parallel[:, None] & (parallel | antiparallel), k=1).astype(bool)
        pair_rows, pair_cols = np.where(direction_pairs)
        displacements[pair_rows, pair_cols, axis] += (
            np.minimum(deltas[pair_cols, axis], 0)
            - np.minimum(deltas[pair_rows, axis], 0)
        )

        rotated = np.tensordot(
            displacements[direction_pairs], rotation_by_direction[axis],  (1,1))

        result[direction_pairs] = Lpf_np(mu_0,
                                         lks[direction_pairs], 
                                         lms[direction_pairs],
                                         rotated[:,2],
                                         rotated[:,0],
                                         rotated[:,1],
                                         on_overlap="raise"
                                         )

        result[pair_cols, pair_rows] = result[pair_rows, pair_cols]


    result[antiparallel] *=-1


    return result

