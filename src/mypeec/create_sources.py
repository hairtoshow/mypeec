from .graphclasses_with_nx import circuitGraph
from sympy import lambdify, Expr

from typing import Hashable, Callable


import numpy as np




def augment_cgraph_Vedge(gc:circuitGraph, edge: tuple[Hashable, Hashable], inplace:bool = False):
    """Augment a circuit graph with a voltage source along a specified edge.

    Parameters
    ----------
    gc : circuitGraph
        The original circuit graph to be augmented.
    edge : tuple[Hashable, Hashable]
        The edge (as a tuple of node identifiers) along which the voltage source is to be added.
    inplace : bool, optional
        If True, modify the original graph in place. If False, return a new graph.
    Returns
    -------
    circuitGraph
        A new circuit graph with the voltage source added along the specified edge.
    """
    # Create a copy of the original graph to avoid modifying it directly if inplace is False
    new_gc = gc.screenshot() if not inplace else gc

    for u in edge:
        assert u in new_gc.graph.nodes(), f"Node {u} not found in the graph."

    if edge not in new_gc.graph.edges():
        new_gc.add_edge(*edge, [0,0])  # Add the edge if it doesn't exist

    new_gc.set_Vconstraint_edge(edge)

    
    return new_gc




def make_Idots_symbolic_func(gcirc:circuitGraph, node_in: Hashable, nodeout:Hashable, grounded_node: Hashable, Iexpr: Expr, symbols: tuple):

    Idot_expr = Iexpr.diff(symbols[0])
    lambdified_Idot = lambdify(symbols, Idot_expr, modules="numpy")


    ind_in = list(gcirc.graph.nodes()).index(node_in)
    ind_out = list(gcirc.graph.nodes()).index(nodeout)
    ind_ground = list(gcirc.graph.nodes()).index(grounded_node)

    I_constraints = np.zeros(gcirc.graph.number_of_nodes())
    I_constraints[ind_in] = 1
    I_constraints[ind_out] = -1
    I_constraints = I_constraints[[*range(0, ind_ground), *range(ind_ground+1, gcirc.graph.number_of_nodes())]]

    def func(t, *args):
        return lambdified_Idot(t, *args) * I_constraints

    return func









def make_Vs_from_callable_or_constant(augmented_gc:circuitGraph, nodeV: Hashable, nodeGround: Hashable, Vexpr: Callable | np.number | float):
    """Build an edge-space voltage-source vector from a callable or constant.

    Parameters
    ----------
    augmented_gc : circuitGraph
        Circuit graph containing the voltage-source edge ``(nodeV, nodeGround)``.
        This function assumes that the graph has been augmented with a voltage source along the specified edge, for instance by means of augment_cgraph_Vedge()
        No check is performed that the graph physics matrices have actually been set to 0 for this edge.
    nodeV : Hashable
        Node of the voltage-source edge which is set at the prescribed voltage.
    nodeGround : Hashable
        First node of the voltage-source edge.
    Vexpr : Callable or numpy.number or float
        Voltage value, either a scalar constant or a callable accepting ``t`` and
        optional positional arguments.

    Returns
    -------
    callable or numpy.ndarray
        For a callable ``Vexpr``, returns ``Vs(t, *args)``. Otherwise, returns
        the constant voltage-source vector. In either case, the vector has one
        entry per graph edge, with the voltage assigned to the specified edge.

    Raises
    ------
    ValueError
        If the voltage-source edge is not present in ``augmented_gc``.
    """
    artificial_edge = (nodeGround, nodeV)



    ind_V = list(augmented_gc.get_edges()).index(artificial_edge)

    constraint_edges = augmented_gc.get_is_Vconstraint()

    if constraint_edges[ind_V]:
        c = constraint_edges
        ctype = "pure_constraint"
    else:
        c = ~constraint_edges
        ctype = "physical"

    nVc = np.sum(c.astype(int))
    V_constraints = np.zeros(nVc)
    V_constraints[np.arange(0,c.shape[0])[c]==ind_V] = 1
    

    if isinstance(Vexpr, Callable):
        def Vs(t, *args):
            return Vexpr(t, *args) * V_constraints
        result =  Vs
    else:
        result =  Vexpr * V_constraints

    return {"type": ctype, "constraint": result}
    
