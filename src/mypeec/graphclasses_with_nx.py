import networkx as nx
import numpy as np
from .inductionclasses import makeJcells, getGridInductances, getGridResistances, getSquaregridCell


import matplotlib.pyplot as plt

from typing import Union, Iterable
from numpy.typing import ArrayLike, NDArray


from typing import Callable, TypeVar, ParamSpec,Hashable , Required
from functools import wraps
from copy import deepcopy

from networkx import NetworkXNotImplemented
from .graphclasses import find_in_sorted_list
from .miscellanea import block_diag, null_space, copy_signature

from typing import Protocol, overload




_EMPTY = object()

class edges_func(Protocol):
    def __call__(self, J:ArrayLike, B:ArrayLike, T:ArrayLike, normals:ArrayLike) -> np.ndarray :
        ...

class Graph_with_EdgeEdge_directed:
    graph: nx.DiGraph
    matlist: list[NDArray]

    def __init__(self, g:nx.DiGraph, mats:list[np.ndarray] | np.ndarray):
        
        if type(mats) == np.ndarray:
            if len(mats.shape) == 2:
                self.matlist = [mats]
        elif type(mats) == list:
            self.matlist = mats
        else:
            raise TypeError("expected list of NDarrays or NDarray")

        for mat in self.matlist:
            assert len(mat.shape) >= 2, "expected 2D or more matrix"
            assert mat.shape[0] == mat.shape[1], f"expected square matrix (got{mat.shape[0]},{mat.shape[1]})"
            assert mat.shape[0] == g.number_of_edges(), f"matrix size ({mat.shape[0]}) should equal the number of edges ({g.number_of_edges})"

        self.graph = g


    def screenshot(self):
        return deepcopy(self)

    def apply_nodes_mapping(self, mapping:dict):

        self.graph, correspondance =  relabel_nodes_with_edge_correspondance_directed(self.graph, mapping)
        for i, mat in enumerate(self.matlist):
            self.matlist[i] = mat[correspondance][:,correspondance]

    def add_edge(self, u, v, matlines:list[float | ArrayLike] = []): 
        """
        matlines is either a list of items to be added to each matrix. Every item can be a scalar -> added on the diagonal, other entries in line and column fille dwith zeros; row of shape (newshape, ): added as a row and column intersecting at the new entry index. Symmetric matrices are assumed

        """
        oldlist = list(self.graph.edges)
        self.graph.add_edge(u,v)
        correspondance = [tryindex(edge,  oldlist, -1) for edge in self.graph.edges]

        for i, mat in enumerate(self.matlist):
            if not matlines:
                line = 0
            else:
                line = matlines[i]
            if np.isscalar(line):
                self.matlist[i] = np.asarray(block_diag(mat, line))
            else:
                newline = np.asarray(matlines[i]).flatten()
                assert newline.shape == (mat.shape[0], ), f"expected line of shape {(mat.shape[0], )}"
                self.matlist[i] = np.asarray(np.block([[mat, newline[:-1]],[newline]]))
                
            self.matlist[i] = self.matlist[i][correspondance][:,correspondance]


    def remove_edge(self, u, v): 
            oldlist = list(self.graph.edges)
            self.graph.remove_edge(u,v)
            correspondance = [tryindex(edge,  oldlist, -1) for edge in self.graph.edges]
    
            for i, mat in enumerate(self.matlist):
                    
                self.matlist[i] = mat[correspondance][:,correspondance]

    def set_edge_attributes(self, edges=None, attributelist=None, attributenames=None):
        if edges is None:
            edges = self.graph.edges()
        try:
            assert isinstance(edges, dict)
            nx.set_edge_attributes(self.graph, edges)
        except (AssertionError,TypeError):
            if np.ndim(attributelist) == 0: 
                attributelist = [attributelist]*len(edges)
            else:
                assert len(edges) == len(attributelist) 
            try:
                nx.set_edge_attributes(self.graph, {e:att for e, att in zip(edges, attributelist)}) # type: ignore
            except (TypeError,ValueError):
                if type(attributenames) == str:
                    nx.set_edge_attributes(self.graph, {e:{attributenames:att} for e, att in zip(edges, attributelist)}) 
                else:
                    assert len(attributenames) == len(attributelist)
                    nx.set_edge_attributes(self.graph, {e:{attname:att} for e, att, attname in zip(edges, attributelist, attributenames)})


    def set_node_attributes(self, nodes=None, attributelist=None, attributenames=None):
            if nodes is None:
                nodes = self.graph.nodes()
            try:
                assert isinstance(nodes, dict)
                nx.set_node_attributes(self.graph, nodes)
            except (AssertionError,TypeError):
                if np.ndim(attributelist) == 0:
                    attributelist = [attributelist]*len(nodes)
                else:
                    assert len(nodes) == len(attributelist)
                try:
                    nx.set_node_attributes(self.graph, {e:att for e, att in zip(nodes, attributelist)}) 
                except (TypeError,ValueError):
                    if type(attributenames) == str:
                        nx.set_node_attributes(self.graph, {e:{attributenames:att} for e, att in zip(nodes, attributelist)}) 
                    else:
                        assert len(attributenames) == len(attributelist)
                        nx.set_node_attributes(self.graph, {e:{attname:att} for e, att, attname in zip(nodes, attributelist, attributenames)})


    


    def aufbau_nodes(self):
        mapping = {node:i for i, node in enumerate(self.graph.nodes)}
        self.apply_nodes_mapping(mapping)
        return mapping


    @copy_signature(nx.classes.reportviews.OutEdgeView.__call__)
    def get_edges(self, *args, **kwargs):
        return self.graph.edges(*args, **kwargs)

    @copy_signature(nx.classes.reportviews.NodeView.__call__)
    def get_nodes(self, *args, **kwargs):
        return self.graph.nodes(*args, **kwargs)

    def get_edges_with_attribute(self, attname:str, attvalue=..., returndata:bool=False):
        returnlist = []
        for u,v, data in self.graph.edges(data=True):
            try:
                att = data[attname]
                if attvalue is ... or att == attvalue:
                    returnlist.append((u,v,data)) if returndata else returnlist.append((u,v))
            except KeyError:
                continue

        return returnlist
      

    def update_edges_matrix(self, submatrix:ArrayLike, edges:list[tuple[Hashable, Hashable]], index:int=0):
        selfedges = list(self.get_edges())
        indices = [selfedges.index(ed) for ed in edges]

        self.matlist[index][np.ix_(indices, indices)] = submatrix 



    def add_edges_from(self,*args, **kwargs):
        raise NotImplementedError
    # def remove_edge(self, *args, **kwargs):
    #     raise NotImplementedError
    def remove_edges_from(self, *args, **kwargs):
        raise NotImplementedError
    def add_node(self, n):
        self.graph.add_node(n) 
    def remove_node(n):
        raise NotImplementedError
    def clear(self):
        self.graph.clear()
        self.matlist = [np.empty(0)] * len(self.matlist)
    def clear_edges(self):
        self.graph.clear_edges()
        self.matlist = [np.empty(0)] * len(self.matlist)
    def update(self):
        raise NotImplementedError


def extend_mapping(graph:nx.Graph | nx.DiGraph, mapping:dict, equivalence = False):
    extended = mapping
    if equivalence:
        for node in graph.nodes():
            if node not in mapping.keys():
                if node not in mapping.values():
                    extended[node] = node
        for key, value in extended.items():
            if key!=value:
                mapping[value] = key
    else:
        for node in graph.nodes():
            if node not in mapping.keys():
                extended[node] = node

    return extended






def get_equivalence_relationship_from_nodes_mapping(mapping:dict | Callable[[Hashable], Hashable]):
    if isinstance(mapping, dict):
        def funcd(u,v):
            try:
                return v == mapping[u]
            except KeyError:
                try:
                    return u == mapping[v]
                except KeyError:
                    return False
        return funcd
    else:
        def funcc(u,v):
            return mapping(u) == v or mapping(v) == u
        return funcc 


def make_connectionsSaving_edges_data_func(G: nx.Graph | nx.DiGraph):
    def edge_data(B,C):
        
        forward_edges = []
        backward_edges = []


        for u,v in nx.edge_boundary(G, B, C):
            try:
                forward_edges += G[u][v]["forward_edges"]
            except KeyError:
                forward_edges.append((u,v))

        for u,v in nx.edge_boundary(G, C, B):
            try:
                backward_edges += G[u][v]["backward_edges"]
            except KeyError:
                backward_edges.append((u,v))

        return {
            "forward_edges":forward_edges,
            "backward_edges":backward_edges
        }   
    
    return edge_data             



def make_posSaving_nodes_data_func(G: nx.Graph | nx.DiGraph, keep_subgraph_data:bool=False):
    def node_data(B):
        H = G.subgraph(B)

        
        geom_poss = {}
        for n in B:
            try:
                geom_poss = geom_poss | G.nodes[n]["geom_poss"]
            except KeyError:
                geom_poss[n] = G.nodes[n]["pos"]

        ndata = {
            "geom_poss": geom_poss,
            "pos": np.mean(list(geom_poss.values()), axis=0)
        }
        if keep_subgraph_data: 
            ndata = ndata | {
            "graph": H,
            "nnodes": len(B),
            "nedges": H.number_of_edges(),
            "density": nx.density(H)
            }
        return ndata
    return node_data


def get_SetByElem_representer(mapping:dict):
    def relabel_func(frozenset_node):
        try:
            return mapping[next(iter(frozenset_node)) ]
        except KeyError:
            return next(iter(frozenset_node))
    return relabel_func






from matplotlib import colors as mcolors
from typing import cast



from typing import TypedDict

from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

from typing import TypedDict


from .miscellanea import coordincrement, tryindex


class circuitGraph(Graph_with_EdgeEdge_directed):
    def __init__(self, g:nx.DiGraph, geom_Lmat:ArrayLike, geom_Bmat:ArrayLike): #geom_Rmat and geom_Lmat should only result from geometric factors such as cells sizes, not material properties such as resistivity
        super().__init__(g, [np.asarray(geom_Lmat), np.asarray(geom_Bmat)])

    def update_resistance(self, rhofunc:edges_func, Is:ArrayLike | None = None, Bs:ArrayLike | None = None, Ts: ArrayLike | None = None, material: str | None =None, add_self_field=True, rhoprime_func: edges_func| None =None):
        """
        Parameters
        --------------
        rhofunc:
             Function providing the resistivity of the cells. Should have signature ''rhofunc(I:float or NDArray, B:float or NDArray, T:float or NDArray) -> float or NDarray''
        NDArray arguments should have the same shape as np.asarray(list(self.graph.edges)).

        Is: 
            cell currents OF ALL GRAPH
        Bs: 
            values of B-field in cells OF ALL GRAPH
        Ts: 
            values of T in cells OF ALL GRAPH
        normals:
            directions of normal vector relevant to the cells (for instance, c-axis of REBCO)
        """
        selectedges=[]
        if material is None:
            selectedges = [i for i, edge in enumerate(self.graph.edges())]
        else:
            material_attributes = nx.get_edge_attributes(self.graph, "material")
            selectedges = [i for i, edge in enumerate(self.graph.edges()) if material_attributes.get(edge, None) == material]

        widths = np.array(list(nx.get_edge_attributes(self.graph, "width").values()))[selectedges]
        thicknesses = np.array(list(nx.get_edge_attributes(self.graph, "thickness").values()))[selectedges]
        lengths = np.array(list(nx.get_edge_attributes(self.graph, "length").values()))[selectedges]
        
        # computing self-B and selecting edges for the input material
        self_Bs = None
        if Is is None:
            Is = 0
        if not np.isscalar(Is):
            Is = np.array(Is)[selectedges]
            if add_self_field:
                self_Bs = np.tensordot(self.get_Bmat()[selectedges][:,selectedges], Is, axes=([1],[0]))

        if Bs is None:
            Bs=0
        if self_Bs is not None:
            Bs += self_Bs
        if not np.isscalar(Bs):
            Bs = np.array(Bs)[selectedges]

        if Ts is None:
            Ts = 0 
        if not np.isscalar(Ts):
            Ts = np.array(Ts)[selectedges]
        
        Js = Is/(widths * thicknesses)

        normals = np.array(list(nx.get_edge_attributes(self.graph, "normal").values()))
        
        rhos = rhofunc(Js, Bs, Ts, normals)
        self.set_edge_attributes([edge for i, edge in enumerate(list(self.graph.edges())) if i in selectedges], rhos, "rho")

        # if rhoprime_func is not None:
        #     drho_dI = rhoprime_func(Js, Bs, Ts, normals)*Is/Js
        #     self.set_edge_attributes([edge for i, edge in enumerate(list(self.graph.edges())) if i in selectedges], drho_dI, "drho_dI")
        # else:
        #     self.set_edge_attributes([edge for i, edge in enumerate(list(self.graph.edges())) if i in selectedges], 0, "drho_dI")
        
        
        

    def get_cycles(self):
        try:
            return nx.cycle_basis(self.graph)
        except NetworkXNotImplemented:
            return nx.cycle_basis(self.graph.to_undirected())

    def get_incidence(self):
        return nx.incidence_matrix(self.graph, oriented = True).toarray()

    def get_KVL_mat(self):
        listedges = list(self.graph.edges)
        cycles = self.get_cycles()

        KVL_mat = np.zeros((len(cycles), len(listedges)))
        for icycle, cycle in enumerate(cycles):
            for edge in list[tuple](zip(cycle, cycle[1:] + [cycle[0]])):
                direction = 1
                index = tryindex(edge, listedges, None)
                if index is None:
                    index = tryindex(edge[::-1], listedges, None)
                    direction = -1
                if index is None:
                    raise RuntimeError("edge not found")
                KVL_mat[icycle,index] = direction

        return KVL_mat

    
    def get_KCL_mat(self): #columns (along axis 1) of the returned matrix are such that they obey sum(currents) = 0 at every node
        matrix = nx.incidence_matrix(self.graph, oriented = True).toarray()
        return null_space(matrix)

    def get_is_Vconstraint(self) -> np.ndarray:
        return np.array([d.setdefault("Vconstraint", False) for u,v,d in self.graph.edges(data=True)] )

   
    def get_Bmat(self):
        return self.matlist[1]
    # def get_L(self):
    #     return self.matlist[0]
    def get_L(self, select_physical=True):
        if not select_physical:
            return self.matlist[0]
        else:
            physical = ~self.get_is_Vconstraint()
            howmanyphysical = np.sum(physical.astype(int))
            # Lmat = np.zeros_like(self.matlist[0])
            # Lmat[:howmanyphysical, :howmanyphysical] = 
            return self.matlist[0][np.ix_(physical, physical)] 

    def get_R(self, select_physical=True):
        
        Rs = [d["rho"]*d["length"]/(d["thickness"]*d["width"]) if not d.setdefault("Vconstraint", False) else 0 for u,v, d in self.graph.edges(data=True)]
        
        if select_physical:
            physical = ~self.get_is_Vconstraint()
            howmanyphysical = np.sum(physical.astype(int))
            # Rs = np.concatenate([np.array(Rs)[physical], np.zeros(len(Rs) - howmanyphysical)])
            Rs = np.array(Rs)[physical]
        
        return np.diag(Rs)

    
    def set_Vconstraint_edge(self, edge:tuple[Hashable, Hashable], isVconstraint:bool=True):
        self.set_edge_attributes([edge], [isVconstraint], ["Vconstraint"])
        # edgeind = list(self.graph.edges()).index(edge)
        # for mat in self.matlist:
        #     mat[edgeind] = 0
        #     mat[:,edgeind] = 0

    def calc_Js(self, Is:Iterable[float | np.number]) -> list:
        return [c/(attr["thickness"]*attr["width"]) for c, (u,v,attr) in zip(Is, self.graph.edges(data=True))]
        

    def drawgraph(self):
        pos = nx.get_node_attributes(self.graph, "pos")
        nx.draw_networkx(self.graph, with_labels=True, pos = pos)

    def draw_currents(self, currents, scale=None, ax=None, quiver = None, **style_kwargs):

        pos = nx.get_node_attributes(self.graph, "pos")
        edgeslist = self.graph.edges

        assert len(currents) == len(edgeslist), f"number of current values ({len(currents)}) should be equal to th number of edges ({len(edgeslist)}) "
        
        poscenters =  [np.mean([pos[edge[1]], pos[edge[0]]], axis = 0) for edge in edgeslist]
        def get_posdirs(ax):
            posdiffs_data = []

            posdiffs_data = np.transpose([pos[edge[1]] - coordincrement(pos[edge[0]]) for edge in edgeslist])
            posdiffs = ax.transData.get_affine().get_matrix()[:2,:2] @ np.transpose([pos[edge[1]] - coordincrement(pos[edge[0]]) for edge in edgeslist]) 
            return posdiffs/np.linalg.norm(posdiffs, axis = 0), posdiffs_data

        if not style_kwargs:
            style_kwargs = {"style":"length"}

        #decide wheter to plot current densities or the cells currents
        plot_Js=False
        try:
            plot_Js = style_kwargs["plot_Js"]
        except KeyError:
            pass

        if plot_Js:
            currents = self.calc_Js(currents)#[c/(attr["thickness"]*attr["width"]) for c, (u,v,attr) in zip(currents, self.graph.edges(data=True))]

        if quiver is not None:
            ax = quiver.axes
            posdirs_T_display, _ = get_posdirs(ax)
        else:
            if ax is None:
                ax = plt.gca()
            if style_kwargs["style"]=="length":
                posdirs_T_display , posdiffs = get_posdirs(ax)
                scale = np.mean(np.abs(currents))/np.mean(np.linalg.norm(posdiffs, axis=0)) if scale is None else scale
                quiver = ax.quiver(*np.transpose(poscenters), 0, 0,  scale=scale, pivot="middle")
            elif style_kwargs["style"]=="color":
                try:
                    crange = list(style_kwargs["crange"])
                    assert len(crange) ==2
                    crange_float = [float(c) for c  in crange]          
                    norm = mcolors.Normalize(vmin=crange_float[0], vmax = crange_float[1])
                except KeyError:
                    norm = None
                posdirs_T_display, posdiffs = get_posdirs(ax)
                scale = 1/np.mean(np.linalg.norm(posdiffs, axis=0)) if scale is None else scale
                quiver = ax.quiver(*np.transpose(poscenters), 0, 0,  currents, cmap="viridis", scale=scale,  norm=norm, pivot="middle")
            else:
                raise ValueError("'style' should be set to 'length' or 'color'")


    

        if style_kwargs["style"] == "length":
            UVdata = np.array(currents) * posdirs_T_display
            quiver.set_UVC(*UVdata)
        elif style_kwargs["style"] =="color":
            UVdata = np.sign(currents) * posdirs_T_display
            quiver.set_UVC(UVdata[0], UVdata[1], currents)

        return quiver

@overload
def compose_trackedgraphs(G: circuitGraph,H:circuitGraph) -> circuitGraph: ...

@overload
def compose_trackedgraphs(G: Graph_with_EdgeEdge_directed,H:Graph_with_EdgeEdge_directed) -> Graph_with_EdgeEdge_directed: ...


def compose_trackedgraphs(G: Graph_with_EdgeEdge_directed,H:Graph_with_EdgeEdge_directed) -> Graph_with_EdgeEdge_directed:
    if any(np.diff(sorted(list(G.graph.nodes))) > 1):
        G.aufbau_nodes()
    if any(np.diff(sorted(list(H.graph.nodes))) > 1):
        H.aufbau_nodes()
    if set(list(G.graph.nodes)).intersection(set(list(H.graph.nodes))) != set():
        nHnodes = H.graph.number_of_nodes()
        G.apply_nodes_mapping({node: node + nHnodes for node in G.graph.nodes })

    newgraph, corr = G_H_compose_with_edgetracking_directed(G.graph,H.graph)

    assert len(G.matlist) == len(H.matlist)
    newmatlist = [np.array(block_diag_fortensor(matG, matH))[corr][:,corr] for matG, matH in zip(G.matlist, H.matlist) ]

    if isinstance(G, circuitGraph) and isinstance(H, circuitGraph):
        return circuitGraph(newgraph, newmatlist[0], newmatlist[1])
    
    return Graph_with_EdgeEdge_directed(newgraph, newmatlist)



def map_edge_directed(e, nodes_mapping):
    newnodes = list(e)
    for i, eend in enumerate(e):
        try:
            newnodes[i] = nodes_mapping(eend)
        except TypeError:
            try: newnodes[i] = nodes_mapping[eend]
            except KeyError:
                pass

    return tuple(newnodes)






def relabel_nodes_with_edge_correspondance_directed(G, nodes_mapping: dict):

    old_edges = list(G.edges)
    G = nx.relabel_nodes(G, nodes_mapping)
    G.remove_edges_from(nx.selfloop_edges(G))

    old_edges_relabelled = [map_edge_directed(e, nodes_mapping) for e in old_edges]

    new_edges = list(G.edges)
    correspondance = [old_edges_relabelled.index(edge) for edge in new_edges]


    return G, correspondance


    

# def relabel_nodes_with_edge_correspondance_directed(G, nodes_mapping):
#     old_edges = list(G.edges)
#     G = nx.relabel_nodes(G, nodes_mapping)
#     G.remove_edges_from(nx.selfloop_edges(G))

#     old_edges_relabelled = [map_edge_directed(e, nodes_mapping) for e in old_edges]

#     new_edges = list(G.edges)
#     correspondance = [old_edges_relabelled.index(edge) for edge in new_edges]


#     return G, correspondance


def G_H_compose_with_edgetracking_directed(G, H=None, nodes_mapping: dict | Callable[[Hashable], Hashable]={}):
    
    old_edgesG = list(G.edges)
    old_edgesH = []
    if H is not None:
        assert set(H.nodes).intersection(set(G.nodes)) ==  set(), f"{set(H.nodes).intersection(set(G.nodes))} shared nodes (G and H nodes should be different)"
        G = nx.compose(G, H)
        old_edgesH = list(H.edges)
    
    old_edges = old_edgesG + old_edgesH

    # correspondanceG = [tryindex(edge, old_edgesG) for edge in  old_edges]
    # correspondanceH = [tryindex(edge, old_edgesH) for edge in  old_edges]
        
    G = nx.relabel_nodes(G, nodes_mapping) #type: ignore
    G.remove_edges_from(nx.selfloop_edges(G))
    old_edges_relabelled = [map_edge_directed(e, nodes_mapping) for e in old_edges]

    new_edges = list(G.edges)
    correspondance = [old_edges_relabelled.index(edge) for edge in new_edges]


    return G, correspondance # , correspondanceG, correspondanceH



@overload
def contract_nodes_keeping_geometry(Gsource:circuitGraph, mappings:list[dict]) -> circuitGraph: ...

@overload
def contract_nodes_keeping_geometry(Gsource:Graph_with_EdgeEdge_directed, mappings:list[dict]) -> Graph_with_EdgeEdge_directed: ...

def contract_nodes_keeping_geometry(Gsource:Graph_with_EdgeEdge_directed, mappings:list[dict]) -> Graph_with_EdgeEdge_directed:
    Gdest = Gsource.screenshot()
    quotient = Gdest.graph
    for mapping in mappings:
        Gdest.apply_nodes_mapping(mapping)
        eq_func = get_equivalence_relationship_from_nodes_mapping(mapping)
        quotient = nx.quotient_graph(quotient, eq_func, 
                                    node_data=make_posSaving_nodes_data_func(quotient),
                                    edge_data=make_connectionsSaving_edges_data_func(quotient)
                                    )
        quotient = nx.relabel_nodes(quotient, get_SetByElem_representer(mapping)) #type: ignore
    for name in ["pos", "geom_poss"]:
        values_dict = nx.get_node_attributes(quotient, name)
        nx.set_node_attributes(Gdest.graph, {u: {name:value} for u, value in values_dict.items()})
        #Gdest.set_node_attributes(list(values_dict.keys()), list(values_dict.values()) , attributenames=name)
    for name in ["forward_edges", "backward_edges"]:
        values_dict = nx.get_edge_attributes(quotient, name, )
        nx.set_edge_attributes(Gdest.graph, {(u,v): {name:value} for (u,v) , value in values_dict.items()})#Gdest.set_edge_attributes(list(values_dict.keys()), list(values_dict.values()), attributenames=name)

    if isinstance(Gdest, circuitGraph):
        return circuitGraph(Gdest.graph, Gdest.get_L(), Gdest.get_Bmat())
    return Gdest




class getGridResistancesArgs(TypedDict, total=False):
    rhofunc: Required[float | Callable]
    tape_thickness: Required[float]
    B_map: ArrayLike| Callable | None
    T_map: ArrayLike | Callable | None


from .inductionclasses import compute_B_from_grid_matrix
from .miscellanea import block_diag_fortensor

import warnings

def initialize_squaregrid_graph(ggraph:Union[nx.Graph, nx.DiGraph], nnodes_x:int=0, nnodes_y:int=0, nodes_x:ArrayLike=(), nodes_y:ArrayLike=(), thickness:float | np.number =0) -> tuple:
    """
    function to initialize a circuit with a rectangular array of cells.

    Parameters
    ---------------------------------
    ggraph: 
        initial graph, to be initialized. It is assumed to be initially empty, providing an already populated graph may lead to attributes overwriting and unpredictable behaviour

    nnodes_x, nnodes_y: 
        number of nodes in the x direction (first dimension). Grid is created with nodes numbered as integers 0->nnodes_x*nnodes_y, arranged in nnodes_x rows by nnodes_y nodes each.
        Either argument is ignored if the corresponding nodes_{} argument is provided
    
    nodes_x, nodes_y:
        x, y coordinates of the nodes

    thickness:
        thickness of cells array. Defaults to 0, which will cause problems when calculating the resistance. 
        This is intentional, as user should not overlook setting the physical dimensions of their system. 
        A warning will be issued if no value is provided


    """
    # setting nodes positions, if given; otherwise use nodes quotiented node labels as default
    nodes_x_given = np.any(nodes_x)
    nodes_y_given = np.any(nodes_y)
    if nodes_x_given:
        nodes_x = np.asarray(nodes_x)
        assert len(nodes_x.shape)==1
        nnodes_x = len(nodes_x)
    else:
        nodes_x = np.asarray(range(nnodes_x))
    if nodes_y_given:
        nodes_y=np.asarray(nodes_y)
        assert len(nodes_y.shape)==1
        nnodes_y = len(nodes_y)
    else:
        nodes_y = np.asarray(range(nnodes_y))

    ggraph.add_nodes_from(range(nnodes_x*nnodes_y))   
    nx.set_node_attributes(ggraph, {node: (nodes_x[node//nnodes_y], nodes_y[node%nnodes_y]) for  node in range(nnodes_x*nnodes_y)}, "pos")
        

    # adding edges
    edges_endsx = [np.linspace(0, (nnodes_x-1)*nnodes_y-1, (nnodes_x-1)*nnodes_y, dtype=int), 
                        np.linspace(nnodes_y, (nnodes_x)*nnodes_y-1, (nnodes_x-1)*nnodes_y, dtype=int)]
    ggraph.add_edges_from(np.transpose(edges_endsx))
    ypoints = np.linspace(np.linspace(0, (nnodes_x-1)*nnodes_y, nnodes_x ,dtype=int),
        np.linspace(nnodes_y-1, nnodes_x*nnodes_y - 1, nnodes_x, dtype=int), nnodes_y, dtype=int)
    edges_endsy = [ypoints[:-1].flatten(), ypoints[1:].flatten()]
    ggraph.add_edges_from(np.transpose(edges_endsy))

    #initialize cells thickness to the value
    if thickness == 0:
        warnings.warn("Grid thickness will be set to 0")
    nx.set_edge_attributes(ggraph, {edge: thickness for edge in ggraph.edges()}, name="thickness")

    # in case real positions are provided, calculate mutual inductances for x and y directions, using rectaungular cells of the grid. magnetic permittivity = mu0
    if nodes_x_given and nodes_y_given:
        Jgrid_x = [nodes_x, makeJcells(nodes_y), "x"]
        Jgrid_y = [makeJcells(nodes_x), nodes_y, "y"]

        widths_x = Jgrid_x[1][1:] - Jgrid_x[1][:-1] #y-widths of cells with current along x
        widths_y = Jgrid_y[0][1:] - Jgrid_y[0][:-1] #x-widths of cells with current along y

        lengths_x = Jgrid_x[0][1:] - Jgrid_x[0][:-1]
        lengths_y = Jgrid_y[1][1:] - Jgrid_y[1][:-1]

        nx.set_edge_attributes(ggraph, {tuple(edge): widths_x[i%nnodes_y] for i, edge in enumerate(np.transpose(edges_endsx))}, name="width")
        nx.set_edge_attributes(ggraph, {tuple(edge): widths_y[i%nnodes_x] for i, edge in enumerate(np.transpose(edges_endsy))}, name="width")

        nx.set_edge_attributes(ggraph, {tuple(edge): lengths_x[i//nnodes_y] for i, edge in enumerate(np.transpose(edges_endsx))}, name="length")
        nx.set_edge_attributes(ggraph, {tuple(edge): lengths_y[i//nnodes_x] for i, edge in enumerate(np.transpose(edges_endsy))}, name="length")

        nx.set_edge_attributes(ggraph,  {tuple(edge):np.array([0,0,1]) for edge in np.vstack((np.transpose(edges_endsx), np.transpose(edges_endsy)))},  name = "normal" )

        inductance_x = getGridInductances(Jgrid_x)[0]
        inductance_y = getGridInductances(Jgrid_y)[0]

        B_matrix_x = compute_B_from_grid_matrix(Jgrid_x, "x")
        B_matrix_y = compute_B_from_grid_matrix(Jgrid_y, "y")

    
        edges = list(zip(*edges_endsx)) + list(zip(*edges_endsy))
        correspondance = [edges.index(e) for e in ggraph.edges]

        Lmat = block_diag_fortensor(inductance_x, inductance_y)[correspondance][:,correspondance]
        Bmat = block_diag_fortensor(B_matrix_x, B_matrix_y)[correspondance][:,correspondance]


        return (Lmat, Bmat)

    return tuple(())


def shift_cells_plane(
    g: nx.Graph,
    shift: ArrayLike,
    nodes: Iterable[Hashable] | None = None,
):
    """Shift the saved geometric positions for selected graph nodes."""
    shift_array = np.asarray(shift, dtype=float)
    if shift_array.ndim != 1:
        raise ValueError("shift must be a one-dimensional vector")

    selected_nodes = g.nodes if nodes is None else nodes

    for node in selected_nodes:
        geom_poss = g.nodes[node].get("geom_poss")
        if geom_poss is None:
            geom_poss = {node: g.nodes[node]["pos"]}
            g.nodes[node]["geom_poss"] = geom_poss

        for original_node, position in geom_poss.items():
            position_array = np.asarray(position)
            if position_array.shape != shift_array.shape:
                raise ValueError(
                    f"Position for node {node!r} has shape {position_array.shape}; "
                    f"expected {shift_array.shape}"
                )

            shifted = position_array + shift_array
            if isinstance(position, tuple):
                shifted = tuple(shifted.tolist())
            elif isinstance(position, list):
                shifted = shifted.tolist()

            geom_poss[original_node] = shifted



def pad_geom_poss_z(
    g: nx.Graph,
    z: float = 0.0,
    nodes: Iterable[Hashable] | None = None,
):
    """Append z to 2D positions in each selected node's ``geom_poss``."""
    selected_nodes = g.nodes if nodes is None else nodes

    for node in selected_nodes:
        geom_poss = g.nodes[node].get("geom_poss")
        if geom_poss is None:
            geom_poss = {node: g.nodes[node]["pos"]}
            g.nodes[node]["geom_poss"] = geom_poss

        for original_node, position in geom_poss.items():
            position_array = np.asarray(position, dtype=float)

            if position_array.shape == (2,):
                padded = np.append(position_array, z)
                if isinstance(position, tuple):
                    padded = tuple(padded.tolist())
                elif isinstance(position, list):
                    padded = padded.tolist()
                geom_poss[original_node] = padded
            elif position_array.shape != (3,):
                raise ValueError(
                    f"Position for node {node!r} has shape {position_array.shape}; "
                    "expected a 2D or 3D coordinate"
                )



def draw_graph_3d(g: nx.Graph, ax=None):
    """Pad graph geometry to 3D and draw its nodes and edges."""
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    elif getattr(ax, "name", None) != "3d":
        raise ValueError("ax must be a 3D matplotlib axis")

    pad_geom_poss_z(g, z=0)

    node_positions = {}
    for node, data in g.nodes(data=True):
        geom_poss = data.get("geom_poss")
        if not geom_poss:
            raise ValueError(f"Node {node!r} has no geometric positions")

        coordinates = np.asarray(list(geom_poss.values()), dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError(f"Node {node!r} geometry must contain 2D or 3D positions")
        node_positions[node] = coordinates.mean(axis=0)

    if node_positions:
        coordinates = np.asarray(list(node_positions.values()))
        ax.scatter(coordinates[:, 0], coordinates[:, 1], coordinates[:, 2])
        for node, position in node_positions.items():
            ax.text(position[0], position[1], position[2], str(node))

    for source, target in g.edges():
        start = node_positions[source]
        end = node_positions[target]
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            [start[2], end[2]],
            color="black",
        )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    return ax