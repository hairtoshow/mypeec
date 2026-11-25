import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
#from abc import abstractmethod
from scipy.linalg import null_space
from scipy import linalg
from typing import Annotated
from scipy.linalg import block_diag
from numpy.typing import NDArray
from typing import overload, Literal
from typing import TypeVar, Iterable



from copy import deepcopy

import bisect

def find_in_sorted_list(elem, sorted_list):
    i = bisect.bisect_left(sorted_list, elem)
    if i != len(sorted_list) and sorted_list[i] == elem:
        return i
    return -1



class Graph:

    nnodes=0
    posdict={}
    posdiffs=[]
    posdirs=np.array([])
    poscenters=[]

    def __init__(self, nnodes: "Annotated[ Graph | np.typing.NDArray[np.float64] | int]", isSymmetric=False):
        if isinstance(nnodes, Graph):
            self.mat = deepcopy(nnodes.mat)
            self.nnodes = self.mat.shape[0]
            self.posdict = nnodes.posdict
        elif isinstance(nnodes, np.ndarray):
            self.mat = nnodes
            self.nnodes = self.mat.shape[0]
        else:
            self.nnodes=nnodes
            mat = np.zeros((nnodes,)*2)
            self.mat = mat
            self.posdict={}

        self.issymmetric = isSymmetric
        

    def add_edge(self, *ij):
        self.mat[ij] = 1
        if self.issymmetric:
            self.mat[tuple(np.flip(ij, 0))] = 1

    def remove_edge(self, *ij):
        deleted_edges = [False, False]
        
        deleted_edges[0] = (self.mat[ij] == 1)
        self.mat[ij] = 0
        if self.issymmetric:
            deleted_edges[1] = (self.mat[tuple(np.flip(ij, 0))] == 1)
            self.mat[tuple(np.flip(ij, 0))] = 0

        return deleted_edges

    def set_posdict(self, pdict:dict):
        self.posdict = {key:np.array(value) for key, value in pdict.items()}
    def shift_posdict(self, x:float, y:float):
        self.posdict = {key:value+np.array((x,y)) for key, value in self.posdict.items()}

    def print_mat(self):
        print(self.mat)

    
    def get_cycles(self):
        nxg = nx.Graph(self.mat)
        return nx.cycle_basis(nxg)
    

    def get_edgelist(self):
        nxg = nx.DiGraph(self.mat)
        return list[tuple](nxg.edges)

    # def get_KVL_mat(self): #old, working version
    #     sorted_edges = sorted(self.get_edgelist())
    #     cycles = self.get_cycles()

    #     KVL_mat = np.zeros((len(cycles), len(sorted_edges)))
    #     for icycle, cycle in enumerate(cycles):
    #         for edge in list[tuple](zip(cycle, cycle[1:] + [cycle[0]])):
    #             isokdirection = edge[0]<edge[1]
    #             if isokdirection:
    #                 KVL_mat[icycle, find_in_sorted_list(edge, sorted_edges)] = 1
    #             else:
    #                 KVL_mat[icycle, find_in_sorted_list(edge[::-1], sorted_edges)] = -1
    #     return KVL_mat
    
    def get_KVL_mat(self):
        sorted_edges = sorted(self.get_edgelist())
        cycles = self.get_cycles()

        KVL_mat = np.zeros((len(cycles), len(sorted_edges)))
        for icycle, cycle in enumerate(cycles):
            for edge in list[tuple](zip(cycle, cycle[1:] + [cycle[0]])):
                direction = 1
                index = find_in_sorted_list(edge, sorted_edges)
                if index == -1:
                    index = find_in_sorted_list(edge[::-1], sorted_edges)
                    direction = -1
                if index == -1:
                    raise RuntimeError("edge not found")
                KVL_mat[icycle,index] = direction

        return KVL_mat
    
    
    def get_KCL_mat(self): #columns (along axis 1) of the returned matrix are such that they obey sum(currents) = 0 at every node
        nxg = self.get_graph()
        matrix = nx.incidence_matrix(nxg, edgelist=self.get_edgelist(), oriented = True).toarray()
        
        return null_space(matrix)
   

    

  

    def get_incidence(self):
        nxg = nx.Graph(self.mat)
        return nx.incidence_matrix(nxg, edgelist=self.get_edgelist(), oriented = True).toarray()
        

    def n_I_indep(self):
        return self.get_KCL_mat().shape[1]
    
    def get_graph(self):
        return nx.DiGraph(self.mat)
        # if self.issymmetric:
        #     return nx.DiGraph(self.mat)
        # else:
        #     return nx.DiGraph(self.mat)

    def drawgraph(self, posdict=None):
        
        G = self.get_graph()

        if posdict is not None:
            self.set_posdict(posdict)
        self.posdiffs = [self.posdict[edge[1]] - self.posdict[edge[0]] for edge in self.get_edgelist()]
        self.posdirs = (np.transpose(self.posdiffs)/np.linalg.norm(self.posdiffs, axis = 1)).T
        self.poscenters =  [np.mean([self.posdict[edge[1]], self.posdict[edge[0]]], axis = 0) for edge in self.get_edgelist()]
        nx.draw_networkx(G, with_labels=True, pos = self.posdict)

    def draw_currents(self, currents, scale=None, ax=None, quiver = None):
        assert len(currents) == len(self.get_edgelist()), f"number of current values ({len(currents)}) should be equal to th number of edges ({len(self.get_edgelist())}) "
        
        if scale is None:
            scale = np.mean(np.abs(currents))*10


        UVdata = np.array(currents) * np.transpose(self.posdirs )

        if quiver is not None:
            quiver.set_UVC(*UVdata)
            

        else:
            if ax is None:
                ax = plt.gca()

            quiver = ax.quiver(*np.transpose(self.poscenters), *UVdata, scale=scale)

        return quiver


    
        
    
        



    

class squaregridGraph(Graph):
    nnodes_x=0
    nnodes_y=0
    edges_endsx=[]
    edges_endsy=[]
    posdict={}
    posdiffs=[]
    posdirs=np.array([])
    poscenters=[]




    def __init__(self, nnodes_x, nnodes_y):
        self.nnodes_x = nnodes_x
        self.nnodes_y = nnodes_y

        #self.edges = []


        super().__init__(nnodes_x * nnodes_y)
        self.edges_endsx = [np.linspace(0, (nnodes_x-1)*nnodes_y-1, (nnodes_x-1)*nnodes_y, dtype=int), 
                         np.linspace(nnodes_y, (nnodes_x)*nnodes_y-1, (nnodes_x-1)*nnodes_y, dtype=int)]
        super().add_edge(*self.edges_endsx)
        # super().add_edge(np.linspace(0, (nnodes_x-1)*nnodes_y-1, (nnodes_x-1)*nnodes_y, dtype=int), 
        #                  np.linspace(nnodes_y, (nnodes_x)*nnodes_y-1, (nnodes_x-1)*nnodes_y, dtype=int),
        #                  is_symmetric=False)
        ypoints = np.linspace(np.linspace(0, (nnodes_x-1)*nnodes_y, nnodes_x ,dtype=int),
            np.linspace(nnodes_y-1, nnodes_x*nnodes_y - 1, nnodes_x, dtype=int), nnodes_y, dtype=int)
        self.edges_endsy = [ypoints[:-1].flatten(), ypoints[1:].flatten()]
        # super().add_edge(ypoints[:-1].flatten(), ypoints[1:].flatten(), 
        #                  is_symmetric=False)
        super().add_edge(*self.edges_endsy)
        
        
    def get_edgelist_grid(self):
        realedges = self.get_edgelist()

        gridedges = list[tuple] (zip(*self.edges_endsx)) + list[tuple] (zip(*self.edges_endsy))

        assert len(realedges) == len(gridedges)

        conversionlist = np.array([realedges.index(elem) for elem in gridedges])

        return gridedges, conversionlist
    
    def add_edge(self, *args, **kwargs):
        raise NotImplementedError
    
    def remove_edge(self, *args, **kwargs):
        raise NotImplementedError
    

    
    

    def drawgraph(self, posdict=None, xs = None, ys=None):
        try:
            super().drawgraph(posdict=posdict)
        except:

            if xs is None:
                xs = np.linspace(0, self.nnodes_x-1, self.nnodes_x, dtype=np.int64)
            if ys is None:
                ys = np.linspace(0, self.nnodes_y-1, self.nnodes_y, dtype=np.int64)

            G = self.get_graph()

            self.posdict = {node: np.array([xs[node//self.nnodes_y], ys[node%self.nnodes_y]]) for node in G.nodes}

            super().drawgraph()
            # self.posdiffs = [self.posdict[edge[1]] - self.posdict[edge[0]] for edge in self.get_edgelist()]
            # self.posdirs = (np.transpose(self.posdiffs)/np.linalg.norm(self.posdiffs, axis = 1)).T
            # self.poscenters =  [np.mean([self.posdict[edge[1]], self.posdict[edge[0]]], axis = 0) for edge in self.get_edgelist()]
            # nx.draw_networkx(G, with_labels=True, pos = self.posdict)



    # def draw_currents(self, currents, scale=None, ax=None, quiver = None):
    #     assert len(currents) == len(self.get_edgelist()), f"number of current values ({len(currents)}) should be equal to th number of edges ({len(self.get_edgelist())}) "
        
    #     if scale is None:
    #         scale = np.mean(np.abs(currents))*10


    #     UVdata = np.array(currents) * np.transpose(self.posdirs )

    #     if quiver is not None:
    #         quiver.set_UVC(*UVdata)

    #     else:
    #         if ax is None:
    #             ax = plt.gca()

    #         ax.quiver(*np.transpose(self.poscenters), *UVdata)

    #     return quiver

            





class butterflyGraph(Graph):
    def __init__(self, npoints_wings):
        self.npoints_wings = npoints_wings
        super().__init__(npoints_wings * 2 + 2)
        self.edges_left = [np.linspace(0, npoints_wings-1, npoints_wings,dtype=int), np.full(npoints_wings, npoints_wings * 2, dtype=int)]
        self.edges_right = [np.full(npoints_wings, npoints_wings * 2+1, dtype=int), np.linspace(npoints_wings, npoints_wings*2-1, npoints_wings,dtype=int)]
        self.edge_center = [npoints_wings*2, npoints_wings*2+1]

        super().add_edge(*self.edges_left)
        super().add_edge(*self.edges_right)
        super().add_edge(*self.edge_center)


    def get_edgelist(self):
        return list[tuple] (zip(*self.edges_left)) + list[tuple] (zip(*self.edges_right)) + [tuple(self.edge_center)]
    
    def drawgraph(self, posdict=None, ysleft=None, deltax= None, ysright=None, issymmetric=True):
        try:
            super().drawgraph(posdict = posdict)
        except:
            if ysleft is  None:
                ysleft = np.array(self.edges_left[0], dtype=np.float64)
            if ysright is None:
                ysright = ysleft
            if deltax is None:
                deltax = 1

            ysleft-=np.mean(ysleft)
            ysright-=np.mean(ysright)

            G = self.get_graph()

            self.posdict={node : ((-deltax, ysleft[node%self.npoints_wings]) if node < self.npoints_wings\
                                                        else (deltax, ysleft[node%self.npoints_wings]) if node < self.npoints_wings*2 \
                                                        else ((node-(self.npoints_wings*2 + 1/2))*deltax,0))\
                                                        for node in G.nodes}

            nx.draw_networkx(G, with_labels=True, pos = self.posdict)




@overload
def glue_graphs(g1:Graph, g2:Graph, nodes1:NDArray[np.int64] | list[int] | int, nodes2:NDArray[np.int64] | list[int] | int, return_conversions: Literal[False])-> Graph: ...

@overload
def glue_graphs(g1:Graph, g2:Graph, nodes1:NDArray[np.int64] | list[int] | int, nodes2:NDArray[np.int64] | list[int] | int)-> Graph: ...


@overload
def glue_graphs(g1:Graph, g2:Graph, nodes1:NDArray[np.int64] | list[int] | int, nodes2:NDArray[np.int64] | list[int] | int, return_conversions: Literal[True])-> tuple: ...
                


def glue_graphs(g1:Graph, g2:Graph, nodes1:NDArray[np.int64] | list[int] | int, nodes2:NDArray[np.int64] | list[int] | int, return_conversions=False) -> tuple | Graph:
    nodeslist1 = np.array(g1.get_graph().nodes, dtype = np.int64)
    nodeslist2 = np.array(g2.get_graph().nodes, dtype = np.int64)

    
    

    if np.isscalar(nodes1):
        nodes1 = np.array([nodes1], dtype=np.int64)
    else:
        nodes1 = np.array(nodes1, dtype=np.int64)
    if np.isscalar(nodes2):
        nodes2 = np.array([nodes1], dtype=np.int64)
    else:
        nodes2 = np.array(nodes2, dtype=np.int64)

    assert np.all(np.isin(nodes1, nodeslist1)) , f"some indices of nodes 1({nodes1}) are not valid nodes of g1"
    assert np.all(np.isin(nodes2, nodeslist2)) , f"some indices of nodes 1({nodes2}) are not valid nodes of g2"

    assert len(set(nodes1)) == len(nodes1) , "indices should be different"
    assert len(set(nodes2)) == len(nodes2) , "indices should be different"

    nodes2idx = nodes2 + len(nodeslist1)

    
    

    mat_all = block_diag(g1.mat, g2.mat)

    mat_all[nodes1] += mat_all[nodes2idx] # type: ignore
    mat_all[:,nodes1] += mat_all[:,nodes2idx] # type: ignore
    mat_all = np.delete(mat_all, nodes2idx, 0) # type: ignore
    mat_all = np.delete(mat_all, nodes2idx, 1)

    
    

    posdict1 = g1.posdict
    posdict2 = g2.posdict
    posdict_all = posdict1

    # keys = np.concatenate([np.array(posdict1.keys(), dtype = np.int64), np.array(posdict1.keys(), dtype = np.int64) + len(posdict2)]) 
     
    posdict_all.update({key+len(nodeslist1)-np.sum(nodes2<key, dtype=np.int64):value for key, value in posdict2.items() if key not in nodes2})

    

    newg = Graph(mat_all)
    newg.set_posdict(posdict_all)

    newedgelist = newg.get_edgelist()
    
    if return_conversions:
        
        edgelist2 = g2.get_edgelist()

        for i, edge in enumerate(edgelist2):
            edgelist2[i] = tuple(nodes1[nodes2==node][0] if  node in nodes2 else node+len(nodeslist1)-int(np.sum(nodes2<node, dtype=int)) for node in edge)
        
        conversionnodes2 =[int(nodes1[nodes2==node][0]) if  node in nodes2 else int(node+len(nodeslist1)-np.sum(nodes2<node, dtype=int)) for node in nodeslist2]
        conversionedges2 = [newedgelist.index(edge) for edge in edgelist2]

        return newg, conversionnodes2, conversionedges2
    else:
        return newg
    
@overload
def collapse_nodes(g:Graph, node1: int, node2: int)-> Graph: ...

@overload
def collapse_nodes(g:Graph, node1: int, node2: int, return_conversions: Literal[False], self_connections: bool)-> Graph: ...

@overload
def  collapse_nodes(g:Graph, node1: int, node2: int, return_conversions: Literal[True], self_connections: bool)-> tuple: ...
 

def collapse_nodes(g: Graph, node1:  int, node2: int, return_conversions=False, self_connections=False):
    mat = g.mat
    nodeslist = np.array(g.get_graph().nodes, dtype=int)
    mat[node1] += mat[node2] 
    mat[:,node1] += mat[:,node2]
    mat=np.delete(mat, node2, 0)
    mat=np.delete(mat, node2, 1)
    if not self_connections:
        mat-= np.diag(np.diagonal(mat))

    newg = Graph(mat)
    posdict = g.posdict
    nodeslist = nodeslist[nodeslist!=node2]
    
    posdict={int(np.sum(nodeslist<node)):value for node, value in posdict.items() if node != node2}
    
    newg.set_posdict(posdict)


    if return_conversions:
        T = TypeVar("T")
        def trygetindex(elem:T, arr:list[T]):
            try:
                return(arr.index(elem))
            except ValueError:
                return -1

        edgelist = g.get_edgelist()

        def change_node(node):
            if node == node2:
                return node1
            elif node > node2:
                return node-1
            else:
                return node
        edgelist = [(change_node(edge[0]), change_node(edge[1])) for edge in edgelist]
        newedgelist = newg.get_edgelist()

        
        conversionnodes = [change_node(node) for node in g.get_graph().nodes]
        conversionedges = [edgelist.index(edge) for edge in newedgelist]

        return newg, conversionnodes, conversionedges
    else:
        return newg




