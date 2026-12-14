from scipy.constants import mu_0
import numpy as np
from numpy.typing import NDArray
from typing import Annotated, overload
import scipy
import matplotlib.pyplot as plt

import sympy as sy


class Jgrid2D:
    def __init__(
        self,
        x_borders: np.ndarray,
        y_borders: np.ndarray,
        direction: str | int,
    ):
        self.x_borders = x_borders
        self.y_borders = y_borders
        self.direction = direction

    def _legacy_values(self):
        return (self.x_borders, self.y_borders, self.direction)
    def __getitem__(self, key):
        if not isinstance(key, int):
            raise TypeError("Jgrid supports indexing by a single integer only")

        return self._legacy_values()[key]

    def __iter__(self):
        return iter(self._legacy_values())

    def __len__(self):
        return 3



class rectangularJcell:
    xsides: Annotated[np.typing.NDArray[np.float64], (2,)]
    ysides: Annotated[np.typing.NDArray[np.float64], (2,)]
    xnodes: Annotated[np.typing.NDArray[np.float64], (2,)]
    ynodes: Annotated[np.typing.NDArray[np.float64], (2,)]
    center: Annotated[np.typing.NDArray[np.float64], (2,)]

    def __init__(self, xsides:np.ndarray, ysides:np.ndarray, xnodes=[[]*2], ynodes=[[]*2]):
        self.xsides = xsides
        self.ysides = ysides
        self.xnodes = xnodes
        self.ynodes = ynodes
        self.center = np.mean([self.xsides, self.ysides], axis=1)

    def  xlen(self):
        return abs(self.xsides[1] - self.xsides[0])
    
    def  ylen(self):
        return abs(self.ysides[1] - self.ysides[0])
    
    def area(self):
        return self.xlen() * self.ylen()
    
    def get_centroid(self):
        return self.center
    
    def get_displacement(self, other:"rectangularJcell"):
        return other.get_centroid() - self.get_centroid()


def coplanarRectRectInduction(Jcell1:rectangularJcell, Jcell2:rectangularJcell, direction="x" ):
    
    prefactor = -mu_0/(4*np.pi)
    
    match direction:
        case "x" | "X" | 0:
            prefactor /= Jcell1.ylen()*Jcell2.ylen()
        case "y" | "Y" | 1:
            prefactor /= Jcell1.xlen()*Jcell2.xlen()
        case _:
            raise ValueError("expected 'x', 'X', 0, 'y', 'Y', or 1 for direction")
    
    
    
    return prefactor*(np.sum([
                scipy.integrate.dblquad(
                    lambda x1, x2: np.sign(y1-Jcell1.get_centroid()[1])\
                        *np.sign(y2-Jcell2.get_centroid()[1])\
                            *np.linalg.norm([x2-x1, y2-y1]),
                      *Jcell1.xsides, 
                      *Jcell2.xsides)
            for y1 in Jcell1.ysides 
        for y2 in Jcell2.ysides
    ],axis=0)\
    +\
    np.sum([
                scipy.integrate.dblquad(
                    lambda y1, y2: np.sign(x1-Jcell1.get_centroid()[0])\
                        *np.sign(x2-Jcell2.get_centroid()[0])\
                        *np.linalg.norm([x2-x1, y2-y1]),
                      *Jcell1.ysides, 
                      *Jcell2.ysides)
            for x1 in Jcell1.xsides 
        for x2 in Jcell2.xsides
    ], axis = 0))
    


def getSquaregridCell(i:int,j:int, Jgrid, Jdirection:str=""):
    
    cellRectangle = [Jgrid[0][[i, i+1]], Jgrid[1][[j,j+1]]]
    match Jdirection:
        case "x":
            centers = [cellRectangle[0], np.full(2, np.mean(cellRectangle[1]))]
        case "y":
            centers = [np.full(2, np.mean(cellRectangle[0])), cellRectangle[1]]
        case "":
            centers = []
        case _:
            raise ValueError("wrong value for 'Jdirection' ('x', 'y' or default '' expected)")


    return rectangularJcell(Jgrid[0][[i, i+1]], Jgrid[1][[j,j+1]], *centers)


def makeJcells (nodes):
    return np.array([nodes[0],*(nodes[1:] + nodes[:-1])/2,nodes[-1]])


def plotCellBorders (ax, xcoords, ycoords, color = "k"):
    xlim = xcoords[[0,-1]]
    ylim = ycoords[[0,-1]]

    for x in xcoords:
        ax.plot([x]*2, ylim, linestyle="--", color = color)
    for y in ycoords:
        ax.plot(xlim, [y]*2, linestyle="--", color = color)



def plot_xyjcells(Jcell_borders_x, Jcell_borders_y, Vnodes_x, Vnodes_y):

    Vnodes_x_y_coords = np.meshgrid(Vnodes_x, Vnodes_y)

    fig, ax = plt.subplots(1,2, figsize = (7, 3), gridspec_kw={"wspace":0.5})

    for axx, Jdirection in zip(ax, ["x", "y"]):
        
        axx.scatter(*Vnodes_x_y_coords)
        axx.set_xlabel("length [m]")
        axx.set_ylabel("transverse coord [m]")
    
        match Jdirection:
            case "x":
                plotCellBorders(axx, *[Vnodes_x, Jcell_borders_y])
            case "y":
                Jcell_borders = plotCellBorders(axx, *[Jcell_borders_x, Vnodes_y])
            case _:
                raise NotImplementedError
            
    return fig, ax



import sympy as sy

from scipy.constants import mu_0

x, x1, x2, xprime, xprime1, xprime2, y, yprime, xtilde = sy.symbols(r"x x_1 x_2 x^{\prime} x^{\prime}_1 x^{\prime}_2 y y^{\prime} \tilde{x}", real=True)
a = sy.Symbol("a", positive=True)

int1 = sy.integrate(sy.sqrt((xtilde)**2 + a), (xtilde, xprime1-x, xprime2-x))
int2 = sy.integrate(int1, (x, x1, x2))
int2_ato0 = sy.limit(int2, a, 0)
lam2 = sy.lambdify((x1, x2, xprime1, xprime2, y, yprime), sy.collect(int2.subs(a, (y-yprime)**2), (xprime1, x1, xprime2, x2, (y-yprime)**2)))
lam2_ato0 = sy.lambdify((x1, x2, xprime1, xprime2), sy.collect(int2_ato0, (xprime1, x1,xprime2, x2)))
def inductanceIntegralSideSide(movingcoord_sides1, movingcoord_sides2, fixedcoord_1, fixedcoord_2):
    if np.isclose(fixedcoord_1, fixedcoord_2):
        return lam2_ato0(*movingcoord_sides1, *movingcoord_sides2)
    else:
        return lam2(*movingcoord_sides1, *movingcoord_sides2, fixedcoord_1, fixedcoord_2)


def coplanarRectRectInduction_analytic (Jcell1:rectangularJcell, Jcell2:rectangularJcell, direction="x" ):
    
    prefactor = -mu_0/(4*np.pi)

    match direction:
        case "x" | "X" | 0:
            prefactor /= Jcell1.ylen()*Jcell2.ylen()
        case "y" | "Y" | 1:
            prefactor /= Jcell1.xlen()*Jcell2.xlen()
        case _:
            raise ValueError("expected 'x', 'X', 0, 'y', 'Y', or 1 for direction")
    
    
    return prefactor*(np.sum([
                inductanceIntegralSideSide(Jcell1.xsides, Jcell2.xsides, y1, y2)\
                *np.sign(y1-Jcell1.get_centroid()[1])\
                        *np.sign(y2-Jcell2.get_centroid()[1])
            for y1 in Jcell1.ysides 
        for y2 in Jcell2.ysides
    ])\
    +\
    np.sum([
                inductanceIntegralSideSide(Jcell1.ysides, Jcell2.ysides, x1, x2)\
                    *np.sign(x1-Jcell1.get_centroid()[0])\
                        *np.sign(x2-Jcell2.get_centroid()[0])
            for x1 in Jcell1.xsides 
        for x2 in Jcell2.xsides
    ]))
    





def getGridInductances(Jgrid) ->tuple[NDArray, int, tuple]:
    skipped_pairs = 0
    c_shp = (Jgrid[0].shape[0]-1,  Jgrid[1].shape[0]-1)
    
    inductances_shape = (c_shp[0] * c_shp[1],)*2
    inductances = np.full(inductances_shape,0.)
    filled_positions = np.full(inductances_shape, False)
    for i1j1 in range(inductances.shape[0]): # type: ignore
        for i2j2 in range(i1j1, inductances.shape[1]): # type: ignore
            if not filled_positions[i1j1,i2j2]:
                #print(i2j2//c_shp[1],i2j2%c_shp[1])
                cell1 = getSquaregridCell(i1j1//c_shp[1],i1j1%c_shp[1], Jgrid)
                cell2 = getSquaregridCell(i2j2//c_shp[1],i2j2%c_shp[1], Jgrid)
                inductances[i1j1,i2j2] = inductances[i2j2,i1j1] = coplanarRectRectInduction_analytic(cell1,cell2,direction=Jgrid[2])
                #inductances[i1j1,i2j2] = inductances[i2j2,i1j1] = 1
                filled_positions[i1j1,i2j2] = filled_positions[i2j2,i1j1] = True

                # """!!!does not work, too much time for nested loops!!!"""
                # for i3j3 in range(i1j1, inductances.shape[0]):
                #     for i4j4 in range(i3j3, inductances.shape[1]):
                #         if not filled_positions[i3j3, i4j4]:
                #             cell3 = getSquaregridCell(i3j3//c_shp[1],i3j3%c_shp[1], Jgrid)
                #             cell4 = getSquaregridCell(i4j4//c_shp[1],i4j4%c_shp[1], Jgrid)
                #             if (cell3.xlen() == cell1.xlen() and cell3.ylen() == cell1.ylen()) and \
                #                 (cell4.xlen() == cell2.xlen() and cell4.ylen() == cell2.ylen())\
                #                 or\
                #                 (cell3.xlen() == cell2.xlen() and cell3.ylen() == cell2.ylen()) and \
                #                 (cell4.xlen() == cell1.xlen() and cell4.ylen() == cell1.ylen())   :

                #                 if np.all(np.isclose(np.abs(cell1.get_displacement(cell2)),  np.abs(cell3.get_displacement(cell4)))):
                #                     inductances[i3j3,i4j4] = inductances[i4j4,i3j3] = inductances[i1j1,i2j2]
                #                     filled_positions[i3j3,i4j4] = filled_positions[i4j4,i3j3] = True
            else:
                skipped_pairs +=1




    return inductances, skipped_pairs, c_shp


def getGridResistances(Jgrid, rhofunc, tape_thickness, B_map=None, T_map=None):
    try:
        rho_map = rhofunc(B_map, T_map)
    except TypeError:
        rho_map = float(rhofunc)

    match Jgrid[2]:
        case "x":
            i_along = 0
            i_trans = 1
        case "y":
            i_along = 1
            i_trans = 0
        case _:
            raise ValueError("exptected Jgrid[2] = 'x' or 'y'")
    return np.diag(np.reshape(rho_map * \
                      np.outer(Jgrid[i_along][1:]-Jgrid[i_along][:-1], \
                               1/(tape_thickness*(Jgrid[i_trans][1:]-Jgrid[i_trans][:-1]))), \
                                (-1,))
                                )


from .parallelepipedal_elements_field_functions import rotate_Genot
from .miscellanea import make_symbolic_callable



from .parallelepipedal_elements_field_functions import x,y,z,a,b,c, a1,a2,b1,b2, J, thickness, mu0

x_,y_,z_,a_,b_,c_, a1_,a2_,b1_,b2_, J_, thickness_, mu0_ = sy.symbols(r"x_{i},y_{i},z_{i},a_{i},b_{i},c_{i}, a1_{i},a2_{i},b1_{i},b2_{i}, J_{i},\mu_{0,i}")


B_rotated_Jx = make_symbolic_callable(rotate_Genot([1,0,0], [0,1,0]))

B_xycell_Jx = (B_rotated_Jx({a:a2_, b:b2_, c:c_, x:x_,y:y_,z:z_, thickness:thickness_, J:J_, mu0:mu0_}) - B_rotated_Jx({a:a1_, b:b2_, c:c_, x:x_,y:y_,z:z_, thickness:thickness_, J:J_, mu0:mu0_})) -\
    (B_rotated_Jx({a:a2_, b:b1_, c:c_, x:x_,y:y_,z:z_, thickness:thickness_, J:J_, mu0:mu0_}) - B_rotated_Jx({a:a1_, b:b1_, c:c_, x:x_,y:y_,z:z_, thickness:thickness_, J:J_, mu0:mu0_}))

B_xycell_Jx_calc = sy.lambdify((x_,y_,z_, a1_,a2_,b1_,b2_,c_, J_,thickness_, mu0_), B_xycell_Jx)

def B_xycell_Jx_func(x, y, z, a1,a2,b1,b2,c, J,thickness):
    return B_xycell_Jx_calc(x,y,z, a1,a2,b1,b2,c, J,thickness, mu_0)


B_rotated_Jy = make_symbolic_callable(rotate_Genot([0,1,0], [1,0,0]))

B_xycell_Jy = (B_rotated_Jy({a:a2_, b:b2_, c:c_, x:x_,y:y_,z:z_, thickness:thickness_, J:J_, mu0:mu0_}) - B_rotated_Jy({a:a1_, b:b2_, c:c_, x:x_,y:y_,z:z_, thickness:thickness_, J:J_, mu0:mu0_})) -\
    (B_rotated_Jy({a:a2_, b:b1_, c:c_, x:x_,y:y_,z:z_, thickness:thickness_, J:J_, mu0:mu0_}) - B_rotated_Jy({a:a1_, b:b1_, c:c_, x:x_,y:y_,z:z_, thickness:thickness_, J:J_, mu0:mu0_}))

B_xycell_Jy_calc = sy.lambdify((x_,y_,z_, a1_,a2_,b1_,b2_,c_, J_,thickness_, mu0_), B_xycell_Jy)

def B_xycell_Jy_func(x, y, z, a1,a2,b1,b2,c, J,thickness):
    return B_xycell_Jy_calc(x,y,z, a1,a2,b1,b2,c, J,thickness, mu_0)

from .filaments_functions import B_fil_Jx_integral_func, B_fil_Jy_integral_func

def compute_B_from_grid_matrix(Jgrid:list, grid_direction:str):
    match grid_direction:
        case "x":
            axes_order = [0,1]
        case "y":
            axes_order = [0,1]
        case _:
            raise ValueError("invalid direction (must be either 'x' or 'y')")

    first_dimension = len(Jgrid[axes_order[0]]) -1
    second_dimension = len(Jgrid[axes_order[1]]) -1

    Bcenters = np.array([
        getSquaregridCell(i, j, Jgrid, grid_direction ).get_centroid()
        for i in range(first_dimension)
        for j in range(second_dimension)
    ])

    matrix_size = len(Bcenters)

    matrix = np.zeros((matrix_size, matrix_size, 3))

    for i in range(first_dimension):
        for j in range(second_dimension):
            source = getSquaregridCell(i, j, Jgrid, grid_direction)
            ind = i * second_dimension + j
            selectmask = [*range(ind), *range(ind + 1, matrix_size)]

            matrix[ind, selectmask] = B_fil_Jx_integral_func(
                *Bcenters[selectmask].T,
                np.zeros(len(Bcenters[selectmask])), #type: ignore
                *source.xsides,
                np.mean(source.ysides), #type: ignore
                0, onaxis_abs_tolerance=0, #type: ignore
            ).T if grid_direction == "x" else \
            B_fil_Jy_integral_func(
                *Bcenters[selectmask].T,
                np.zeros(len(Bcenters[selectmask])), #type: ignore
                *source.ysides,
                np.mean(source.xsides), #type: ignore
                0, #type: ignore
                onaxis_abs_tolerance=0,
            ).T

    return matrix
