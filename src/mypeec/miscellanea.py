from numpy.typing import ArrayLike, NDArray
import numpy as np
from typing import Union, ParamSpec, TypeVar, Callable
from numpy.typing import NDArray
from functools import wraps

from scipy.linalg import block_diag as block_diag_scipy , null_space as  null_space_scipy

P = ParamSpec("P")
R = TypeVar("R")

def wrap_convert_to_nparray(
    func: Callable[P, R]
) -> Callable[P, NDArray]:
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> NDArray:
        result = func(*args, **kwargs)
        return np.asarray(result)
    return wrapper


block_diag = wrap_convert_to_nparray(block_diag_scipy)
null_space = wrap_convert_to_nparray(null_space_scipy)



def infer_cast(arg):
    if isinstance(arg, np.ndarray):
        return lambda arr: np.array(arr)
    if isinstance(arg, list):
        return lambda arr: list(arr)
    if isinstance(arg, tuple):
        return lambda arr: tuple(arr)
    if np.isscalar(arg):
        return lambda arr: type(arg)(arr)
    return lambda arr:arr

class coordincrement:

    __array_ufunc__ = None

    def __init__(self, value:ArrayLike):
        self._value = np.asarray(value)
    
    def setvalue(self, value):
        self._value = np.asarray(value)
    def getvalue(self):
        return self._value
    def __add__(self, other:"Union[ArrayLike, coordincrement]" ):
        othertype = infer_cast(other)
        
        if isinstance(other, coordincrement):
            return self._value + other._value
        else:
            other = coordincrement(other)
            return  othertype(self._value + other._value)
    def __radd__(self, other:"Union[ArrayLike, coordincrement]" ):
        othertype = infer_cast(other)
        if isinstance(other, coordincrement):
            return  other._value + self._value
        else:
            other = coordincrement(other)
            return  othertype(other._value + self._value) 
        
    def __sub__(self, other:"Union[ArrayLike, coordincrement]" ):
        othertype = infer_cast(other)
        if isinstance(other, coordincrement):
            return self._value - other._value
        else:
            other = coordincrement(other)
            return  othertype(self._value - other._value)
        
    def __rsub__(self, other:"Union[ArrayLike, coordincrement]" ):
        othertype = infer_cast(other)
        if isinstance(other, coordincrement):
            return  other._value - self._value
        else:
            other = coordincrement(other)
            return  othertype(other._value - self._value) 

    def __mul__(self, other):
        othertype = infer_cast(other)
        if isinstance(other, coordincrement):
            return self._value * other._value
        else:
            return othertype(self._value * other)

    def __rmul__(self, other):
        othertype = infer_cast(other)
        if isinstance(other, coordincrement):
            return other._value * self._value
        else:
            return othertype(other * self._value)
        

def tryindex(elem, l:list, default=None):
    try:
        return l.index(elem)
    except ValueError:
        return default



def expandinterval(a,b, expandby = 1.1, center=None):
    

    if center is None:
        center = (a+b)/2
    else: assert (a - center)*(center-b) >=0, "Center must be within the interval [a, b]"

    a_part = center - a
    b_part = b - center

    a_expanded = center - a_part * expandby
    b_expanded = center + b_part * expandby

    return a_expanded, b_expanded


from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator

from matplotlib.pyplot import Figure, Axes

def centered_norm(data):
    try:
        return TwoSlopeNorm(vmin=np.min(data), vcenter=0, vmax=np.max(data))
    except ValueError:
        limit = np.max(np.abs(data)) or 1
        return TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)

def centered_ticks(norm):
    ticks = []
    for low, high in ((norm.vmin, norm.vcenter), (norm.vcenter, norm.vmax)):
        side_ticks = MaxNLocator(nbins=4).tick_values(low, high)
        ticks.extend(side_ticks[(side_ticks >= low) & (side_ticks <= high)])
    return np.unique(ticks)

def centered_tick_format(value, _position):
    return "0" if value == 0 else f"{value:.3g}"

def plotmatrix_whitezeros(data, fig:Figure, ax:Axes):
    norm = centered_norm(data)
    im = ax.imshow(data, cmap="seismic", norm=norm)
    fig.colorbar(im, ax=ax, ticks=centered_ticks(norm), format=FuncFormatter(centered_tick_format))

##not finished, not working. Aim would be to set relative sizes of subplots so that frame areas have prescribed relative sizes among them, regardless of individual labels, paddings, labels...

# def transfer_gridspecratios_to_frames(fig, ax_square_array, target_weights: list[tuple] | dict[str, tuple] = [], mosaic: list = []):

#     fig.canvas.draw()
#     if type(ax_square_array) is dict:
#         if not mosaic:
#             raise ValueError("If ax_square_array is a dict, you must provide the mosaic layout.")
#         mosaic_arr = np.asarray(mosaic, dtype=str)
#         if len(mosaic_arr.shape) != 2:  raise NotImplementedError("Only 1-level nested lists allowed in this version ([[],[],...])")
#         frames_sizes = np.zeros((*mosaic_arr.shape, 2))
#         for i, row in enumerate(mosaic_arr):
#             for j, label in enumerate(row):
#                 if j<row.shape[0] - 1:
#                     if label == row[j+1]:
#                         continue
#                 elif j>0:
#                     if label == row[j-1]:
#                         continue

#                 ax=ax_square_array[label]
#                 p0data, p1data = np.transpose([ax.get_xlim(),ax.get_ylim()])

#                 p0fig = fig.transFigure.inverted().transform(ax.transData.transform(p0data))
#                 p1fig = fig.transFigure.inverted().transform(ax.transData.transform(p1data))

#                 frames_sizes[i, j][0] = (p1fig-p0fig)[0]

#         for i, col in enumerate(mosaic_arr.T):
#             for j, label in enumerate(col):
#                 if j<col.shape[0] - 1:
#                     if label == col[j+1]:
#                         continue
#                 elif j>0:
#                     if label == col[j-1]:
#                         continue
        

#                 ax=ax_square_array[label]
#                 p0data, p1data = np.transpose([ax.get_xlim(),ax.get_ylim()])

#                 p0fig = fig.transFigure.inverted().transform(ax.transData.transform(p0data))
#                 p1fig = fig.transFigure.inverted().transform(ax.transData.transform(p1data))

#                 frames_sizes[i, j][1] = (p1fig-p0fig)[1]



#     width_ratios = np.max(frames_sizes[:,:,0], axis=0)
#     height_ratios = np.max(frames_sizes[:,:,1], axis=1)

#     print(frames_sizes)

#     return width_ratios, height_ratios


# print(transfer_gridspecratios_to_frames(fig, ax, mosaic = mosaic))


import uuid
import sympy as sy

from typing import Callable, TypeVar

T = TypeVar("T")

def sanitize_symbols(expr):
    mapping = {s: sy.Symbol(str(uuid.uuid4())) for s in expr.free_symbols}
    return expr.subs(mapping), mapping

def sanitize_expr_name(name:str, creation_function: Callable[..., T]) -> T:
    sanitized_name = str(uuid.uuid4())
    return creation_function(sanitized_name)

def make_symbolic_callable(expr):

    expr_san, mapping = sanitize_symbols(expr)
    
    def f(kwargs):
        subsdict = {mapping[key]:value for key, value in kwargs.items()}
        return expr_san.subs(subsdict)

    return f




from scipy.linalg import block_diag
from typing import Iterable
from numpy.typing import ArrayLike

def block_diag_fortensor(*arrs:Iterable[ArrayLike]) -> np.ndarray:
    arrs_a = [np.array(arr) for arr in arrs]
    shapes = [arr.shape for arr in arrs_a]

    
    maxdim = max([len(shp) for shp in shapes])

    if maxdim <= 2:
        return np.array(block_diag(*arrs))

    else: 
        assert min([len(shp) for shp in shapes]) == maxdim #in case we deal with arrays of tensors, all tensors must have the same shape
        shp_arr = np.array(shapes) # we know we can do this since all shapes have the same length
        assert np.all((shp_arr[0] == shp_arr)[:,2:]) # we also want all the dimensions apart from the first two to be of same size
        assert np.all(shp_arr != 0) # and a 0-sized axis would mess up things later, so we check
        shp_tensor = shp_arr[0,2:]
        shp_reshaped = np.prod(shp_tensor)
        arrs_reshaped = [arr.reshape(*arr.shape[:2], -1) for arr in arrs_a]

        block_diags_from_arrs = np.array([
            block_diag(*[arr[:,:,i] for arr in arrs_reshaped]) for i in range(shp_reshaped)
        ]).transpose((1,2,0))

    
        tot_first_dim, tot_second_dim = block_diags_from_arrs.shape[:2]
        return block_diags_from_arrs.reshape(tot_first_dim, tot_second_dim, *shp_tensor)

        
def make_adjacency_from_incidence(B: np.ndarray, directed: bool=True, exclude_self_loops: bool=False) -> np.ndarray:
    """Create an adjacency matrix from an incidence matrix.

    Parameters
    ----------
    B : np.ndarray
        Incidence matrix of shape (n_edges, n_nodes).
    directed : bool, optional
        If True, return a directed adjacency matrix. If False, return an undirected adjacency matrix.
    exclude_self_loops : bool, optional
        If True, exclude self-loops from the adjacency matrix.

    Returns
    -------
    np.ndarray
        Adjacency matrix of shape (n_edges, n_edges).
    """
    Bminus = np.zeros_like(B)
    Bminus[B < 0] = -B[B < 0]
    Bplus = np.zeros_like(B)
    Bplus[B > 0] = B[B > 0]

    result = Bplus @ Bminus.T

    if not directed:
        result = result + result.T

    if exclude_self_loops:
        np.fill_diagonal(result, 0)     

    return result




from inspect import signature
def copy_signature(otherfunc):

    def actual_decorator(func):

        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        wrapper.__signature__ = signature(otherfunc)
        return wrapper

    return actual_decorator


