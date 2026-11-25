import sympy as sy

from sympy.vector import CoordSys3D, cross
from .parallelepipedal_elements_field_functions import make_3DVector
from .miscellanea import sanitize_expr_name


from sympy.vector  import Vector
from numpy.typing  import ArrayLike
from typing import Callable, Protocol

from scipy.constants import mu_0
import numpy as np



R = CoordSys3D("R")


def geomB_fil_x(x:sy.Symbol,y:sy.Symbol, z:sy.Symbol, xprime1:sy.Symbol, xprime2:sy.Symbol, yprime:sy.Symbol, zprime:sy.Symbol):
    R = sanitize_expr_name("R", CoordSys3D)
    xprime = sanitize_expr_name("xprime", lambda x: sy.Symbol(x, real=True))

    Iversor = make_3DVector([1,0,0], R)
    return sy.integrate(cross(Iversor, make_3DVector([x-xprime, y-yprime, z-zprime], R)).to_matrix(R)/((x-xprime)**2+(y-yprime)**2+(z-zprime)**2)**sy.Rational(3,2), (xprime, xprime1, xprime2))


def create_isometry_from_direction3D_GramShmidt(e1_image: sy.Matrix | ArrayLike) -> sy.Matrix:
    return sy.Matrix(sy.Matrix.orthogonalize(sy.Matrix(e1_image).T,*[sy.Matrix(sy.eye(3).row(i)) for i in range(3)], normalize=True)).T

def create_isometry_from_direction_nullspace(e1_image: sy.Matrix | ArrayLike) -> sy.Matrix:
    e1_image = sy.Matrix(e1_image)
    otherbasevectors = e1_image.T.nullspace()

    return sy.Matrix([v.normalized().T for v in [e1_image] + otherbasevectors]).T


# class BfuncProtocol:

#     def __call__(self, r_eval:sy.Matrix, r_src:sy.Matrix, *args:list[sy.Expr]) -> sy.Matrix:
#         ...



# def rotate_field_line_source(rot:sy.Matrix, B_func:BfuncProtocol, x_eval:sy.Matrix, x_src:sy.Matrix, *B_args:list[sy.Expr]):
#     assert rot.shape == (3,3)

#     return rot.det() * rot * B_func(rot.inv()*x_eval, rot.inv()*x_src, *B_args)

from .miscellanea import sanitize_symbols


rot_ijs = sy.symbols(" ".join([r"R_{" + f"{i}{j}" r"}" for j in range(1,4) for i in range(1,4) ]), real=True)
rot_implicit = sy.Matrix([rot_ijs[i*3:i*3+3] for i in range(3)])

# display(rot_implicit)


def geomB_fil_generaldirection(x:sy.Symbol,y:sy.Symbol,z:sy.Symbol, xprime1:sy.Symbol,xprime2:sy.Symbol, yprime1:sy.Symbol,yprime2:sy.Symbol, zprime1:sy.Symbol,zprime2:sy.Symbol):

    """
    returns symbolic geometric integration of Biot-Savart kernel for a current line from (xprime1,yprime1,zprime1) to (xprime2, yprime2, zprime2).
    The result of this function must be multiplied by I/(4pi*mu0) to obtain te actual field, just as it is for B_fil_x.
    """

    filament_line = sy.Matrix([xprime2-xprime1, yprime2-yprime1, zprime2-zprime1])
    filament_direction = filament_line.normalized()

    
    rot = create_isometry_from_direction_nullspace(filament_direction)

    coords = rot_implicit.inv() * sy.Matrix([x, y, z])
    coords1 = rot_implicit.inv() * sy.Matrix([xprime1, yprime1, zprime1])
    coords2 = rot_implicit.inv() * sy.Matrix([xprime2, yprime2, zprime2])

    subsdict = {rot_ijs[i*3+j]: rot.row(i).col(j)[0] for j in range(3) for i in range(3)}

    xprime1_forcalc = coords1[0].subs(subsdict)
    xprime2_forcalc = coords2[0].subs(subsdict)
    yprime_forcalc = coords1[1].subs(subsdict)
    zprime_forcalc = coords1[2].subs(subsdict)
    x_forcalc = coords[0].subs(subsdict)
    y_forcalc = coords[1].subs(subsdict)
    z_forcalc = coords[2].subs(subsdict)

    return (rot_implicit.det() * rot_implicit *geomB_fil_x(x_forcalc, y_forcalc, z_forcalc, xprime1_forcalc, xprime2_forcalc, yprime_forcalc, zprime_forcalc)).subs(subsdict)



x,y,z, xprime, yprime, zprime, xprime1,xprime2, yprime1,yprime2, zprime1,zprime2 = sy.symbols(r"x,y,z, x', y', z' {x_1}',{x_2}', {y_1}',{y_2}', {z_1}',{z_2}'", real = True)

geomB_fil_Jx_integral = sy.simplify(geomB_fil_generaldirection(x, y,z, xprime1, xprime2, yprime, yprime, zprime, zprime))
geomB_fil_Jy_integral = sy.simplify(geomB_fil_generaldirection(x, y,z, xprime, xprime, yprime1, yprime2, zprime, zprime))



geomB_fil_Jx_integral_calc = sy.lambdify((x, y,z, xprime1, xprime2, yprime, zprime), tuple(geomB_fil_Jx_integral), modules=[{"polar_lift": lambda z: z}, "numpy"])
def B_fil_Jx_integral_func(x:ArrayLike, y:ArrayLike,z:ArrayLike, xprime1:float | np.floating, xprime2:float | np.floating, yprime:float | np.floating, zprime:float | np.floating ,I:float | np.floating=1, onaxis_abs_tolerance=0):
    x,y,z = [np.asarray(v) for v in [x,y,z]]
    assert x.shape == y.shape == z.shape, "must provide input vectors with the same shape"

    onaxis_mask = np.all([np.isclose(y, yprime, atol=onaxis_abs_tolerance),np.isclose(z, zprime, atol=onaxis_abs_tolerance)],axis=0)

    onaxis_mask [((x-xprime1)*(x-xprime2) <=0) & onaxis_mask] = False

    tupleout = geomB_fil_Jx_integral_calc(x, y,z, xprime1, xprime2, yprime, zprime)
    
    arrayout =  np.vstack(
        [
            np.broadcast_to(np.asarray(v), np.array(x).shape) for v in tupleout
        ]
    )
    arrayout[:,onaxis_mask] = 0
    return I*mu_0/( 4*np.pi)*arrayout


geomB_fil_Jy_integral_calc = sy.lambdify((x, y,z, yprime1, yprime2, xprime, zprime), tuple(geomB_fil_Jy_integral), modules=[{"polar_lift": lambda z: z}, "numpy"])
def B_fil_Jy_integral_func(x:ArrayLike, y:ArrayLike,z:ArrayLike, yprime1:float | np.floating, yprime2:float | np.floating, xprime:float | np.floating, zprime:float | np.floating, I:float | np.floating=1, onaxis_abs_tolerance=0):
    x,y,z = [np.asarray(v) for v in [x,y,z]]
    assert x.shape == y.shape == z.shape, "must provide input vectors with the same shape"

    onaxis_mask = np.all([np.isclose(x, xprime, atol=onaxis_abs_tolerance),np.isclose(z, zprime, atol=onaxis_abs_tolerance)],axis=0)

    onaxis_mask [((y-yprime1)*(y-yprime2) <=0) & onaxis_mask] = False

    tupleout = geomB_fil_Jy_integral_calc(x, y,z, yprime1, yprime2, xprime, zprime)
    
    arrayout =  np.vstack(
        [
            np.broadcast_to(np.asarray(v), np.array(x).shape) for v in tupleout
        ]
    )
    arrayout[:,onaxis_mask] = 0
    return I*mu_0/( 4*np.pi)*arrayout