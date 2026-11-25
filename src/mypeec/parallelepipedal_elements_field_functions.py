import sympy as sy
import matplotlib.pyplot as plt
from .miscellanea import make_symbolic_callable

from sympy.vector import Vector, cross, CoordSys3D
from numpy.typing import ArrayLike





def display_sy(expression: sy.Basic) -> None:
    """Show a SymPy expression as formatted math in a Matplotlib window."""
    latex = sy.latex(expression)
    figure_width = max(6.0, len(latex) * 0.12)
    _, ax = plt.subplots(figsize=(figure_width, 1.8))
    ax.text(0.5, 0.5, f"${latex}$", ha="center", va="center", fontsize=20)
    ax.set_axis_off()
    plt.show()



a1, a2, a, b1, b2, b, c1, c2, c,  x, y, z = sy.symbols("a_1 a_2 a b_1 b_2 b c_1 c_2 c x y z", real = True)
r, R = sy.symbols("r R", positive=True)

r_expr = sy.sqrt((x-a)**2 + (y-b)**2 + (z-c)**2)

A_kernel_brick_two_brackets = make_symbolic_callable((y-b)*(z-c)*sy.atanh((x-a)/r))
A_kernel_brick_one_bracket = make_symbolic_callable((z-c)**2/2*sy.atanh((x-a)*(y-b)/(r*(z-c))))


A_kernel_Rocheplaut_indef =  \
    A_kernel_brick_two_brackets({y:y, b:b, z:z, c:c, x:x, a:a, r:r}) + \
    A_kernel_brick_two_brackets({y:x, b:a, z:z, c:c, x:y, a:b, r:r}) + \
    A_kernel_brick_two_brackets({y:x, b:a, z:y, c:b, x:c, a:z, r:r}) - \
    A_kernel_brick_one_bracket({z:z, c:c, x:x, a:a, y:y, b:b, r:r, z:z, c:c}) - \
    A_kernel_brick_one_bracket({z:x, c:a, x:c, a:z, y:y, b:b, r:r, z:x, c:a}) - \
    A_kernel_brick_one_bracket({z:y, c:b, x:c, a:z, y:x, b:a, r:r, z:y, c:b})

from sympy.vector import CoordSys3D

N = CoordSys3D("N")

mu0, thickness = sy.symbols(r"\mu_0 t", positive = True)

Jx,Jy,Jz = sy.symbols(r"J_x J_y J_z", real = True)

J = sy.Symbol("J", real=True)











R = CoordSys3D("R")

def make_3DVector(arg: Vector | sy.Matrix | ArrayLike, rif:CoordSys3D):
    if isinstance(arg, Vector):
        return arg
    argmat = sy.Matrix(arg)
    assert argmat.shape == (3,1)
    return argmat[0]*rif.i + argmat[1]*rif.j + argmat[2]*rif.k



def get_rotation_fromxzimages(ex_image:Vector | sy.Matrix | ArrayLike, ez_image:Vector | sy.Matrix | ArrayLike):

    ex_image = make_3DVector(ex_image, R)
    ez_image = make_3DVector(ez_image, R)

    ex_image = ex_image.normalize()
    ez_image = ez_image.normalize()


    ey_image = cross(ez_image, ex_image).normalize()

    rot = sy.Matrix([[vec.coeff(versor) for versor in [R.i, R.j, R.k]] for vec in [ex_image, ey_image, ez_image]]).T
    assert sy.Abs(rot.det()) == 1, "transformation is not an isometry, check image vectors"

    return rot


B_Genot_thin_cell_y_Jx_integral_function = make_symbolic_callable(\
    (-mu0*thickness*Jx/(4*sy.pi) * sy.atanh((a-x)/r)).subs(r, r_expr))
B_Genot_thin_cell_z_Jx_integral_function =make_symbolic_callable(\
    (-mu0*thickness*Jx/(4*sy.pi) * sy.atanh((a-x)*(c-z)/((b-y)*r))).subs(r, r_expr))

def B_Genot_thin_cell_Jx_integral_function (x_,y_,z_, a_,b_,c_):
    return \
    R.j*B_Genot_thin_cell_y_Jx_integral_function({x:x_,y:y_,z:z_, a:a_,b:b_,c:c_,Jx:J,mu0:mu0,thickness:thickness})+\
    R.k*B_Genot_thin_cell_z_Jx_integral_function({x:x_,y:y_,z:z_, a:a_,b:b_,c:c_,Jx:J,mu0:mu0,thickness:thickness})




def rotate_Genot(ex_image:Vector | sy.Matrix | ArrayLike, ez_image:Vector | sy.Matrix | ArrayLike):
    """
    ex_image: sympy.vector.Vector | sympy.Matrix | ArrayLike, direction of the current flowing in the rectangular cell (analogous to x in Genot's derivation)
    ez_image: sympy.vector.Vector | sympy.Matrix | ArrayLike, direction of the cell dimension trnasverse to current flo (analogous to z in Genot's derivation)
    """

    rot = get_rotation_fromxzimages(ex_image, ez_image)
    new_evalcoords = rot.inv() * sy.Matrix([x,y,z])
    new_sourcecoords = rot.inv() * sy.Matrix([a,b,c])

    B_Genot_unrotated_3Dvec = B_Genot_thin_cell_Jx_integral_function(*new_evalcoords, *new_sourcecoords)

    return rot.det() * rot * sy.Matrix([B_Genot_unrotated_3Dvec.coeff(direction) for direction in [R.i,R.j,R.k]])

