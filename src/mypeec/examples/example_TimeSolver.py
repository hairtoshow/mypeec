"""Run the time-solver example with or without a voltage constraint.

Run the default voltage-constrained case with
``python -m mypeec.examples.example_TimeSolver``.
"""

import pickle
from importlib.resources import files

import numpy as np
import sympy as sy
from numpy.typing import ArrayLike

from ..create_sources import (
    augment_cgraph_Vedge,
    make_Idots_symbolic_func,
    make_Vs_from_callable_or_constant,
)
from ..solverclasses import ImplicitTimeSolver


Jc_REBCO = 1e-9
rho0 = 1e-16
n_REBCO = 40
m_REBCO = 9
rho_copper = 1.68e-8
rho_N = rho_copper * 2


def SC_rho(J, Jc, rho_0, rho_N, m, n):
    log_J_ratio = np.log(np.maximum(np.abs(J), np.finfo(float).tiny)) - np.log(Jc)
    log_rho_p = np.log(rho_0) + (n / m) * np.logaddexp(0, m * log_J_ratio)
    log_rho = np.log(rho_N) - np.logaddexp(0, np.log(rho_N) - log_rho_p)
    return np.exp(log_rho)


def SC_updater(
    J: ArrayLike, B: ArrayLike, T: ArrayLike, normals: ArrayLike
) -> np.ndarray:
    return SC_rho(J, Jc_REBCO, rho0, rho_N, m_REBCO, n_REBCO)


def run_case(use_Vconstraint: bool = True) -> ImplicitTimeSolver:
    """Run one time-solver case and return its solved solver instance."""
    with files("mypeec.examples").joinpath("gtracked.pkl").open("rb") as file:
        gtracked = pickle.load(file)

    nnodes_x_tot = 4
    nnodes_y = 19
    fixnode = 0
    inletnode = 0
    outletnode = nnodes_x_tot * nnodes_y - 1

    if fixnode not in gtracked.graph.nodes():
        raise ValueError(f"Fixed node {fixnode} is not in the graph")

    freq = 1e6
    solve_until = 10 / freq
    ts_eval = np.linspace(0, solve_until, 3000)

    if not use_Vconstraint:
        gtracked.update_resistance(lambda _J, _B, _T, _normals: rho_copper)

        def graph_resistances_unconstrained(I):
            gtracked.update_resistance(
                SC_updater, I, material="SC", add_self_field=False
            )
            return gtracked.get_R()

        t, Imax_symbol, f = sy.symbols("t I_max f", real=True)
        I_PS_expr = sy.sin(t * sy.pi * 2 * f) * Imax_symbol
        Is_dot = make_Idots_symbolic_func(
            gtracked,
            inletnode,
            outletnode,
            fixnode,
            I_PS_expr,
            (t, Imax_symbol, f),
        )

        Imax = 1e3
        time_solver = ImplicitTimeSolver(
            gtracked.get_incidence().T,
            gtracked.get_R(),
            gtracked.get_L(),
            fixnode=fixnode,
        )
        time_solver.compute_global_scaling(freq, Iref=Imax)
        deltaVs = np.zeros(time_solver.Amat.shape[0])
        time_solver.solve(
            [0, solve_until],
            lambda t: Is_dot(t, Imax, freq),
            deltaVs,
            t_eval=ts_eval,
            update_R_function=graph_resistances_unconstrained,
            displaystats_kwargs={"avg_speed": 500},
            solver_kwargs={"jac": time_solver.compute_jac},
        )
    else:
        gtracked_aug = augment_cgraph_Vedge(
            gtracked, (inletnode, outletnode), False
        )
        gtracked_aug.update_resistance(
            lambda _J, _B, _T, _normals: rho_copper, material="SC"
        )

        Vmax = 1e10
        Vs_c = make_Vs_from_callable_or_constant(
            gtracked_aug,
            outletnode,
            inletnode,
            lambda t: Vmax * np.sin(t * np.pi * 2 * freq),
        )["constraint"]

        Amat_aug = gtracked_aug.get_incidence().T
        is_Vconstr = gtracked_aug.get_is_Vconstraint()
        Amat_phys = Amat_aug[~is_Vconstr, :]
        Amat_constr = Amat_aug[is_Vconstr, :]
        Rmat_phys = gtracked_aug.get_R(select_physical=True)
        Lmat_phys = gtracked_aug.get_L(select_physical=True)

        time_solver = ImplicitTimeSolver(
            Amat_phys,
            Rmat_phys,
            Lmat_phys,
            fixnode=fixnode,
            Amat_c=Amat_constr,
        )
        time_solver.compute_global_scaling(freq, Vmax)
        time_solver.initialize_matrices()

        Is_dot = np.zeros(time_solver.Amat_complete_grounded.shape[1])
        deltaVs = np.zeros(time_solver.Amat.shape[0])
        time_solver.solve(
            [0, solve_until],
            Is_dot,
            deltaVs,
            Vs_c,
            dense_output=False,
            t_eval=ts_eval,
            displaystats_kwargs={"avg_speed": 500},
            update_R_function=None,
            solver_kwargs={"jac": time_solver.compute_jac},
        )

    if not time_solver.sol.success:
        raise RuntimeError(f"Time integration failed: {time_solver.sol.message}")

    return time_solver


def run_current_driven_case() -> ImplicitTimeSolver:
    """Run the case without a voltage constraint and return its solver."""
    return run_case(use_Vconstraint=False)


def run_voltage_constrained_case() -> ImplicitTimeSolver:
    """Run the voltage-constrained case and return its solver."""
    return run_case(use_Vconstraint=True)


def main() -> ImplicitTimeSolver:
    """Run and return the default voltage-constrained example."""
    return run_voltage_constrained_case()


if __name__ == "__main__":
    main()
