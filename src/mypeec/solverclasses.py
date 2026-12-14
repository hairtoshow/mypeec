import numpy as np

from typing import Any, Callable, Hashable, Iterable
from numpy.typing import  ArrayLike



from collections.abc import Sequence

from scipy.interpolate import PchipInterpolator

from sympy import Expr, lambdify


from warnings import warn
import warnings

import pandas as pd

from time import perf_counter
from IPython.display import display, Markdown, DisplayHandle
from collections import deque

from scipy.optimize._numdiff import approx_derivative

from scipy.integrate import solve_ivp

from scipy.linalg import block_diag

from uuid import uuid4



def sort_arraydatay_vs_x(data_x, data_y):
    df = pd.DataFrame({"x":data_x} |  {f"y_{i}":d for i,d in enumerate(np.transpose(data_y))})

    df_groups = df.groupby(df.x, as_index=False, sort=True).mean()

    return df_groups.x.to_numpy(), df_groups.iloc[:,1:]

def make_grounded_Amat(Amat:np.ndarray, which_node:int):
    return Amat[:,list(range(0, which_node)) + list(range(which_node+1,Amat.shape[1]))]



class FreqSolver:

    def __init__(self, Amat:ArrayLike, Rmat:ArrayLike, Lmat:ArrayLike, **kwargs):
        Amat, Rmat, Lmat = [np.array(mat) for mat in (Amat, Rmat, Lmat)]
        for arr in (Amat, Rmat, Lmat):
            assert len(arr.shape) == 2

        assert Rmat.shape == Lmat.shape
        assert Amat.shape[0] == Rmat.shape[0]

        self.Amat, self.Rmat, self.Lmat = (Amat, Rmat, Lmat)
        self._frozen =True 

        self.__dict__.update(**kwargs)

    def __setattr__(self, name:str, value:Any):
        if getattr(self, "_frozen", False):
            if name in ["Amat", "Rmat", "Lmat"]:
                raise AttributeError(f"attribute {name} is frozen")
        super().__setattr__(name, value)


    def set_ground_node(self, groundnode_index=None):
        if groundnode_index is not None:
            self.groundnode = groundnode_index
        self.Amat_grounded = make_grounded_Amat(self.Amat, self.groundnode)

    def get_admittance_full(self, omega=None, returnArray = False):
        if omega is not None:
            self.omega = omega
        self.admittance_full = np.block([[-self.Amat_grounded, -(self.Rmat + 1j*self.omega*self.Lmat)], [np.zeros((self.Amat_grounded.shape[1], self.Amat_grounded.shape[1])), -self.Amat_grounded.T]])

        if returnArray:
            return self.admittance_full

    def set_fixed_voltage(self, node: int, value: float | np.number):
        voltages_dict = getattr(self, "voltages_dict", {})
        if not voltages_dict:
            self.voltages_dict = {node: value}
        else:
            voltages_dict[node] = value

    def set_fixed_current(self, nodein: int, nodeout: int, value: float | np.number):
        currents_dict = getattr(self, "currents_dict", {})
        if not currents_dict:
            self.currents_dict = {(nodein, nodeout): value}
        else:
            currents_dict[(nodein, nodeout)] = value

    def create_constraints_vector(self, returnArray=False):
        nodes_cnstr_len = self.Amat.shape[1]
        edges_cnstr_len = self.Amat.shape[0]

        c_vector = np.zeros(edges_cnstr_len + nodes_cnstr_len)


        currents_dict = getattr(self,"currents_dict", {})
        voltages_dict = getattr(self, "voltages_dict", {})


        for n, value in voltages_dict.items():
            c_vector[n] = value

        for (nin, nout), value in currents_dict.items():
            c_vector[edges_cnstr_len + nin] = -value
            c_vector[edges_cnstr_len + nout] = value



        self.c_vector = c_vector[[*range(0,self.groundnode+edges_cnstr_len), *range(self.groundnode+1+edges_cnstr_len, c_vector.shape[0])]]

        if returnArray:
            return self.c_vector


    def solve(self):
        self.s_vector =  np.linalg.inv(self.admittance_full) @ self.c_vector


        




class ImplicitTimeSolver:
    Amat: np.ndarray
    Rmat: np.ndarray
    Lmat: np.ndarray
    fixnode: int


    def __init__(self, Amat: ArrayLike, Rmat: ArrayLike, Lmat: ArrayLike, fixnode: int | None = None, Amat_c: ArrayLike | None = None):
        self.Amat = np.array(Amat)
        self.Rmat = np.array(Rmat)
        self.Lmat = np.array(Lmat)

        self.compute_global_scaling(1,1)

        
        assert self.Amat.ndim == 2, "Amat must be a 2D array"
        assert self.Rmat.ndim == 2, "Rmat must be a 2D array"
        assert self.Lmat.ndim == 2, "Lmat must be a 2D array"
        assert self.Rmat.shape == self.Lmat.shape, "Rmat and Lmat must have the same shape"
        assert self.Amat.shape[0] == self.Rmat.shape[0], "Amat and Rmat must have the same number of rows"
        
        self.Amat_c = np.array(Amat_c) if Amat_c is not None else np.empty((0,self.Amat.shape[1]))

        self.Amat_complete = np.vstack([self.Amat, self.Amat_c])
        

        if fixnode is not None:
            self.fixnode = fixnode
            self.ground_node(fixnode)
        else:
            warn("ungrounded circuit")
        
        self.initialize_matrices()

        self.deltaVs = None
        self.deltaVs_c = None
        self.Is_dot = None

        self.dis = type(self).displayer()

        self.compute_global_scaling(1) # just to set all reference values to 1 to begin with (self.fref, self.Iref, self.Vref). Call function again with proper values before solution


    def ground_node(self, node_index: int):
        # self.Amat_grounded = make_grounded_Amat(self.Amat, node_index)
        self.Amat_complete_grounded = make_grounded_Amat(self.Amat_complete, node_index)

    def initialize_matrices(self, Rmat:np.ndarray | None = None, Lmat:np.ndarray | None = None):
        if Rmat is not  None:
            self.Rmat[:,:] = Rmat
        if Lmat is not None:
            self.Lmat[:,:] = Lmat
        self.Rmat_complete = np.array(block_diag(self.Rmat, np.zeros([self.Amat_c.shape[0]]*2)))
        self.Lmat_complete = np.array(block_diag(self.Lmat, np.zeros([self.Amat_c.shape[0]]*2))) 


        self.update_R_func = None


        self.L_kernel = np.array(np.block([[-self.Amat_complete_grounded, -self.Lmat_complete],[np.zeros([self.Amat_complete_grounded.shape[1]]*2), -self.Amat_complete_grounded.T]]))
        # vselectedges = np.hstack([np.eye(self.Amat_grounded.shape[0]), np.zeros([self.Amat_grounded.shape[1]]*2)])
        # self.jac_kernel = vselectedges.T @ self.L_kernel @ vselectedges 
        # """self.jac_kernel could be used to compute the jacobian of the system state analytically. 
        # Only useful if the resistivity of cells is assumed to only depend on the current in each cell and not on other internal variables of the system, such as self-field"""
        
    def update_Rmat(self, Rmat: np.ndarray | None = None):
        # try:
        #     self.saved_Rmats.append(np.diag(self.Rmat))
        # except:
        #     self.saved_Rmats = [np.diag(self.Rmat)]
        if Rmat is not None:
            nphysicaledges = self.Amat.shape[0]
            self.Rmat[:,:] = Rmat
            self.Rmat_complete[:nphysicaledges,:nphysicaledges] = Rmat

    


    def compute_sources_vector(self, t: ArrayLike, Idots_c: Callable | ArrayLike, deltaVs: Callable | ArrayLike, deltaVs_c = None) -> list[np.ndarray]:

        t = np.array(t)
        assert len(t.shape) <=1
        t = np.reshape([t], (-1,1))
        
        if callable(Idots_c):
            try:
                Idots_c_val = Idots_c(t)
            except (TypeError, ValueError) as e:
                if isinstance(t, Iterable):
                    Idots_c_val = [Idots_c(tt) for tt in t]
                else:
                    raise e

        else:
            Idots_c_val  = Idots_c
            
        if callable(deltaVs):
            
            try:
                deltaVs_val = deltaVs(t)
            except (TypeError, ValueError) as e:
                if isinstance(t, Iterable):
                    deltaVs_val = [deltaVs(tt) for tt in t]
                else:
                    raise e
        else:
            deltaVs_val = deltaVs
            
        if deltaVs_c is None:
            deltaVs_c_val = np.empty(0)

        else:
            if callable(deltaVs_c):
                try:
                    deltaVs_c_val = deltaVs_c(t)
                except (TypeError, ValueError) as e:
                    if isinstance(t, Iterable):
                        deltaVs_c_val = [deltaVs_c(tt) for tt in t]
                    else:
                        raise e
            else:
                deltaVs_c_val = deltaVs_c


        arrays = [np.array(Idots_c_val)/self.Iref, np.array(deltaVs_val)/self.Vref, np.array(deltaVs_c_val)/self.Vref]
        

        for a in arrays :
            assert len(a.shape) <=2


        if isinstance(t, Iterable):
            lent = len(t)
            return [(lambda arr: np.broadcast_to(arr, (lent, arr.shape[1])))(np.atleast_2d(a)) for a in arrays]
        else: 
            return arrays




    

    def compute_sources(self, t:float | np.number, Idots_c:Callable | ArrayLike, deltaVs:Callable | ArrayLike, deltaVs_c=None):
        if callable(Idots_c):
            Idots_c_val = Idots_c(t)
        else:
            Idots_c_val  = Idots_c
        if callable(deltaVs):
            deltaVs_val = deltaVs(t)
        else:
            deltaVs_val = deltaVs

        if deltaVs_c is None:
            deltaVs_c_val = np.empty(0)
        else:
            if callable(deltaVs_c):
                deltaVs_c_val = deltaVs_c(t)
            else:
                deltaVs_c_val = deltaVs_c

        return np.array(Idots_c_val)/self.Iref, np.array(deltaVs_val)/self.Vref, np.array(deltaVs_c_val)/self.Vref

    def compute_global_scaling(self, f_ref: float | np.number=1, Vref:float | np.number  | None = None, Iref:float | np.number | None = None): # method aimed at reducing the intensity of  
        self.f_ref = f_ref
        Ravg = np.exp(np.mean(np.log(np.diag(self.Rmat))))
        Lavg = np.linalg.matrix_norm(self.Lmat)

        if Iref is None:
            if Vref is None:
                self.Iref = 1
                self.Vref = 1
            else:
                self.Vref = Vref
                self.Iref = 1 # self.Vref/np.sqrt((Lavg*self.f_ref)**2 + Ravg**2)

        else:
            if Vref is None:
                self.Iref = Iref
                self.Vref = 1# self.Iref*np.sqrt((Lavg*self.f_ref)**2 + Ravg**2)
            else:
                raise ValueError("only one out of Vref and Iref may be provided")
                # self.Iref = Iref
                # self.Vref = Vref


    def compute_jac(self, t, I, Idots_c, deltaVs, deltaVs_c):
        
        J =  approx_derivative(lambda x: self.calc_Idot(t, x, Idots_c, deltaVs, deltaVs_c), I)

        try:
            self.Js.append(J)
        except:
            self.Js = [J]

        return J
    

    
    # def compute_jac(self, t, I, Rprime: Callable | ArrayLike):
    #     """
    #     R is assumed to be diagonal and only depend on the current in the single cell
    #     """
    #     if self.update_R_func is not None:
    #         self.update_Rmat(self.update_R_func(I))

    #     if isinstance(Rprime, Callable):
    #         Rprime_val = Rprime(t)
    #     else:
    #         Rprime_val = np.array(Rprime)

    #     s = Rprime_val.shape
    #     assert len(s)==2
    #     assert s[0] == s[1]

    #     if s[0] == self.Amat.shape[0]:
    #         Rprime_val = np.array(block_diag(Rprime_val, np.zeros(self.Amat_c.shape[0])))
    #     else:
    #         assert s[0] == self.Amat_complete_grounded.shape[0] 


    #     rs  = np.diag(self.Rmat)
    #     rsprime = np.diag(Rprime_val)


    #     dRI_dI = rsprime * I + rs

    #     bigvector_c = np.vstack([dRI_dI, np.zeros([self.Amat_complete_grounded.shape[1],self.Amat_complete_grounded.shape[0]])])

    #     bigvector_s = np.linalg.solve(self.L_kernel, bigvector_c.T).T
        
    #     return bigvector_s[-self.Amat_complete_grounded.shape[0]:]

    

    def compute_conditioning(self):
        Lsums = np.sum(np.abs(self.Lmat), axis=1)
        Rs = np.diag(self.Rmat)

        D = np.ones(self.Amat_complete_grounded.shape[0])

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=r".*divide by zero encountered in log.*",
                category=RuntimeWarning
            )

            # logs = np.log([Rs[:self.Amat.shape[0]], Lsums[:self.Amat.shape[0]]*self.f_ref])
            # whichlog = np.argmax(np.abs(logs), axis=0)
        


            # D[:self.Amat.shape[0]] = np.exp(logs[whichlog, np.arange(logs.shape[1])])#np.sqrt(Rs[:self.Amat.shape[0]]**2+(Lsums[:self.Amat.shape[0]]*self.f_ref)**2)

            #D[:self.Amat.shape[0]] = np.exp(np.mean(np.log([Rs[:self.Amat.shape[0]], Lsums[:self.Amat.shape[0]]*self.f_ref]),axis=0))#np.sqrt(Rs[:self.Amat.shape[0]]**2+(Lsums[:self.Amat.shape[0]]*self.f_ref)**2)

            D[:self.Amat.shape[0]] = Lsums * self.f_ref

            return np.sqrt(D)

    

    def evolution (self, t, I, Idots_c, deltaVs, deltaVs_c=None):

        if self.displaystats:
            self.dis.updatestats(t)
        

        if self.update_R_func is not None:
            # I_phys = I[:self.Amat.shape[0]] * self.Iref
            self.update_Rmat(self.update_R_func(I*self.Iref))

        d = self.compute_conditioning()

        Idots_c_val, deltaVs_val, deltaVs_c_val = self.compute_sources(t, Idots_c, deltaVs, deltaVs_c)

        deltaVs_complete = np.concatenate([deltaVs_val, deltaVs_c_val])
        
        bigvector_c = np.concatenate([(deltaVs_complete + (self.Rmat_complete@I))/d  , Idots_c_val])
        L_kernel = np.copy(self.L_kernel)
        L_kernel[:self.Amat_complete_grounded.shape[0]] =  L_kernel[:self.Amat_complete_grounded.shape[0]]/d[:,None]
        L_kernel[:,-self.Amat_complete_grounded.shape[0]:] = L_kernel[:,-self.Amat_complete_grounded.shape[0]:] /d[None, :]
        bigvector_s = np.linalg.solve(L_kernel , bigvector_c)
    
        try:
            self.Lkernels.append(L_kernel)
        except:
            self.Lkernels = [L_kernel]


        return (bigvector_s[-self.Amat_complete_grounded.shape[0]:])/d, bigvector_s[:self.Amat_complete_grounded.shape[1]]




    def evolution_vector(self, t: ArrayLike, I, Idots_c, deltaVs, deltaVs_c=None):
  


        Idots_c_val, deltaVs_val, deltaVs_c_val = self.compute_sources_vector(t, Idots_c, deltaVs, deltaVs_c)

        deltaVs_complete = np.hstack([deltaVs_val, deltaVs_c_val])

                
        bigvector_c = np.hstack([deltaVs_complete + np.tensordot(self.Rmat_complete,I, 1).T , Idots_c_val])
        bigvector_s = np.linalg.solve(self.L_kernel, bigvector_c.T).T
    

        return bigvector_s[:,-self.Amat_complete_grounded.shape[0]:], bigvector_s[:,:self.Amat_complete_grounded.shape[1]]
        
  




    def calc_Idot(self, t, I, Idots_c, deltaVs, deltaVs_c=None):
        return self.evolution(t, I, Idots_c, deltaVs, deltaVs_c)[0]


    def calc_V(self, t, I, Idots_c, deltaVs, deltaVs_c=None):
        return self.evolution(t, I, Idots_c, deltaVs, deltaVs_c)[1]
        
    def calc_V_vector(self, t, I, Idots_c, deltaVs, deltaVs_c=None):
        return self.evolution_vector(t, I, Idots_c, deltaVs, deltaVs_c)[1]
        

    def complete_Is(self, I:ArrayLike):
        return np.concatenate([I, np.zeros(self.Amat_c.shape[0])])


    def solve(self, t_span: Sequence[float | np.number] , Idots_c, deltaVs,  deltaVs_c = None, I0=None, t_eval=None, dense_output:bool=True, update_R_function: Callable | None =None, displaystats_kwargs={}, solver_kwargs={}):
        assert len(t_span) == 2 
        # self.updated_sources = False
        if I0 is None:
            I0 = np.zeros(self.Amat_complete_grounded.shape[0])

        I0 = I0/self.Iref

        ii, vv, vc = self.compute_sources(t_span[0], Idots_c, deltaVs, deltaVs_c)
        for arr in [ii, vv,vc]:
            assert isinstance(arr, np.ndarray)
        assert vc.shape[0] == self.Amat_c.shape[0]

        self.Idots_c = Idots_c
        self.deltaVs = deltaVs
        self.deltaVs_c = deltaVs_c


        self.I_interp = None
        self.V_interp = None

        
        
        self.displaystats = True
        self.update_R_func = update_R_function

        self.dis.set_display_parameters(t_span, **displaystats_kwargs)

        self.sol = solve_ivp(self.calc_Idot, 
                             np.array(t_span), 
                             I0, 
                             method="Radau",
                             t_eval=t_eval,
                             dense_output=dense_output,
                             args=( self.Idots_c, self.deltaVs, self.deltaVs_c),
                             **solver_kwargs
                             )

        self.displaystats = False
    def sol_I(self, t, only_phys=False):
        
        t = np.array(t)
        if len(t.shape) == 0:
            t = np.expand_dims(t, 0)
        if self.sol.sol is not None:
            result =  self.sol.sol(t).T*self.Iref
        else:
            if self.I_interp is None:
                ts, Is = sort_arraydatay_vs_x(self.sol.t, self.sol.y.T)
                self.I_interp = PchipInterpolator(ts, Is*self.Iref)
    
            result = self.I_interp(t)
        if only_phys:
            result = result[:,-self.Amat_complete_grounded.shape[0]:result.shape[1]-self.Amat_c.shape[0]]
        
        return result


    def sol_V(self, t):
        t = np.array(t)
        if len(t.shape) == 0:
            t = np.expand_dims(t, 0)
        if self.V_interp is None:
            Vs = self.calc_V_vector(self.sol.t, self.sol.y, self.Idots_c, self.deltaVs, self.deltaVs_c)#np.array([self.calc_V(tt, I, self.Idots_c, self.deltaVs, self.deltaVs_c) for tt, I in zip(self.sol.t, self.sol.y.T)])
            ts, Vs = sort_arraydatay_vs_x(self.sol.t, Vs)
            self.V_interp = PchipInterpolator(ts, Vs*self.Vref)
        return self.V_interp(t)
            





    class displayer:

        registered_ids = set()


        def __init__(self):
            new_id = str(uuid4())
            while new_id in type(self).registered_ids:
                new_id = str(uuid4())
            self.handle_id = new_id
            type(self).registered_ids.add(self.handle_id)

            self.handle = DisplayHandle(display_id=self.handle_id)

        def create_new_display(self):
            new_id = str(uuid4())
            while new_id in type(self).registered_ids:
                new_id = str(uuid4())
            self.handle_id = new_id
            type(self).registered_ids.add(self.handle_id)

            self.handle = DisplayHandle(display_id=self.handle_id)
    
        
        def set_display_parameters(self, time_span:Sequence[float | np.number], elapsed_t:bool=True, avg_speed:int | np.integer = 10, missing_time_estimate:bool = True, update_every:float=0.1):
            
            assert len(time_span) == 2
            self.time_span = time_span
            # self.handle = DisplayHandle(display_id=self.handle_id)

            self.displaydata = {
                                "start_t":perf_counter(),
                                "store_last_tsols":deque([self.time_span[0]]),
                                "min_missing_time": np.finfo(np.float64).max,
                                "max_missing_time": np.finfo(np.float64).min}
    
    
            self.displaydata["store_last_ts"] = deque([self.displaydata["start_t"]])
            self.displaydata["last_update_t"] = None

            self.elapsed_t = elapsed_t
            self.avg_speed = avg_speed
            self.missing_time_estimate = missing_time_estimate
            self.update_every = update_every


            

            

            



        def updatestats(self, t:float | np.number):
            t_now = perf_counter()

            printstr = f"t_calc: {t:.1e}" # we skip units: maybe the solver uses rescaled time

            if self.elapsed_t:
                printstr += f"<br>elapsed_t: {t_now-self.displaydata["start_t"]:.1e} s"

            
            for l, val in zip([self.displaydata[k] for k in ["store_last_ts", "store_last_tsols"]], [t_now, t]):
                l.append(val)
                if len(l) > max(self.avg_speed,2):
                    l.popleft()

                    
            if self.avg_speed >= 2:

                tsol_over_tcalc = np.diff(self.displaydata["store_last_tsols"])/np.diff(self.displaydata["store_last_ts"])
                tsol_over_tcalc_mean = np.mean(tsol_over_tcalc[np.isfinite(tsol_over_tcalc)])
                printstr += f"<br>avg speed last {self.avg_speed:d} iterations: {tsol_over_tcalc_mean:.1e}"

                if self.missing_time_estimate:

                    missing_time = (self.time_span[1] - t) / tsol_over_tcalc_mean if not np.isclose(tsol_over_tcalc_mean, 0) else np.nan

                    printstr += f"<br>missing calculation time: {missing_time:.1e} s"#, min: {self.displaydata["min_missing_time"]:.1e} s, max: {self.displaydata["max_missing_time"]:.1e}"

            if self.displaydata["last_update_t"] is None:
                self.displaydata["last_update_t"] = self.displaydata["store_last_ts"][-1]
                self.handle.display(Markdown(printstr))
            elif (self.displaydata["store_last_ts"][-1] - self.displaydata["last_update_t"]) > self.update_every:
                self.displaydata["last_update_t"] = self.displaydata["store_last_ts"][-1]
                self.handle.update(Markdown(printstr))
                
                

