import torch
import torch.nn as nn
# from torchdiffeq import odeint_adjoint as odeint  - Adjoint sensitivity method; may require for larger systems
from torchdiffeq import odeint  # Standard method (not adjoint) for better stability during training - direct backpropagation method

class GFLC_DynamicLoadModel(nn.Module):
    def __init__(self, initial_guesses, t_grid, v_pcc_abc_data, i_abc_data, v_dc_data, p_it_data):
        super(GFLC_DynamicLoadModel, self).__init__()
        
        # Parameter Definitions
        self.C_dc = nn.Parameter(torch.tensor(initial_guesses['C_dc'], dtype=torch.float64))
        self.tau_load = nn.Parameter(torch.tensor(initial_guesses['tau_load'], dtype=torch.float64))
        self.R_f = nn.Parameter(torch.tensor(initial_guesses['R_f'], dtype=torch.float64))
        self.L_f = nn.Parameter(torch.tensor(initial_guesses['L_f'], dtype=torch.float64))
        self.k_p_pll = nn.Parameter(torch.tensor(initial_guesses['k_p_pll'], dtype=torch.float64))
        self.k_i_pll = nn.Parameter(torch.tensor(initial_guesses['k_i_pll'], dtype=torch.float64))
        self.k_p_vdc = nn.Parameter(torch.tensor(initial_guesses['k_p_vdc'], dtype=torch.float64))
        self.k_i_vdc = nn.Parameter(torch.tensor(initial_guesses['k_i_vdc'], dtype=torch.float64))
        self.k_p_q = nn.Parameter(torch.tensor(initial_guesses['k_p_q'], dtype=torch.float64))
        self.k_i_q = nn.Parameter(torch.tensor(initial_guesses['k_i_q'], dtype=torch.float64))
        self.k_p_cc = nn.Parameter(torch.tensor(initial_guesses['k_p_cc'], dtype=torch.float64))
        self.k_i_cc = nn.Parameter(torch.tensor(initial_guesses['k_i_cc'], dtype=torch.float64))
        
        # Exogenous Inputs
        self.t_grid = t_grid
        self.v_pcc_abc_data = v_pcc_abc_data
        self.i_abc_data = i_abc_data
        self.v_dc_data = v_dc_data
        self.p_it_data = p_it_data
        # Register constants as buffers so they automatically move to the GPU with the model
        self.register_buffer('omega_n', torch.tensor(1.0, dtype=torch.float64))  # Nominal frequency in p.u.
        self.register_buffer('omega_b', torch.tensor(2*torch.pi*60, dtype=torch.float64))  # Nominal frequency in rad/s

        self.dt = (self.t_grid[1] - self.t_grid[0]).item()  # Assuming uniform time steps; used for interpolation in get_exogenous_inputs

        # Reference values for control
        self.register_buffer('V_dc_ref', torch.tensor(1.0, dtype=torch.float64))  # in p.u. based on 1.2kV base
        self.register_buffer('v_pcc_ref', torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer('Q_ref', torch.tensor(0.0, dtype=torch.float64))  # Reactive power reference - 0.0 for unity power factor mode

    @staticmethod
    def park_transform(abc, theta):
        '''
        Park Transform following the standard PSCAD convention.
        NOTE: The following could change depending on the chosen conventions and/or per-unitization.
        '''
        a, b, c = abc[0], abc[1], abc[2]

        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        cos_t_minus, sin_t_minus = torch.cos(theta - 2*torch.pi/3), torch.sin(theta - 2*torch.pi/3)
        cos_t_plus, sin_t_plus = torch.cos(theta + 2*torch.pi/3), torch.sin(theta + 2*torch.pi/3)

        q = (2.0/3.0) * (a * cos_t + b * cos_t_minus + c * cos_t_plus)  
        d = (2.0/3.0) * (a * sin_t + b * sin_t_minus + c * sin_t_plus)  
        zero = (1.0/3.0) * (a + b + c)

        return torch.stack([d, q, zero])

    @staticmethod
    def inverse_park_transform(dq0, theta):
        '''
        Inverse Park Transform following the standard PSCAD convention.
        NOTE: The following could change depending on the chosen conventions and/or per-unitization.
        '''
        d, q, zero = dq0[0], dq0[1], dq0[2]

        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        cos_t_minus, sin_t_minus = torch.cos(theta - 2*torch.pi/3), torch.sin(theta - 2*torch.pi/3)
        cos_t_plus, sin_t_plus = torch.cos(theta + 2*torch.pi/3), torch.sin(theta + 2*torch.pi/3)

        a = q * cos_t + d * sin_t + zero  
        b = q * cos_t_minus + d * sin_t_minus + zero  
        c = q * cos_t_plus + d * sin_t_plus + zero

        return torch.stack([a, b, c])

    def get_exogenous_inputs(self, t):
        '''
        Getting measurements and arranging based on the time index.
        '''
        dt = self.dt  # PSCAD time step
        idx = (t / dt).long() + 1  # +1 because we want to interpolate between idx-1 and idx
        idx = torch.clamp(idx, 1, len(self.t_grid) - 1)  # Ensure idx is within valid range for interpolation

        t0, t1 = self.t_grid[idx - 1], self.t_grid[idx]
        weight = (t - t0) / (t1 - t0)
        
        v_abc_t = torch.lerp(self.v_pcc_abc_data[:, idx - 1], self.v_pcc_abc_data[:, idx], weight)
        i_abc_t = torch.lerp(self.i_abc_data[:, idx - 1], self.i_abc_data[:, idx], weight)
        v_dc_t = torch.lerp(self.v_dc_data[idx - 1], self.v_dc_data[idx], weight)
        p_it_t = torch.lerp(self.p_it_data[idx - 1], self.p_it_data[idx], weight)
        return v_abc_t, i_abc_t, v_dc_t, p_it_t

    def system_dynamics(self, t, states):
        '''
        Dynamic Equations of the surrogate DAE/ODE for the AIDC IT load, for the specified grid condition, with the absence of any fault.
        NOTE: The following could change greatly depending on the chosen conventions and/or per-unitization.
        '''
        L_f_safe = torch.abs(self.L_f) + 1e-5  # Ensure L_f is positive and has a minimum value to avoid numerical issues L_f is p.u.
        C_dc_safe = torch.abs(self.C_dc) + 1e-5
        tau_safe = torch.abs(self.tau_load) + 1e-5 # tau usually shouldn't be ultra-small
        R_f_safe = torch.abs(self.R_f) + 1e-5

        V_dc, G_LD, theta_pll, phi_pll, phi_vdc, phi_q, phi_id, phi_iq, i_d, i_q = states
        v_abc_t, _, _, p_it_t = self.get_exogenous_inputs(t)
        v_dq0_t = self.park_transform(v_abc_t, theta_pll)
        v_pcc_d, v_pcc_q = v_dq0_t[0], v_dq0_t[1]
        P_IT = p_it_t

        V_dc_floor = torch.clamp(V_dc, min=0.01)  # Prevent division by zero or very small voltages in DC link dynamics

        # DC Link & Compute Load Dynamics
        d_V_dc = (self.omega_b / C_dc_safe) * ((1.5 * (v_pcc_d * i_d + v_pcc_q * i_q)) / V_dc_floor - (G_LD * V_dc))
        d_G_LD = (1.0 / tau_safe) * (P_IT / torch.square(self.V_dc_ref) - G_LD)
        
        # PLL Dynamics
        d_phi_pll = -self.v_pcc_ref + v_pcc_q  
        omega_pll = self.omega_n + self.k_p_pll * d_phi_pll + self.k_i_pll * phi_pll
        omega_pll = torch.clamp(omega_pll, min=0.8, max=1.2)  # Adding clamps for a realistic range of values
        d_theta_pll = omega_pll * self.omega_b  # Convert from p.u. frequency to rad/s for angle integration 

        # Outer Control dynamics
        d_phi_vdc = self.V_dc_ref - V_dc
        i_d_ref = self.k_p_vdc * d_phi_vdc + self.k_i_vdc * phi_vdc 
        d_phi_q = self.Q_ref - 1.5 * (v_pcc_d * i_q - v_pcc_q * i_d)  # Reactive power error 
        i_q_ref = self.k_p_q * d_phi_q + self.k_i_q * phi_q 

        # Inner Control dynamics
        d_phi_id = i_d_ref - i_d
        d_phi_iq = i_q_ref - i_q
        v_dm = v_pcc_d + omega_pll * L_f_safe * i_q - (self.k_p_cc * d_phi_id + self.k_i_cc * phi_id)
        v_qm = v_pcc_q - omega_pll * L_f_safe * i_d - (self.k_p_cc * d_phi_iq + self.k_i_cc * phi_iq)

        # Current Dynamics (filter dynamics assumiing L_f and R_f are the only elements in the current path)
        d_i_d = self.omega_b * (v_pcc_d - v_dm - R_f_safe * i_d + omega_pll * L_f_safe * i_q) / L_f_safe
        d_i_q = self.omega_b * (v_pcc_q - v_qm - R_f_safe * i_q - omega_pll * L_f_safe * i_d) / L_f_safe

        return torch.stack([d_V_dc, d_G_LD, d_theta_pll, d_phi_pll, d_phi_vdc, d_phi_q, d_phi_id, d_phi_iq, d_i_d, d_i_q])

    def forward(self, x0, t_eval, method='scipy_solver', options=None, **kwargs):

        if options is None:
            options = {'solver': 'BDF'} # Or {}
        trajectory = odeint(
            self.system_dynamics, 
            x0, 
            t_eval, 
            method=method, 
            options=options,
            #adjoint_params=tuple(self.parameters()),  # NOTE: Uncomment if using the adjoint sensitivity method!
            **kwargs
        )

        theta_pll_sim = trajectory[:, 2] 
        i_dq0_sim = torch.stack([trajectory[:, 8], trajectory[:, 9], torch.zeros_like(trajectory[:, 5])])
        i_abc_sim = self.inverse_park_transform(i_dq0_sim, theta_pll_sim)
        return i_abc_sim, trajectory
