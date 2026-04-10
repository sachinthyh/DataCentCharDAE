import torch
#from src.dynamic_load_model import GFLC_DynamicLoadModel  # Import for Park and Inverse Park transforms
from dynamic_load_model import GFLC_DynamicLoadModel  # <--- Adjusted import path for Colab environment

def load_training_tensors(filepath, skip_factor=10, crop_end=0.9):  # skip_factor = 1 for no downsampling
    """Loads the preprocessed PSCAD tensors for optimization."""
    data = torch.load(filepath, weights_only=True)

    t_grid = data['t_grid']

    # Crop trailing steady-state portion of the data to focus on transient dynamics
    if crop_end is not None:
        mask = t_grid <= crop_end
        t_grid = t_grid[mask]
        data['v_pcc_abc'] = data['v_pcc_abc'][:, mask]
        data['i_meas_abc'] = data['i_meas_abc'][:, mask]
        data['v_dc_meas'] = data['v_dc_meas'][mask]
        data['p_it'] = data['p_it'][mask]
    
    # Downsample the data by selecting every nth point based on the skip_factor
    t_grid =t_grid[::skip_factor]
    v_pcc_abc = data['v_pcc_abc'][:, ::skip_factor]
    i_meas_abc = data['i_meas_abc'][:, ::skip_factor]
    v_dc_meas = data['v_dc_meas'][::skip_factor]
    p_it = data['p_it'][::skip_factor]
    t_grid = t_grid - t_grid[0]  # Normalize time to start at zero

    actual_dt = t_grid[1] - t_grid[0]
    print(f"--- Downsampling Report ---")
    print(f"Skip Factor: {skip_factor}")
    print(f"Points: {len(data['t_grid'])} -> {len(t_grid)}")
    print(f"Effective dt: {actual_dt*1e6:.2f} µs")
    print(f"---------------------------")

    return t_grid, v_pcc_abc, i_meas_abc, v_dc_meas, p_it

def calculate_initial_state(p_it_0, v_dc_0, i_abc_0, v_pcc_abc_0, model):
    """Calculates the initial state vector x0 for the dynamic load model based on steady-state conditions."""
    # Dynamically extract the device the model is currently residing on
    dev = next(model.parameters()).device
    
    # initial G_LD
    g_ld_0 = p_it_0 / (model.V_dc_ref ** 2)

    # Assuming standard Clarke Transform
    v_pcc_abc_tensor = v_pcc_abc_0.clone().detach().to(dtype=torch.float64, device=dev)
    v_alpha = (2.0/3.0) * (v_pcc_abc_tensor[0] - 0.5*v_pcc_abc_tensor[1] - 0.5*v_pcc_abc_tensor[2])  # Clark Transform alpha component
    v_beta = (2.0/3.0) * ((3**0.5 / 2.0)*v_pcc_abc_tensor[1] - (3**0.5 / 2.0)*v_pcc_abc_tensor[2])  # Clark Transform beta component
    theta_pll_0 = torch.atan2(v_beta, v_alpha) + (torch.pi / 2.0)
    #omega_pll_0 = model.omega_n.clone().detach().to(dtype=torch.float64, device=dev)  # at steady state, PLL should be locked at nominal frequency
    phi_pll_0 = torch.tensor(0.0, dtype=torch.float64, device=dev)

    i_abc_0_tensor = i_abc_0.clone().detach().to(dtype=torch.float64, device=dev)
    i_dq0 = GFLC_DynamicLoadModel.park_transform(i_abc_0_tensor, theta_pll_0)
    
    '''
    NOTE: The following could change depending on the chosen conventions and/or per-unitization.
    '''
    i_d_0, i_q_0 = i_dq0[0], i_dq0[1]
    i_d_ref = i_d_0  # steady state
    i_q_ref = i_q_0
    phi_vdc_0 = i_d_ref / model.k_i_vdc  
    phi_q_0 = i_q_ref / model.k_i_q
    
    phi_id_0 = (model.R_f * i_d_0) / model.k_i_cc
    phi_iq_0 = (model.R_f * i_q_0) / model.k_i_cc
    
    raw_states = [
        v_dc_0,        # V_dc
        g_ld_0,        # G_LD
        theta_pll_0,   # theta_pll
        phi_pll_0,     # phi_pll
        phi_vdc_0,     # phi_vdc
        phi_q_0,       # phi_q
        phi_id_0,      # phi_id
        phi_iq_0,      # phi_iq
        i_d_0,         # i_d
        i_q_0          # i_q
    ]

    tensor_states = [
        s.to(dtype=torch.float64, device=dev) if isinstance(s, torch.Tensor) 
        else torch.tensor(s, dtype=torch.float64, device=dev) 
        for s in raw_states
    ]  # Making GPU compatible

    x0 = torch.stack(tensor_states)
    
    return x0
