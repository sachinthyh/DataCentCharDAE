# Google Colab prerequisites; comment-out line 2-8 and uncomment line 9, if running elsewhere:
import sys
import os
# This points to the folder containing the 'src' directory modify as necessary.
project_root = '/content/drive/MyDrive/Colab Notebooks/DataCentCharDae/'
if project_root not in sys.path:
	sys.path.append(project_root)

# import os  # uncomment if not already imported
import time
import random
import numpy as np
import torch
import torch.optim as optim
import argparse
from data_loader import load_training_tensors, calculate_initial_state
from dynamic_load_model import GFLC_DynamicLoadModel

def set_seed(seed=42): 
	"""Locks down all random number generators for absolute reproducibility."""
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)

	# If you ever move this to a university HPC cluster with GPUs,
	# these lines guarantee the GPU math is also reproducible:
	if torch.cuda.is_available():
		torch.cuda.manual_seed(seed)
		torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False

def main(args):
	"""Main training loop for differentiable parameter estimation of the GFLC dynamic load model."""
	# Lock the seed right at the start
	set_seed(42)

	# Define device (GPU if available, else CPU)
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print(f"Training on device: {device}")

	print("Loading preprocessed raw PSCAD data...")
	t_grid, v_pcc, i_meas, v_dc_meas, p_it = load_training_tensors(args.data_path)

	# Move all tensors to the selected device
	print("[DEBUG] Moving tensors to GPU...")
	t_grid = t_grid.to(device)
	v_pcc = v_pcc.to(device)
	i_meas = i_meas.to(device)
	v_dc_meas = v_dc_meas.to(device)
	p_it = p_it.to(device)


	# Define true parameter values for the GFLC model (these are the "ground truth" we want to recover)
	true_values = {
		'C_dc': 5.42867, 'tau_load': 0.01,
		'R_f':  3.9789e-4, 'L_f': 0.05,
		'k_p_pll': 1000 * (1.5**0.5) / (2*torch.pi*60), 'k_i_pll': 2000 * (1.5**0.5) / (2*torch.pi*60),
		'k_p_vdc': 10, 'k_i_vdc': 400,
		'k_p_q': 2, 'k_i_q': 0.001,
		'k_p_cc': 0.5, 'k_i_cc': 5
	}

	# 2. Generate randomized initial guesses (±50% of true values)
	initial_guesses = {}
	print("--- Randomized Initial Guesses ---")
	for param, true_val in true_values.items():
		# random.choice(0.5, -0.5) chooses whether to add or subtract the scale factor
		scale_factor = random.choice([0.5, -0.5])
		initial_guesses[param] = true_val * (1 + scale_factor)  # Randomly select either ±50%
		print(f"{param}: {initial_guesses[param]:.6f} (True: {true_val})")
	print("----------------------------------")

	model = GFLC_DynamicLoadModel(initial_guesses, t_grid, v_pcc, i_meas, v_dc_meas, p_it)  # Initialize model
	model = model.to(device)  # Move model parameters to the selected device; GPU or CPU

	# Hot start
	if args.resume_from is not None:
		if os.path.exists(args.resume_from):
			print(f"\n[!] Found existing checkpoint: {args.resume_from}")
			state_dict = torch.load(args.resume_from, map_location=device, weights_only=True)
			model.load_state_dict(state_dict)
			print("--- Weights loaded successfully! Hot Start initiated. ---\n")
		else:
			# This is the "Graceful Skip"
			print(f"\n[?] Checkpoint '{args.resume_from}' not found.")
			print("    Proceeding with COLD START using randomized initial guesses.\n")

	loss_fn = torch.nn.MSELoss()  # MSE loss fcn

	# Optimizer setup
	optimizer = optim.Adam([
        # Micro-parameters (Filter dynamics & tiny gains) -> Microscopic steps
        {'params': [model.R_f, model.k_i_q], 'lr': 1e-5},
        
        # Small-parameters (Inductances, time constants) -> Small steps
        {'params': [model.tau_load, model.L_f], 'lr': 1e-4},
        
        # Mid-parameters (Capacitors, standard PI gains) -> Normal steps
        {'params': [model.C_dc, model.k_p_pll, model.k_i_pll, model.k_p_q, model.k_p_cc, model.k_i_cc], 'lr': 1e-3},
        
        # Macro-parameters (Large PI gains) -> Fast steps
        {'params': [model.k_p_vdc, model.k_i_vdc], 'lr': 3e-2}
    ], eps=args.epsilon)  # Optimizer declaration with different learning rates for different params based on their scales/ranges.

	scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,
												  mode='min', 
												  factor=0.7, 
												  patience=40,
												  min_lr=[
													  1e-6,  # R_f, k_i_q
													  1e-5,  # tau_load, L_f
													  1e-4,  # C_dc, k_p_pll, k_i_pll, k_p_q, k_p_cc, k_i_cc
													  1e-3   # k_p_vdc, k_i_vdc
													]
												)  # Learning rate reducer, if the optimization plateaus.

	p_it_0 = p_it[0]
	v_dc_0 = v_dc_meas[0]  # Check for consistency with your data's V_dc units (currently assumes kilo-Volts)
	i_abc_0 = i_meas[:, 0]  
	v_pcc_abc_0 = v_pcc[:, 0]

	diag_method = 'scipy_solver'  # Powerful implicit solver for stiffness; using just for dynamic system initialization diagnosis
	diag_options = {'solver': 'BDF'}  # Explicitly call the bdf method for stiff systems in the diagnostic forward pass
	fw_atol = 1e-5  # Tight forward precision for 60Hz waves
	fw_rtol = 1e-5
	
	print("\n--- Running Zero-Epoch Forward Pass Diagnostic ---")
	model.eval() # Freeze model for diagnostic
	
	# Calculate mathematically perfect starting state
	x0_diag = calculate_initial_state(p_it_0, v_dc_0, i_abc_0, v_pcc_abc_0, model)
	x0_diag = x0_diag.to(device)
	
	with torch.no_grad():
		# Force the stiff BDF solver for the diagnostic to check math stability
		_, trajectory = model(x0_diag, 
						t_grid, 
						method=diag_method, 
						options=diag_options,
						atol=fw_atol,             # Pass the forward tolerances
						rtol=fw_rtol
					   )

	# Print the first 5 steps to verify stability
	# NOTE: Values at the first index of the following (between Target and Simul.) should match if the dynamic eqns are properly INITIALIZED!
	print(f"Target V_dc [0 to 4]: {[round(val, 4) for val in v_dc_meas[:5].tolist()]}")
	print(f"Simul. V_dc [0 to 4]: {[round(val, 4) for val in trajectory[:5, 0].tolist()]}")  # State 0 is V_dc
	
	print(f"Target I_d  [0 to 4]: {[round(val, 4) for val in p_it[:5].tolist()]}")           
	print(f"Simul. I_d  [0 to 4]: {[round(val, 4) for val in trajectory[:5, 8].tolist()]}")  # State 8 is i_d
	print("==================================================\n")
	
	model.train() # VERY IMPORTANT: Put model back into training mode!
	# ==========================================

	print("Starting Differentiable Parameter Estimation...")
	# --- Early Stopping Setup ---
	best_loss = float('inf')
	patience_counter = 0
	patience_limit = 150  # Stop if no improvement for 150 epochs
# ----------------------------

	# NEW native IMPLICIT solvers - NOTE: requires the latest Github release of torchdiffeq as: pip install git+https://github.com/rtqichen/torchdiffeq 
	current_method = 'radauIIA5'  # State-of-the-art solver for stiff ODEs/DAEs
	current_options = {}
	fw_atol = 1e-8  # forward pass tolerances
	fw_rtol = 1e-8
	bw_atol = 1e-5  # backward pass tolerances; lines 210 and 211 should be UNCOMMENTED if using adjoint sensitivity method!
	bw_rtol = 1e-5

	pivoted = True  # The gatekeeper flag; keep TRUE if using a good stiff solver from the beginning

	for epoch in range(1, args.epochs + 1):
		epoch_start_time = time.time()  # Start the timer for this epoch

		if not pivoted and 'loss' in locals() and loss.item() < 15.0:
			print("--- PIVOTING TO A STIFF SOLVER) ---")

			current_method = 'scipy_solver'  # or 'dopri5'
			current_options = {
				'solver': 'BDF'  # Explicitly call the Backward Differentiation Formula
			}
			for g in optimizer.param_groups:
				g['lr'] = 1e-5 
			
			pivoted = True  

		optimizer.zero_grad()

		# Initial state vector x0 based on steady-state conditions at t=0
		x0 = calculate_initial_state(p_it_0, v_dc_0, i_abc_0, v_pcc_abc_0, model)  
		x0 = x0.to(device)  # Move initial state to the selected device

		# NaN/Inf guardrail for initial state
		if torch.isnan(x0).any() or torch.isinf(x0).any():
			print(f"\n[!!!] FATAL: Initial state x0 became NaN at Epoch {epoch}!")
			print("The steady-state algebra failed. Check calculate_initial_state logic.")
			print("Saving pre-crash weights...")
			torch.save(model.state_dict(), f"results/failed_x0_epoch_{epoch}.pt")
			break

		# Run forward pass through the model to get simulated i_abc with fresh parameters
		i_abc_sim, _ = model(x0, 
					   t_grid, 
					   method=current_method, 
					   options=current_options,
					   atol=fw_atol,             # Pass the forward tolerances
					   rtol=fw_rtol,
					   #adjoint_atol=bw_atol,     # Pass the adjoint tolerances - not required if using direct backpropagation to calculate exact gradients
					   #adjoint_rtol=bw_rtol
					   )
		
		loss = loss_fn(i_abc_sim, i_meas)

		# NaN/Inf loss guardrail: If the loss is NaN or Inf, save the current model state for debugging and break the loop
		if torch.isnan(loss) or torch.isinf(loss):
			print(f"\n[!!!] FATAL: Loss is NaN/Inf at Epoch {epoch}!")
			print("Saving pre-crash weights and terminating loop...")
			torch.save(model.state_dict(), f"results/failed_loss_epoch_{epoch}.pt")
			break

		loss.backward()

		valid_gradients = True
		for name, param in model.named_parameters():
			if param.grad is not None:
				if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
					print(f"[!] Warning: NaN gradient detected in {name} at Epoch {epoch}. Skipping update.")
					valid_gradients = False
					break
		
		if not valid_gradients:
			optimizer.zero_grad() # Flush the poisoned gradients
			continue # Skip to the next epoch

		# Clip gradients to a maximum norm of 1.0
		total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

		optimizer.step()

		# Physics Guardrails
		with torch.no_grad():
			model.C_dc.clamp_(min=0.001, max=10000.0)
			model.tau_load.clamp_(min=0.004, max=3.0)
			model.R_f.clamp_(min=1e-5, max=1000.0)
			model.L_f.clamp_(min=0.001,max=1000.0)
			model.k_p_pll.clamp_(min=0.01, max=100.0)
			model.k_i_pll.clamp_(min=0.01, max=100.0)
			model.k_p_vdc.clamp_(min=0.01, max=1000.0)
			model.k_i_vdc.clamp_(min=1e-3, max=1000.0)
			model.k_p_q.clamp_(min=0.01, max=100.0)
			model.k_i_q.clamp_(min=1e-4, max=100.0)
			model.k_p_cc.clamp_(min=0.01, max=100.0)
			model.k_i_cc.clamp_(min=0.01, max=100.0)

		# Parameter NaN/Inf guardrail
		has_nan = False
		for name, param in model.named_parameters():
			if torch.isnan(param).any() or torch.isinf(param).any():
				print(f"\n[!!!] FATAL: Parameter '{name}' became NaN/Inf after update!")
				has_nan = True

		if has_nan:
			print("Saving broken weights for inspection and terminating loop...")
			torch.save(model.state_dict(), f"results/failed_weights_epoch_{epoch}.pt")
			break 
		# -------------------------------
		
		scheduler.step(loss.item())

		# Extract the highest LR from all parameter groups
		max_lr = max(group['lr'] for group in optimizer.param_groups)

		# Print every epoch with Duration
		epoch_duration = time.time() - epoch_start_time
		print(f"Epoch {epoch:04d} | Loss: {loss.item():.6e} | Grad: {total_norm:.4f} | Time: {epoch_duration/3600:.2f} hrs | Max LR: {max_lr:.6f}", flush=True)
		with torch.no_grad():
			param_list = []
			for name, param in model.named_parameters():
				param_list.append(f"{name}: {param.item():.6f}")
			print(f" -> Params: {' | '.join(param_list)}", flush=True)
		if epoch % 10 == 0 or epoch == args.epochs:
			print(f"Epoch {epoch:04d} | Loss: {loss.item():.6e} | Max LR: {max_lr:.6f}", flush=True)

		# Check if the loss improved
		if loss.item() < best_loss - 1e-6:
			best_loss = loss.item()
			patience_counter = 0 # Reset counter

			final_path = args.save_path
			temp_path = final_path + ".tmp"

			torch.save(model.state_dict(), temp_path)  # save to temp file first to ensure atomicity
			os.replace(temp_path, final_path)  # atomically move temp file to final destination

			print(f"[*] NEW BEST: Epoch {epoch:04d} | Loss dropped to {best_loss:.6e}", flush=True)

		else:
			patience_counter += 1 # No improvement
			
		# Stop if we hit the limit
		if patience_counter >= patience_limit:
			print(f"Loss stopped improving. Early stopping at epoch {epoch}.", flush=True)
			print(f"Best recorded loss: {best_loss:.6e}", flush=True)
			break	

	print(f"Optimization complete. Weights saved to {args.save_path}", flush=True)

if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument('--epochs', type=int, default=1000)
	parser.add_argument('--learning_rate', type=float, default=1e-3)
	parser.add_argument('--epsilon', type=float, default=1e-7)
	parser.add_argument('--data_path', type=str, default='data/processed_tensors.pt')
	parser.add_argument('--save_path', type=str, default='results/best_model_weights.pt')
	parser.add_argument('--resume_from', type=str, default=None, help='Path to saved weights to resume training')
	main(parser.parse_args())
