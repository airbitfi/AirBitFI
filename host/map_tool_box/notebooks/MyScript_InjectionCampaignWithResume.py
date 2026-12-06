# Injection campaign
import sys
import os
import time
import pandas as pd
import numpy as np
from pathlib import Path

# Setup execution and package resolution paths
current_dir = Path.cwd()
notebooks_dir = current_dir if current_dir.name == "notebooks" else current_dir / "notebooks"
map_tool_box_dir = notebooks_dir.parent          # Points to /.../map_tool_box
repo_parent = map_tool_box_dir.parent            # Points to the directory containing map_tool_box

# Required to resolve "from map_tool_box.modules import ..."
if str(repo_parent) not in sys.path:
    sys.path.insert(0, str(repo_parent))

from map_tool_box.host.maptoolbox.modules import MyControl
from map_tool_box.host.maptoolbox.modules import Spawner
from map_tool_box.host.maptoolbox.modules import Astar
from map_tool_box.host.maptoolbox.modules import Utils
from map_tool_box.host.maptoolbox.modules import Model
from map_tool_box.host.maptoolbox.modules import Environment

# Connection parameters for Jetson
JETSON_IP = "127.0.0.1"  # Use "127.0.0.1" for SSH Tunneling
JETSON_PORT = 6006

# =====================================================================
# 1. DIRECTORY STRUCTURE & BASELINE RETRIEVAL
# =====================================================================
# Source directory containing the baseline Golden Run pickle files
golden_pickle_dir = Path("map_tool_box/notebooks/golden_runs/pickle")

# Target injection campaign output directories inside notebooks/
campaigns_dir = notebooks_dir / "injection_campaigns"
excel_dir = campaigns_dir / "excel"
pickle_dir = campaigns_dir / "pickle"

excel_dir.mkdir(parents=True, exist_ok=True)
pickle_dir.mkdir(parents=True, exist_ok=True)

# Search for the latest Golden Run baseline pickle (.p / .pickle)
golden_p_files = list(golden_pickle_dir.glob("*golden*.p*"))
if not golden_p_files:
    raise FileNotFoundError(f"No golden pickle (*golden*.p) found in: {golden_pickle_dir}")

latest_golden_pickle = max(golden_p_files, key=lambda p: p.stat().st_mtime)
print(f"Reading Golden Run baseline from: {latest_golden_pickle.name}")

golden_episodes = Utils.pickle_read(str(latest_golden_pickle))
n_percorsi = len(golden_episodes)
print(f"Found {n_percorsi} baseline paths.")

# Extract baseline metrics per path
golden_baseline = []
for idx, states in enumerate(golden_episodes):
    path_id = idx + 1
    golden_steps = len(states) - 1
    end_reason = MyControl.extract_end_reason(states[-1])
    goal_reached = (end_reason == 'Goal')

    golden_baseline.append({
        'Path_ID': path_id,
        'Golden_Steps': golden_steps,
        'Golden_Terminator': end_reason,
        'Golden_Goal_Reached': goal_reached
    })

df_golden_baseline = pd.DataFrame(golden_baseline)

# =====================================================================
# RESUME CHECK & FILE DESTINATIONS
# =====================================================================
existing_excel_files = list(excel_dir.glob("injection_campaign_step_by_step_*.xlsx"))

if existing_excel_files:
    # Select the most recent Excel file
    latest_excel_path = max(existing_excel_files, key=lambda p: p.stat().st_mtime)
    excel_injection_path = str(latest_excel_path)
    
    # Reconstruct the corresponding pickle file path
    timestamp_part = latest_excel_path.stem.replace("injection_campaign_step_by_step_", "")
    pickle_injection_path = str(pickle_dir / f"injected_episodes_{timestamp_part}.p")

    print(f"\n[RESUME] Found existing report: {latest_excel_path.name}")
    
    # Load previously saved Excel rows
    df_existing = pd.read_excel(excel_injection_path)
    all_injection_step_rows = df_existing.to_dict('records')
    
    # Calculate how many unique Path_IDs are already completed
    completed_path_ids = sorted(df_existing['Path_ID'].unique())
    num_completed_paths = len(completed_path_ids)
    
    print(f"[RESUME] Completed paths in Excel file: {num_completed_paths} (Last Path_ID: {completed_path_ids[-1] if completed_path_ids else 0})")
    
    # Load the episode pickle file if present
    if os.path.exists(pickle_injection_path):
        injected_episodes = Utils.pickle_read(pickle_injection_path)
        print(f"[RESUME] Loaded pickle checkpoint with {len(injected_episodes)} episodes.")
    else:
        injected_episodes = []
        print("[WARNING] Corresponding pickle file not found. Re-initializing episode list.")
else:
    # New campaign: generate timestamp
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    excel_injection_path = str(excel_dir / f"injection_campaign_step_by_step_{timestamp}.xlsx")
    pickle_injection_path = str(pickle_dir / f"injected_episodes_{timestamp}.p")
    
    all_injection_step_rows = []
    injected_episodes = []
    num_completed_paths = 0
    print("\n[NEW RUN] No previous report found. Starting a new campaign.")

# =====================================================================
# 2. MODEL CONFIGURATION
# =====================================================================
model_name = 'AirSim_Navigation/DRL_beta'
models_directory = Utils.get_global('models_directory')
model_directory = Path(models_directory) / model_name.replace(' ', '/')
config_path = model_directory / 'config.py'

if not config_path.exists():
    raise FileNotFoundError(f"Configuration file not found at: {config_path}")

# Temporarily clear sys.argv to prevent Jupyter kernel args from breaking config.py
original_argv = sys.argv
try:
    sys.argv = [str(config_path)]
    with open(config_path, 'r') as f:
        exec(compile(f.read(), str(config_path), "exec"), globals())
finally:
    sys.argv = original_argv

model_path = model_directory / 'model.zip'
if model_path.exists():
    model = Model.read_model(str(model_path))
    print(f"Model '{model_name}' loaded successfully.")

# =====================================================================
# 3. ENVIRONMENT AND SPAWNER SETUP
# =====================================================================
n_difficulty_levels = 11
paths_per_level = max(1, n_percorsi // n_difficulty_levels)

paths = Astar.read_curriculum(
    'AirSimNH', 
    'version_1', 
    'test', 
    n_paths=paths_per_level, 
    difficulties=None
)

# Print loaded paths cleanly
print("Paths loaded for injection campaign:")
path_idx = 1
for difficulty, traj_list in paths.items():
    for traj in traj_list:
        start_pt = traj[0]
        goal_pt = traj[-1]
        print(f"  Path {path_idx:02d} [{difficulty:^5}] | Waypoints: {len(traj):2d} | Start: ({start_pt.x}, {start_pt.y}, {start_pt.z}) -> Goal: ({goal_pt.x}, {goal_pt.y}, {goal_pt.z})")
        path_idx += 1

# Spawner natively consumes the difficulty dictionary
spawner = Spawner.CurricululmEval(paths)
environment = Environment.Episodic(data_map, spawner, actor, observer, terminators, [])

# Synchronize spawner by skipping already completed paths
environment.spawner.reset()
skip_count = max(len(injected_episodes), num_completed_paths)
if skip_count > 0:
    environment.spawner.skip_to(skip_count)
    print(f"\n[RESUME] Spawner repositioned: resuming from path {skip_count + 1}/{n_percorsi}.")

ckpt_freq = 10
goal_threshold = 4

# =====================================================================
# 4. STEP-BY-STEP CAMPAIGN EXECUTION
# =====================================================================
print("=" * 60)
print(f"STARTING FAULT INJECTION CAMPAIGN ACROSS {n_percorsi} PATHS...")
print(f"Golden Pickle Source:    {golden_pickle_dir}")
print(f"Excel Target File:       {excel_injection_path}")
print(f"Pickle Target File:      {pickle_injection_path}")
print("=" * 60)

# Align tracking index with the Spawner position (skip_count)
current_path_idx = skip_count

while environment.spawner.has_more_paths():
    g_info = df_golden_baseline.iloc[current_path_idx]
    
    path_id = int(g_info['Path_ID'])
    golden_steps = int(g_info['Golden_Steps'])

    # Sample random injection target step within golden trajectory range
    chosen_step = int(np.random.randint(1, max(2, golden_steps + 1)))
    print(f"\n[Path {path_id}/{n_percorsi}] Scheduled Target Step: {chosen_step} (Golden Steps: {golden_steps})")

    # Periodic checkpoint save
    if len(injected_episodes) % ckpt_freq == 0 and len(injected_episodes) > 0:
        Utils.pickle_write(pickle_injection_path, injected_episodes)

    # Execute episode with remote target-step injection
    states, stats, remote_info, end_reason = MyControl.play_episode_single_step_fi(
        environment, 
        model,
        target_step=chosen_step,
        save_qvalues=True,
        use_jetson=True,
        jetson_ip=JETSON_IP,
        jetson_port=JETSON_PORT
    )
    injected_episodes.append(states)

    end_name = MyControl.extract_end_reason(states[-1])
    reached_goal = (end_name == 'Goal')
    is_valid_termination = (end_name in MyControl.TERMINATION_REASONS)

    # Geometric fallback check only if termination reason is unrecognized
    if not is_valid_termination:
        target = states[0].get('initial_target', None)
        if target:
            for st in states:
                pt = st.get('point', None)
                if pt is not None and hasattr(pt, 'distance') and pt.distance(target) <= goal_threshold:
                    reached_goal = True
                    break

    total_injected_steps = len(states) - 1

    # Reconstruct step-by-step diagnostic records matching Golden Run format
    cumulative_dist = 0.0
    for s_idx in range(1, len(states)):
        st_prev = states[s_idx - 1]
        st_curr = states[s_idx]

        p_prev = st_prev.get('point', None)
        p_curr = st_curr.get('point', None)
        if p_prev is not None and p_curr is not None and hasattr(p_prev, 'distance'):
            cumulative_dist += p_prev.distance(p_curr)

        step_id = s_idx
        is_target_step = (step_id == chosen_step)

        row = {
            'Path_ID': int(path_id),
            'Step_ID': int(step_id),
            'Total_Path_Steps': int(total_injected_steps),
            'Golden_Total_Steps': int(golden_steps),
            'Delta_Steps': int(total_injected_steps - golden_steps),
            'Predicted_Action': st_curr.get('action_value', None),
            'Point_X': round(float(p_curr.x), 2) if (p_curr is not None and hasattr(p_curr, 'x')) else str(p_curr),
            'Point_Y': round(float(p_curr.y), 2) if (p_curr is not None and hasattr(p_curr, 'y')) else '',
            'Point_Z': round(float(p_curr.z), 2) if (p_curr is not None and hasattr(p_curr, 'z')) else '',
            'Step_Cumulative_Dist_m': round(float(cumulative_dist), 2),
            
            # Path termination and goal tracking
            'Path_Final_Terminator': end_name,
            'Golden_Final_Terminator': g_info['Golden_Terminator'],
            'Path_Goal_Reached': bool(reached_goal),
            'Golden_Goal_Reached': bool(g_info['Golden_Goal_Reached']),
            'Goal_Compromised': bool(g_info['Golden_Goal_Reached'] and not reached_goal),
            'Valid_Termination': bool(is_valid_termination),

            # Fault injection telemetry
            'Is_Injected_Step': bool(is_target_step),
            'Target_Step_Injected': int(chosen_step),
            'Injection_Status': remote_info.get('status', 'NOT_REACHED') if is_target_step else 'N/A',
            'SDC_Mismatch': bool(remote_info.get('mismatch', False)) if is_target_step else False,
            'Jetson_Action': remote_info.get('jetson_action') if is_target_step else None,
            'Local_Action': remote_info.get('local_action') if is_target_step else None,
            'Jetson_Latency_ms': round(float(remote_info.get('latency_ms', 0.0)), 2) if is_target_step else 0.0
        }
        all_injection_step_rows.append(row)

    print(f"[Path {path_id}] Completed | Steps: {total_injected_steps} (Golden: {golden_steps}) | Terminator: {end_name} | Goal: {reached_goal} | SDC: {remote_info.get('mismatch', False)}")

    # Incremental live export to Excel / CSV
    if all_injection_step_rows:
        df_export = pd.DataFrame(all_injection_step_rows)
        try:
            df_export.to_excel(excel_injection_path, index=False)
        except Exception:
            csv_backup_path = excel_injection_path.replace('.xlsx', '.csv')
            df_export.to_csv(csv_backup_path, index=False)

    # Increment path index for next iteration
    current_path_idx += 1

# Final checkpoint save
Utils.pickle_write(pickle_injection_path, injected_episodes)

# Global navigation accuracy calculation
unique_paths = {r['Path_ID']: r['Path_Goal_Reached'] for r in all_injection_step_rows}
accuracy = 100 * sum(unique_paths.values()) / len(unique_paths) if unique_paths else 0

print("\n" + "=" * 60)
print(f"CAMPAIGN COMPLETED: {len(injected_episodes)} paths evaluated | Final Accuracy: {accuracy:.2f}%")
print(f"Step-by-step Excel report: {excel_injection_path}")
print(f"Full trajectory Pickle (.p): {pickle_injection_path}")
print("=" * 60)