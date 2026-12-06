import sys
from time import perf_counter
from map_tool_box.host.maptoolbox.modules import Utils
from map_tool_box.host.maptoolbox.modules import MyJetson
import copy
import numpy as np
import os
import pandas as pd
from tqdm.auto import tqdm

# Valid environment terminators (map_tool_box.modules.Terminator)
TERMINATION_REASONS = ['Goal', 'MaxSteps']

def extract_end_reason(state):
    """
    Extracts the termination reason from the state dictionary.
    Handles both string labels and Terminator class instances.
    """
    raw_end = state.get('end', 'UNKNOWN')
    if hasattr(raw_end, '__class__') and not isinstance(raw_end, str):
        return raw_end.__class__.__name__
    return str(raw_end)

def play_episode_single_step_fi(environment, model, target_step=1, 
                                          save_observations=False, save_qvalues=False,
                                          use_jetson=True, jetson_ip=None, jetson_port=None):
    """
    Executes a single episode managing socket connection to the Jetson internally.
    Dispatches inference to the Jetson strictly at 'target_step'.
    """
    _use_jetson = USE_JETSON if use_jetson is None else use_jetson
    _jetson_ip = JETSON_IP if jetson_ip is None else jetson_ip
    _jetson_port = JETSON_PORT if jetson_port is None else jetson_port

    max_allowed_sec = 80.0  # Maximum allowed time for Jetson response in seconds

    sock = None
    if _use_jetson:
        try:
            sock = MyJetson.wait_for_jetson(_jetson_ip, _jetson_port)
        except Exception as e:
            print(f"[Jetson Connection Failed] ({_jetson_ip}:{_jetson_port}): {e}")
            sock = None

    stats = {
        'steps_sent': 0,
        'steps_received': 0,
        'latencies': [],
        'integrity_errors': 0,
        'mismatches': 0,
        'due_timeouts': 0
    }

    observations, state = environment.start()
    if save_observations: 
        state['observations'] = copy.deepcopy(observations)
    states = [state]

    terminate = False
    current_step = 0
    last_action = None
    remote_step_data = {
        'injected_step': target_step,
        'jetson_action': None,
        'local_action': None,
        'mismatch': False,
        'status': 'NOT_REACHED',
        'latency_ms': 0.0
    }

    try:
        while not terminate:
            current_step += 1
            q_values = None

            # ---------------------------------------------------------
            # JETSON REMOTE INJECTION AT TARGET STEP
            # ---------------------------------------------------------
            if (sock is not None) and (current_step == target_step):
                stats['steps_sent'] += 1
                
                jetson_action, jetson_output, latency, status = MyJetson.jetson_step(
                    observations, sock, max_allowed_sec=max_allowed_sec
                )

                # Local action prediction for comparison
                if save_qvalues:
                    local_action_arr, local_output = model.predict2(observations)
                    local_action = int(np.asarray(local_action_arr).squeeze().item())
                    q_values = local_output.ravel()
                else:
                    local_action_arr = model.predict(observations)
                    local_action = int(np.asarray(local_action_arr).squeeze().item())

                remote_step_data['local_action'] = local_action

                if status is True:
                    stats['steps_received'] += 1
                    stats['latencies'].append(latency)
                    remote_step_data['latency_ms'] = latency
                    
                    jetson_action_val = int(np.asarray(jetson_action).squeeze().item())
                    remote_step_data['jetson_action'] = jetson_action_val
                    
                    mismatch = (jetson_action_val != local_action)
                    remote_step_data['mismatch'] = mismatch
                    remote_step_data['status'] = 'OK'

                    if mismatch:
                        stats['mismatches'] += 1
                        print(f"[SDC] Mismatch at Step {current_step}! Jetson: {jetson_action_val} | Local: {local_action}")
                    else:
                        print(f"[Coherence OK] Jetson and Local agree: {jetson_action_val}")

                    action_value = jetson_action_val

                else:
                    if status == "DUE":
                        stats['due_timeouts'] += 1
                        remote_step_data['status'] = 'DUE'
                        print(f"[DUE] Timeout (> {max_allowed_sec}s) at Step {current_step}!")
                    else:
                        stats['integrity_errors'] += 1
                        remote_step_data['status'] = 'ERROR'
                        print(f"[Crash/Socket] Communication error at Step {current_step}!")

                    # Fallback policy
                    if last_action is not None:
                        action_value = last_action
                        print(f"[Fallback] Reusing previous action -> {action_value}")
                    else:
                        n_actions = getattr(model, 'n_actions', 20)
                        action_value = int(np.random.randint(0, n_actions))
                        print(f"[Fallback 1st Step] Generated random action (out of {n_actions}) -> {action_value}")

                # Close socket immediately: remote communication for this trajectory is done
                try:
                    sock.close()
                finally:
                    sock = None

            else:
                # ---------------------------------------------------------
                # STANDARD LOCAL INFERENCE
                # ---------------------------------------------------------
                if save_qvalues:
                    action_arr, q_values_raw = model.predict2(observations)
                    action_value = int(np.asarray(action_arr).squeeze().item())
                    q_values = q_values_raw.ravel()
                else:
                    action_raw = model.predict(observations)
                    action_value = int(np.asarray(action_raw).squeeze().item())

            last_action = action_value

            # Environment step execution
            returned_values = environment.step(action_value)
            if len(returned_values) == 3: observations, terminate, state = returned_values
            elif len(returned_values) == 4: observations, reward, terminate, state = returned_values
            elif len(returned_values) == 5: observations, reward, terminate, truncate, state = returned_values

            state['action_value'] = action_value
            if save_qvalues: state['q_values'] = q_values
            if save_observations: state['observations'] = copy.deepcopy(observations)
            states.append(state)

    finally:
        # Guarantee socket cleanup in case of exceptions before target step completion
        if sock:
            sock.close()

    environment.end()
    
    # Extract clean terminator outcome
    end_reason = extract_end_reason(states[-1]) if 'extract_end_reason' in globals() else str(states[-1].get('end', 'UNKNOWN'))

    return states, stats, remote_step_data, end_reason

def play_episode_golden(environment, model, save_observations=False, save_qvalues=False):
    """
    Executes a 100% local episode for the Golden Run.
    Logs predicted action and position for each step.
    
    Returns:
        states (list): Episode state history.
        step_records (list): Step-by-step diagnostic records.
        total_distance (float): Total cumulative distance traveled.
    """
    observations, state = environment.start()

    if save_observations:
        state['observations'] = copy.deepcopy(observations)
    states = [state]

    terminate = False
    total_distance = 0.0
    step_records = []
    step_num = 0

    while not terminate:
        step_num += 1

        # Local action inference
        if save_qvalues:
            #start_time_inference = perf_counter()  # Start timing for local inference
            action_value_arr, q_values_raw = model.predict2(observations)
            #end_time_inference = perf_counter()  # End timing for local inference
            action_value = int(action_value_arr[0]) if hasattr(action_value_arr, '__len__') else int(action_value_arr)
            q_values = q_values_raw.ravel()
        else:
            #start_time_inference = perf_counter()  # Start timing for local inference
            action_value = model.predict(observations)
            #end_time_inference = perf_counter()  # End timing for local inference
            action_value = int(action_value[0]) if hasattr(action_value, '__len__') else int(action_value)
            q_values = None

        #inference_time_ms = (end_time_inference - start_time_inference) * 1000.0

        # Environment step execution
        #start_time_simulation_step = perf_counter()  # Start timing for simulation step
        returned_values = environment.step(action_value)
        if len(returned_values) == 3:
            observations, terminate, state = returned_values
        elif len(returned_values) == 4:
            observations, reward, terminate, state = returned_values
        elif len(returned_values) == 5:
            observations, reward, terminate, truncate, state = returned_values
        #end_time_simulation_step = perf_counter()  # End timing for simulation step
        #simulation_step_time_ms = (end_time_simulation_step - start_time_simulation_step) * 1000.0

        # Cumulative path distance calculation
        p_prev = states[-1].get('point', None) if len(states) > 0 else None
        p_curr = state.get('point', None)
        if p_prev is not None and p_curr is not None and hasattr(p_prev, 'distance'):
            total_distance += p_prev.distance(p_curr)

        state['action_value'] = action_value
        if save_qvalues:
            state['q_values'] = q_values
        if save_observations:
            state['observations'] = copy.deepcopy(observations)
        states.append(state)

        # Collect step record for Excel logging
        step_data = {
            'Step_ID': step_num,
            'Predicted_Action': action_value,
            'Point_X': round(float(p_curr.x), 2) if (p_curr is not None and hasattr(p_curr, 'x')) else str(p_curr),
            'Point_Y': round(float(p_curr.y), 2) if (p_curr is not None and hasattr(p_curr, 'y')) else '',
            'Point_Z': round(float(p_curr.z), 2) if (p_curr is not None and hasattr(p_curr, 'z')) else '',
            'Cumulative_Distance_m': round(float(total_distance), 2),
            #'Inference_Time_ms': round(float(inference_time_ms), 2),
            #'Simulation_Step_Time_ms': round(float(simulation_step_time_ms), 2)
        }
        step_records.append(step_data)

    environment.end()
    end_reason = extract_end_reason(states[-1])

    return states, step_records, round(float(total_distance), 2), end_reason

def eval_golden(environment, model, write_path=None, save_observations=False, print_freq=10,
                ckpt_freq=10, goal_threshold=4, output_progress=False, start_path_idx=None, 
                end_path_idx=None, save_qvalues=False, excel_path="golden_run.xlsx"):
    """
    Coordinates the local Golden Run evaluation.
    Saves step-by-step telemetry to Excel for every executed path.
    """
    environment.spawner.reset()

    episodes = []

    all_steps_rows = []

    # Calculate total paths across all difficulty tiers in paths_dict
    sp_paths = environment.spawner.paths_dict
    total_paths = sum(len(v) if isinstance(v, (list, tuple)) else 1 for v in sp_paths.values())

    # Initialize dynamic progress bar
    pbar = tqdm(total=total_paths, desc="Evaluating Paths", unit="path", dynamic_ncols=True)

    while environment.spawner.has_more_paths():
        n_episodes = len(episodes)
        path_id = n_episodes + 1

        # Periodic checkpointing
        if write_path is not None and n_episodes % ckpt_freq == 0 and n_episodes > 0:
            Utils.pickle_write(write_path, episodes)

        states, step_records, total_distance, end_reason = play_episode_golden(
            environment, model, save_observations, save_qvalues
        )
        episodes.append(states)

        reached_goal = (end_reason == 'Goal')
        is_valid_termination = (end_reason in TERMINATION_REASONS)

        # Geometric fallback check only if termination reason is unrecognized
        if not is_valid_termination:
            target = states[0].get('initial_target', None)
            if target:
                for st in states:
                    pt = st.get('point', None)
                    if pt is not None and hasattr(pt, 'distance') and pt.distance(target) <= goal_threshold:
                        reached_goal = True
                        break

        total_steps = len(step_records)

        # Merge path-level summary into individual step rows
        for rec in step_records:
            row = {
                'Path_ID': int(path_id),
                'Step_ID': rec['Step_ID'],
                'Total_Path_Steps': int(total_steps),
                'Predicted_Action': rec['Predicted_Action'],
                'Point_X': rec['Point_X'],
                'Point_Y': rec['Point_Y'],
                'Point_Z': rec['Point_Z'],
                'Step_Cumulative_Dist_m': rec['Cumulative_Distance_m'],
                'Path_Final_Terminator': end_reason,
                'Path_Goal_Reached': bool(reached_goal),
                #'Inference_Time_ms': rec['Inference_Time_ms'],
                #'Simulation_Step_Time_ms': rec['Simulation_Step_Time_ms']
            }
            all_steps_rows.append(row)

        # Update progress bar metrics
        #print(f"[Path {path_id}] Completed | Steps: {total_steps} | Terminator: {end_reason} | Goal: {reached_goal}")
        pbar.set_postfix({'Steps': total_steps, 'End': str(end_reason)[:10], 'Goal': reached_goal})
        pbar.update(1)

        # Live spreadsheet update
        if excel_path and all_steps_rows:
            df_golden = pd.DataFrame(all_steps_rows)
            try:
                df_golden.to_excel(excel_path, index=False)
            except Exception:
                df_golden.to_csv(excel_path.replace('.xlsx', '.csv'), index=False)

        if output_progress and n_episodes % print_freq == 0 and n_episodes > 0:
            unique_paths = {r['Path_ID']: r['Path_Goal_Reached'] for r in all_steps_rows}
            curr_acc = 100 * sum(unique_paths.values()) / len(unique_paths) if unique_paths else 0
            print(f'Progress: Episode {n_episodes} | Running Accuracy: {curr_acc:.2f}%')

    pbar.close()

    # Final checkpoint dump
    if write_path is not None:
        Utils.pickle_write(write_path, episodes)

    unique_paths = {r['Path_ID']: r['Path_Goal_Reached'] for r in all_steps_rows}
    accuracy = 100 * sum(unique_paths.values()) / len(unique_paths) if unique_paths else 0

    if output_progress:
        print(f'\nEvaluation complete: {len(episodes)} episodes evaluated, final accuracy: {accuracy:.2f}%')

    return accuracy, episodes

# =============================================================================
# WARMUP FUNCTIONS
# =============================================================================

# Used for the profiling of  NvBitFI

def play_episode_warmup(environment, model, target_step=1, 
                        save_observations=False, save_qvalues=False,
                        jetson_ip=None, jetson_port=None):
    """
    Executes a single warmup episode managing socket connection internally.
    Communicates strictly with the Jetson at target_step.
    Raises ConnectionError if connection or communication fails.
    """
    if jetson_ip is None or jetson_port is None:
        raise ConnectionError("[WARMUP Fatal] Jetson IP and Port must be explicitly defined.")

    # Strictly connect to Jetson; raises ConnectionError if unreachable
    sock = MyJetson.wait_for_jetson(jetson_ip, jetson_port)

    stats = {
        'steps_sent': 0,
        'steps_received': 0,
        'latencies': []
    }

    observations, state = environment.start()
    if save_observations:
        state['observations'] = copy.deepcopy(observations)
    states = [state]

    terminate = False
    current_step = 0

    try:
        while not terminate:
            current_step += 1
            q_values = None

            # ---------------- Remote Step on Jetson ----------------
            if current_step == target_step:
                stats['steps_sent'] += 1

                # If this fails, it raises an exception and aborts execution immediately
                jetson_action, jetson_output, latency = MyJetson.jetson_step_warmup(
                    observations, sock, max_allowed_sec=120.0
                )

                stats['steps_received'] += 1
                stats['latencies'].append(latency)

                formatted_values = [f"{val:.4f}" for val in jetson_output]
                print(f"[WARMUP - Jetson Output]: {', '.join(formatted_values)} (Latency: {latency:.1f}ms)")

                if save_qvalues:
                    _, local_output = model.predict2(observations)
                    q_values = local_output.ravel()

                action_value = int(np.asarray(jetson_action).squeeze().item())

            else:
                # ---------------- Local inference for remaining steps ----------------
                if save_qvalues:
                    action_arr, q_values_raw = model.predict2(observations)
                    action_value = int(np.asarray(action_arr).squeeze().item())
                    q_values = q_values_raw.ravel()
                else:
                    action_raw = model.predict(observations)
                    action_value = int(np.asarray(action_raw).squeeze().item())

            # Step in environment
            returned_values = environment.step(action_value)
            if len(returned_values) == 3:
                observations, terminate, state = returned_values
            elif len(returned_values) == 4:
                observations, reward, terminate, state = returned_values
            elif len(returned_values) == 5:
                observations, reward, terminate, truncate, state = returned_values

            state['action_value'] = action_value
            if save_qvalues:
                state['q_values'] = q_values
            if save_observations:
                state['observations'] = copy.deepcopy(observations)
            states.append(state)

    finally:
        if sock:
            sock.close()
            print("[WARMUP] Jetson socket connection closed.")

    environment.end()
    end_reason = str(states[-1].get('end', 'UNKNOWN'))

    return states, stats, end_reason

def eval_warmup(environment, model, jetson_ip=None, jetson_port=None, 
                save_observations=False, save_qvalues=False, output_progress=False):
    """
    Runs exactly 1 warmup path across the environment to prime GPU and Jetson state.
    """
    environment.spawner.reset()
    episodes = []

    if environment.spawner.has_more_paths():
        states, stats, end_reason = play_episode_warmup(
            environment,
            model,
            target_step=1,
            save_observations=save_observations,
            save_qvalues=save_qvalues,
            jetson_ip=jetson_ip,
            jetson_port=jetson_port
        )
        episodes.append(states)

        reached_goal = (end_reason == 'Goal')
        is_valid_termination = (end_reason in TERMINATION_REASONS)

        if output_progress:
            print(f"[WARMUP Path 1/1] Finished | Terminator: {end_reason} | Goal reached: {reached_goal} | Valid: {is_valid_termination}")
    else:
        print("[WARMUP Warning] No paths available in spawner.")

    accuracy = 100.0 * np.mean([extract_end_reason(states[-1]) == 'Goal' for states in episodes]) if episodes else 0.0

    return accuracy, episodes