# AirBitFI

**AirBitFI** is a Hardware-in-the-Loop (HIL) fault-injection framework designed to evaluate the reliability and resilience of Deep Reinforcement Learning (DRL) policies for autonomous Unmanned Aerial Vehicle (UAV) navigation under transient hardware faults in embedded GPUs.

The framework couples a physics-based UAV simulator (**Microsoft AirSim**) running on a host workstation with an embedded **NVIDIA Jetson** edge accelerator (**Jetson Orin** or **Jetson Nano**) executing the TensorRT-compiled navigation policy. Using binary-level GPU instrumentation (**NVBitFI**), AirBitFI injects transient bit-flips directly into target CUDA kernels corresponding to specific Deep Neural Network (DNN) layers during closed-loop flight, enabling quantitative assessment of both application-level Silent Data Corruptions (SDCs) and system-level mission failures.

---

## Repository Organization

The repository is organized across **two target-specific branches** and **two main top-level directories** separating the host simulation environment from the embedded target fault-injection engine:

### Branch Structure
* **`orin`**: Configured for **NVIDIA Jetson Orin** (`sm_87` architecture), using serialized TensorRT `.plan` engines (`sb3net.plan`).
* **`nano`**: Configured for **NVIDIA Jetson Nano** (`sm_53` architecture), using serialized TensorRT `.trt` engines (`sb3net.trt`).

### Core Directories
* **`host/map_tool_box/`** *(Host Workstation)*:
  Contains the simulation and campaign orchestration stack, including:
  * **Environment & Navigation Modules (`modules/`, `configs/`)**: AirSim interface, drone control wrappers, A* path utilities, and TCP socket communication handlers (`MyJetson.py`) for remote inference on the Jetson board.
  * **DRL Navigation Models (`models/`)**: Pre-trained Stable-Baselines3 navigation agents (`DRL_alpha`, `DRL_beta`) and network definitions (`sb3net.py`).
  * **Campaign Orchestrator & Analysis (`notebooks/`)**: The automated HIL fault-injection campaign runner with checkpoint/resume support (`MyScript_InjectionCampaignWithResume.py`), golden-run evaluation notebooks (`MyNotebook.ipynb`, `navigation_model_eval.ipynb`), and reliability metric computation (`MyMetrics.ipynb`).

* **`device/nvbitfi/`** *(Target NVIDIA Jetson Orin / Nano)*:
  Contains the GPU binary instrumentation and fault-injection framework built on NVIDIA NVBit:
  * **Instrumentation Tools (`profiler/`, `injector/`, `pf_injector/`, `common/`)**: CUDA/C++ NVBit tools for dynamic kernel profiling and runtime register/instruction bit-flip injection.
  * **Campaign Scripts (`scripts/`)**: Configuration parameters (`params.py`), workload profiler (`run_profiler.py`), fault-site generator (`generate_injection_list.py`), single-injection runner (`run_one_injection.py`), and log parser (`parse_results.py`).
  * **Target TensorRT Application (`test-apps/sb3net_trt/`)**: Remote inference server (`trt_inference_remote_injection.py`), execution wrapper (`run.sh`), and serialized TensorRT network engine (`sb3net.plan` on `orin` / `sb3net.trt` on `nano`).

---

## System Requirements

### 1. Host Workstation (Simulation & Orchestration)
* **Operating System**: Ubuntu Linux (20.04 / 22.04) or Windows 10/11 (with WSL2).
* **Hardware**: Dedicated discrete GPU capable of running Unreal Engine / AirSim in real time, and a low-latency LAN connection to the Jetson device.
* **Software Dependencies**:
  * Python 3.12.7 with the dependencies listed in `host/requirements.txt`:
    ```bash
    pip install -r host/requirements.txt
    ```

### 2. Target Edge Device (NVIDIA Jetson)
* **Hardware**:
  * **NVIDIA Jetson AGX Orin / Orin NX** (`orin` branch, Compute Capability `sm_87`), or
  * **NVIDIA Jetson Nano** (`nano` branch, Compute Capability `sm_53`).
* **Software Stack (Tested Versions)**:
  * **Jetson Orin (`orin` branch)**: JetPack `5.1` (L4T `R35.2.1`, Ubuntu `20.04`), CUDA `11.4`, cuDNN `8.6.0`, TensorRT `8.5.2.2`, NVBit `1.7` (also compatible with `1.5.5+`), Python `3.8.10` (`tensorrt==8.5.2.2`, `pycuda==2024.1`, `numpy==1.24.4`).
  * **Jetson Nano (`nano` branch)**: JetPack `4.6` (L4T `R32.6.1`, Ubuntu `18.04`), CUDA `10.2`, cuDNN `8.2.1`, TensorRT `8.2.1.9`, NVBit `1.5.5`, Python `3.6.9` (`tensorrt==8.2.1.9`, `pycuda==2022.1`, `numpy==1.13.3`).

### GPU Timeout Configuration (Jetson Orin)

Dynamic binary instrumentation (NVBitFI) and fault-injection campaigns significantly increase CUDA kernel execution latency on the Jetson Orin GPU. To prevent the Tegra `nvgpu` driver from prematurely resetting the GPU channel and aborting the inference server, disable channel timeouts and extend the watchdog initialization limit before running experiments:

```bash
echo N | sudo tee /sys/kernel/debug/gpu.0/timeouts_enabled
echo 180000 | sudo tee /sys/kernel/debug/gpu.0/ch_wdt_timeout_ms
```
---

## Usage Guide: Running a Full FI Campaign

### Step 1: Golden Run Execution (Fault-Free Baseline)
1. Clone the repository on both the **host workstation** and the **Jetson device**, checking out the branch matching your target platform (`orin` or `nano`):
   ```bash
   git clone -b orin [https://github.com/airbitfi/AirBitFI.git](https://github.com/airbitfi/AirBitFI.git)
   cd AirBitFI
   ```
   *(Replace `orin` with `nano` when deploying on Jetson Nano.)*

2. On the **host workstation**, open **`host/map_tool_box/notebooks/MyNotebook.ipynb`** and run the **Golden Run** cell.
3. Executing this cell runs the fault-free baseline flight and automatically generates the **Excel report** (also the **pickle** file) along with the **output directories and step-by-step trajectories**, which serve as the reference steps for the subsequent fault-injection runs.

---

### Step 2: Setup & Target Compilation on Jetson
1. Clone the repository and check out the branch matching your target Jetson platform (`orin` or `nano`):
   ```bash
   git clone -b orin [https://github.com/airbitfi/AirBitFI.git](https://github.com/airbitfi/AirBitFI.git)
   cd AirBitFI
   ```
   *(Replace `orin` with `nano` when deploying on Jetson Nano.)*

2. On the **Jetson device**, place `device/nvbitfi` inside your NVBit installation (`<PATH_TO_NVBIT>/tools/nvbitfi`), export `NVBITFI_HOME`, and compile the profiler and injector libraries:
   ```bash
   export NVBITFI_HOME=/path/to/nvbit_release/tools/nvbitfi
   cd $NVBITFI_HOME/profiler && make
   cd $NVBITFI_HOME/injector && make
   ```

### Step 3: Connection Test with the Jetson
1. From the **host workstation**, open a terminal and connect to the **Jetson device** via SSH with local port forwarding enabled on `<PORT>`:
   ```bash
   ssh -o ExitOnForwardFailure=yes -L <PORT>:127.0.0.1:<PORT> <JETSON_USER>@<JETSON_IP>
   ```

2. Inside the Jetson terminal session, navigate to the TensorRT inference directory and launch the remote inference server so it waits for incoming connections:
   ```bash
   cd $NVBITFI_HOME/test-apps/sb3net_trt
   python3 trt_inference_remote_injection.py
   ```

3. On the **host workstation**, open **`host/map_tool_box/notebooks/MyNotebook.ipynb`**, configure the appropriate connection parameters (e.g., host `127.0.0.1` and port `<PORT>`), and run the **Test connection** cell.
4. Once the connection succeeds, go on with the injection campaigns.

---



### Step 4: Executing the Fault-Injection Campaign on a Single DNN Layer
Once the connection test in Step 3 succeeds, you can launch the fault-injection campaign on the **Jetson device**:

1. **Configure campaign parameters and target kernels**:
   * Open `$NVBITFI_HOME/scripts/params.py` and configure the campaign parameters (transient fault model, number of injections and also the interval of kernels to target in the campaign).
   * Select the target CUDA kernel(s) corresponding to the DNN layer under test from the entries available in `nvbitfi-igprofile.txt`.

2. **Start the campaign script on the Jetson device**:
   * Execute `test_sb3net_trt.sh` to start the campaign workflow:
     ```bash
     cd $NVBITFI_HOME/scripts
     ./test_sb3net_trt.sh
     ```

3. **Phase 1 — Instruction Profiling (Host Warm-Up)**:
   * The first phase of `test_sb3net_trt.sh` profiles the dynamic GPU instructions, leaving the Jetson board waiting for a sample observation from the host.
   * On the **host workstation**, open **`host/map_tool_box/notebooks/MyNotebook.ipynb`** and run the **Warm up** cell to send the sample observation and complete profiling.

4. **Phase 2 — Closed-Loop Fault-Injection Execution**:
   * Once profiling completes and the fault-injection phase starts, run the campaign orchestrator on the **host workstation**:
     ```bash
     cd host/map_tool_box/notebooks
     python3 MyScript_InjectionCampaignWithResume.py
     ```
   * Wait until the script completes all scheduled injections across the fault list (saving incremental checkpoints for resume support).

> **Note for Extensive Campaigns:** For long-running campaigns, connect to the **Jetson device** using **`screen`** so that `test_sb3net_trt.sh` continues running if the SSH session disconnects, and launch the host-side campaign script (`MyScript_InjectionCampaignWithResume.py`) inside an **X2Go** session, which maintains the desktop session and port forwarding uninterrupted.

### Step 5: Results Analysis & Metric Extraction
1. Once the fault-injection campaign completes, open **`host/map_tool_box/notebooks/MyMetrics.ipynb`** on the **host workstation**.
2. Set the path to the campaign output logs (alongside the golden baseline generated in Step 1) and execute the notebook cells.
3. `MyMetrics.ipynb` processes the recorded trajectories, episode outcomes, and target fault logs to extract the reliability metrics detailed in the section below.
## Reliability Metrics & Calculation Procedure

Reliability evaluation is performed in **`host/map_tool_box/notebooks/MyMetrics.ipynb`**, which aligns the fault-free baseline telemetry log (`golden_*.xlsx` / `.csv` from `golden_runs/excel/`) with the fault-injected campaign log (`injected_*.xlsx` / `.csv` from `injection_campaigns/<CAMPAIGN_NAME>/`) across all common evaluated episodes *N* = |`Path_ID`<sub>gold</sub> ∩ `Path_ID`<sub>faulty</sub>|.

The script exports a multi-sheet Excel report (`fault_injection_metrics_evaluation_<timestamp>.xlsx`) containing per-episode details (**`Per_Path_Details`**) and campaign-wide aggregates (**`Campaign_Summary`**) across the following metrics:

---

### 1. Fault Outcome Classification (`Fault_Impact`)
Each evaluated episode (`Path_ID`) is classified into one of three mutually exclusive outcome categories by inspecting step-level injection flags (`Is_Injected_Step`, `Injection_Status`), the episode terminator (`Path_Final_Terminator`), and the sequence of predicted control actions (`Predicted_Action`):

- **Detected Unrecoverable Errors (`DUE`)**: Assigned if any injected step reports `Injection_Status` ∈ {`DUE`, `ERROR`} **or** if the episode terminates with `Path_Final_Terminator` ∈ {`TIMEOUT`, `DUE`, `NORESPONSE`, `CONNECTION_ERROR`}.
- **Masked Faults (`Masked`)**: Not a DUE, and the entire sequence of `Predicted_Action` values matches the golden baseline step-for-step ($`\mathbf{a}_{\text{faulty}} = \mathbf{a}_{\text{gold}}`$).
- **Silent Data Corruptions (`SDC`)**: Not a DUE, and at least one step's `Predicted_Action` diverges from the golden baseline ($`\mathbf{a}_{\text{faulty}} \neq \mathbf{a}_{\text{gold}}`$).

$$
\text{Masked Rate} = \frac{N_{\text{Masked}}}{N} \times 100\%, \qquad \text{SDC Rate} = \frac{N_{\text{SDC}}}{N} \times 100\%, \qquad \text{DUE Rate} = \frac{N_{\text{DUE}}}{N} \times 100\%
$$

---

### 2. Mission Success Rate & Success Rate Degradation (`SRD`)
Using the terminal boolean flag `Path_Goal_Reached` across the $`N`$ evaluated paths ($`N_{\text{Goal, gold}}`$ for the golden run and $`N_{\text{Goal, faulty}}`$ for the fault-injected run):

- **Golden Success Rate ($`\text{SR}_{\text{gold}}`$)** and **Faulty Success Rate ($`\text{SR}_{\text{faulty}}`$)**:

$$
\text{SR}_{\text{gold}} = \frac{N_{\text{Goal, gold}}}{N} \times 100\%, \qquad \text{SR}_{\text{faulty}} = \frac{N_{\text{Goal, faulty}}}{N} \times 100\%
$$

- **Success Rate Degradation ($`\text{SRD}`$)**:
  Relative drop in mission success rate induced by the injected faults (defined as $`0\%`$ if $`N_{\text{Goal, gold}} = 0`$):

$$
\text{SRD} = \frac{N_{\text{Goal, gold}} - N_{\text{Goal, faulty}}}{N_{\text{Goal, gold}}} \times 100\%
$$

---

### 3. Trajectory Deviation & Execution Overhead Metrics
For each episode `Path_ID` (sorted by `Step_ID`), `MyMetrics.ipynb` computes four spatial and temporal degradation metrics:

1. **Step Count Difference ($`\Delta\text{Steps}`$)**:
   Difference between the number of executed steps in the faulty episode ($`T_{\text{faulty}}`$) and the golden episode ($`T_{\text{gold}}`$), averaged across all episodes as `Mean_Delta_Steps`:

$$
\Delta\text{Steps} = T_{\text{faulty}} - T_{\text{gold}}
$$

2. **Travel Distance Increase / Deviation ($`\text{TDI}`$)**:
   For each trajectory, the planar Manhattan path length $`L`$ is computed from consecutive `(Point_X, Point_Y)` waypoints:

$$
L = \sum_{t=1}^{T-1} \left( |x_{t+1} - x_t| + |y_{t+1} - y_t| \right)
$$

   The relative path length deviation $`\text{TDI}`$ is then defined as *(with boundary handling: $`\text{TDI} = 0\%`$ when $`L_{\text{gold}} = L_{\text{faulty}} = 0`$, and $`\text{TDI} = 100\%`$ when $`L_{\text{gold}} = 0`$ and $`L_{\text{faulty}} \neq 0`$)*:

$$
\text{TDI} = \frac{|L_{\text{faulty}} - L_{\text{gold}}|}{L_{\text{gold}}} \times 100\%
$$

3. **Mean Path Deviation ($`\text{MPD}`$) & Maximum Euclidean Distance (`Max_Euclidean`)**:
   The 3D trajectories $`\mathbf{p}_{\text{gold}}(t) = (x_g(t), y_g(t), z_g(t))`$ and $`\mathbf{p}_{\text{faulty}}(t) = (x_f(t), y_f(t), z_f(t))`$ are aligned step-by-step up to $`T_{\max} = \max(T_{\text{gold}}, T_{\text{faulty}})`$, padding the shorter trajectory with its final recorded coordinate $`\mathbf{p}_{\text{last}}`$:

$$
d(t) = \left\lVert \mathbf{p}_{\text{gold}}(t) - \mathbf{p}_{\text{faulty}}(t) \right\rVert_2, \qquad t = 1, \dots, T_{\max}
$$

$$
\text{MPD} = \frac{1}{T_{\max}} \sum_{t=1}^{T_{\max}} d(t) \quad [\text{m}], \qquad \text{Max\textunderscore Euclidean} = \max_{1 \le t \le T_{\max}} d(t) \quad [\text{m}]
$$

In the **`Campaign_Summary`** sheet, $`\text{TDI}`$ and $`\text{MPD}`$ are reported both across **all evaluated episodes** (`Mean_TDI_All (%)`, `Mean_MPD_All (m)`) and restricted to **goal-reaching episodes only** (`Mean_TDI_Goal_Only (%)`, `Mean_MPD_Goal_Only (m)`).