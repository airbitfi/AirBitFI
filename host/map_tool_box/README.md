# Map Tool Box — Discretized Microsoft AirSim Simulator

This module provides a **discretized version of the realistic Microsoft AirSim simulator**, enabling offline and Hardware-in-the-Loop (HIL) UAV navigation, trajectory evaluation, and fault-injection campaigns using pre-recorded sensor and map environments without requiring a live Unreal Engine instance.

---

## Installation & Dataset Setup

1. **Create a Python environment** (using Anaconda or Miniconda) with **Python `3.12.7`**:
   ```bash
   conda create -n map_toolbox python=3.12.7
   ```

2. **Activate the environment**:
   ```bash
   conda activate map_toolbox
   ```

3. **Install dependencies (`requirements.bat` & updated `host/requirements.txt`)**:
   * It is required to run `requirements.bat` so that all sequential `pip` commands execute in order and satisfy library dependency constraints:
     * **On Windows (Command Line Interface / CLI)**: run the `.bat` executable directly from `host/map_tool_box/`:
       ```cmd
       requirements.bat
       ```
     * **On Linux / WSL2**: execute `requirements.bat` as a standard Bash script:
       ```bash
       bash requirements.bat
       ```
   * **Important Note on `requirements.txt`**: The up-to-date version of `requirements.txt` is the one located in the **`host/`** directory (`host/requirements.txt`), **not** the version included in Google Drive. Install/align the updated host dependencies from `host/map_tool_box/` using:
     ```bash
     pip install -r ../requirements.txt
     ```

4. **Download the map dataset**:
   Download `AirSimNH.zip` from Google Drive:
   * [Download `AirSimNH.zip`](https://drive.google.com/file/d/1auAPeuFJl6NqC-o-_VLTGxOSEAyfNq3q/view?usp=drive_link)

5. **Place the dataset in the target directory**:
   Move `AirSimNH.zip` into the `maps/` directory inside `host/map_tool_box/` (create `maps/` or any missing `sensors/` parent directories if they are not already present).

6. **Extract the archive**:
   Unzip `AirSimNH.zip` inside `maps/`:
   ```bash
   cd maps
   unzip AirSimNH.zip
   ```

7. **Remove the cached map file**:
   Delete `file_map.p` inside the extracted `AirSimNH/DepthV1/sensors/` directory:
   ```bash
   rm AirSimNH/DepthV1/sensors/file_map.p
   ```