#!/bin/bash

#export CUDA_HOME=/usr/local/cuda-11.4
#export PATH=$CUDA_HOME/bin:$PATH
#export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/usr/lib/aarch64-linux-gnu/tegra:$LD_LIBRARY_PATH

# NVBitFI will inject the profiler/injector via the PRELOAD_FLAG variable

# Obtains the path of the folder where this script is located automatically.
APP_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Executing Python using the dynamic path.
# Change 'trt_inference_remote_injection.py' with the name of your new application file
eval ${PRELOAD_FLAG} python3 "${APP_DIR}/trt_inference_remote_injection.py" > stdout.txt 2> stderr.txt