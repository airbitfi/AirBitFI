#!/bin/bash
# NVBitFI will inject the profiler/injector via the PRELOAD_FLAG variable

# Automatically gets the path of the folder where this script is located.
APP_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

#export NVBITFI_SKIP_KERNELS=100000

# Running the Python script with the dynamic path.
# Change 'trt_remote_injection.py' to the name of your new application file
eval ${PRELOAD_FLAG} python3 "${APP_DIR}/trt_inference_remote_injection.py" > stdout.txt 2> stderr.txt