import socket
import pickle
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import os
import sys
import struct
#import time

# --- CONFIGURATION ---
JETSON_IP = '0.0.0.0'
PORT = 5005
PLAN_PATH = "nvbit_release/tools/nvbitfi/test-apps/sb3net_trt/sb3net.plan"
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def allocate_bindings_zero_copy(engine):
    """Allocate unified memory (Zero-Copy) for single inference"""
    host_inout = {}
    bindings_ptrs = []
    np_dtype = np.float32

    # Input 1: Image (3 * 144 * 256)
    host_mem_img = cuda.pagelocked_empty(110592, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_img.base.get_device_pointer()))
    host_inout["input.1"] = {"buffer": host_mem_img}

    # Input 2: Auxiliary vector (1 * 12)
    host_mem_vec = cuda.pagelocked_empty(12, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_vec.base.get_device_pointer()))
    host_inout["27"] = {"buffer": host_mem_vec}

    # Output (1 * 20)
    host_mem_out = cuda.pagelocked_empty(20, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_out.base.get_device_pointer()))
    host_inout["output"] = {"buffer": host_mem_out}

    return bindings_ptrs, host_inout

def main():
    '''
    # --- START TIMER ---
    start_time = time.perf_counter()
    '''
    # 1. Configuration and opening of the Socket Server
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    # REUSEPORT is crucial to allow the OS to immediately reassign the port after the server is closed
    try:
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    except AttributeError:
        pass

    server_sock.bind((JETSON_IP, PORT))
    server_sock.listen(1)

    print(f"[READY] Injection server ready waiting on port {PORT}...")

    inference_done = False

    # Looping until we have successfully completed the single inference requested
    while not inference_done:
        conn = None
        try:
            conn, addr = server_sock.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            
            while True:
                # 2. Receiving the header (packet length)
                raw_size = conn.recv(4)
                print(raw_size)
                if not raw_size:
                    break
                    
                size = int.from_bytes(raw_size, 'big')

                # --- HANDSHAKE MANAGEMENT (PING/PONG) ---
                if size == 0:
                    conn.sendall((999).to_bytes(4, 'big'))
                    print("[HANDSHAKE] Received ping from PC. Responded with PONG.")
                    continue 

                # --- GESTIONE INFERENZA REALE (L'unico step di questo run) ---
                print(f"[DATA] Received observation for injection ({size} bytes)...")
                
                # 3. Receiving the complete payload (pickle)
                data = b""
                while len(data) < size:
                    packet = conn.recv(size - len(data))
                    if not packet:
                        break
                    data += packet

                if len(data) < size:
                    print("[ERROR] Incomplete data packet.")
                    break

                # 4. Deserializing and processing the received observation
                obs = pickle.loads(data)
                img = obs['img'].astype(np.float32) / 255.0
                vec = obs['vec'].astype(np.float32)

                print("[ENGINE] Loading TensorRT model...")
                with open(PLAN_PATH, "rb") as f:
                    engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())
                
                context = engine.create_execution_context()
                bindings_ptrs, host_inout = allocate_bindings_zero_copy(engine)

                # Directly writing data into the mapped buffers (Zero-Copy)
                host_inout['input.1']['buffer'][:] = img.ravel()
                host_inout['27']['buffer'][:] = vec.ravel()

                print("[INFERENCE] Executing inference under Fault Injection...")
                ok = context.execute_v2(bindings_ptrs)
                if not ok:
                    raise RuntimeError("Critical error during TensorRT inference!")

                # Extracting the resulting action from the output buffer
                output_buffer = host_inout['output']['buffer']
                action = int(np.argmax(output_buffer))

                # Converting the pagelocked host buffer into a standard numpy array for serialization
                output_array = np.array(output_buffer, dtype=np.float32)

                # 6. We pack the action and output_data into a serialized dictionary
                response_payload = pickle.dumps({
                    'action': action,
                    'output_data': output_array
                }, protocol=2)

                # 7. Sending the response (Size + Payload)
                response_size = struct.pack('>I', len(response_payload))
                conn.sendall(response_size + response_payload)
                
                print(f"[SUCCESS] Response sent to PC (Action: {action} | Output shape: {output_array.shape}).")
                # Mark that the inference has been successfully completed
                inference_done = True
                break

        except Exception as e:
            print(f"[ERROR] Error during session: {e}")

            # In case of a critical error, we still exit to avoid blocking NVBitFI
            inference_done = True 
        finally:
            if conn:
                conn.close()

    # --- CLEAN SHUTDOWN ---
    server_sock.close()
    
    sys.exit(0) # Notifying NVBitFI that the execution has completed successfully
if __name__ == "__main__":
    main()
