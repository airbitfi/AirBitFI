import time
import struct
import pickle
import socket

def wait_for_jetson(ip, port, retry_delay=3.0, max_retries=None):
    """
    Polls the Jetson target until a connection is established.
    Sends a 0-length handshake message and waits for ACK.
    
    Returns:
        sock (socket.socket): Active, connected socket instance.
    Raises:
        ConnectionError: If max_retries is reached without successful handshake.
    """
    print(f"[JETSON SYNC] Waiting for Jetson/NVBitFI to initialize on {ip}:{port}...")

    attempts = 0
    while True:
        attempts += 1
        sock = None
        response = None

        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(90.0)

            sock.connect((ip, port))
            start_time = time.perf_counter()
            # Send 4-byte 0 probe
            sock.sendall(struct.pack('>I', 0))
            # Wait for 4-byte acknowledgement from Jetson
            response = sock.recv(4)
            print(f"[JETSON SYNC] Attempt {attempts}: Received response in {time.perf_counter() - start_time}s.")
            if response and len(response) == 4:
                sock.settimeout(None)
                print(f"[JETSON SYNC] Target active and ready on {ip}:{port}. Proceeding.")
                return sock

        except Exception:
            pass
        finally:
            # Close only if connection or handshake failed
            if sock and (response is None or len(response) != 4):
                sock.close()

        if max_retries is not None and attempts >= max_retries:
            raise ConnectionError(
                f"[JETSON SYNC] Failed to connect to Jetson at {ip}:{port} after {attempts} attempts."
            )

        time.sleep(retry_delay)

def jetson_step_warmup(observations, sock, max_allowed_sec=80.0):
    """
    Transmits observations to the Jetson target and measures inference latency.
    Strict execution: raises ConnectionError or TimeoutError on any failure.
    
    Returns:
        action_value (int): Discrete action returned by remote inference.
        output_data (np.ndarray): Model logits / q-values.
        latency_ms (float): Inference latency in milliseconds.
    """
    try:
        sock.settimeout(max_allowed_sec)

        # 1. Serialize observations
        data_to_send = pickle.dumps(observations, protocol=2)
        msg_size = struct.pack('>I', len(data_to_send))

        # Start latency timer
        start_t = time.perf_counter()

        # 2. Transmit observations payload
        sock.sendall(msg_size + data_to_send)

        # 3. Receive 4-byte response size header
        raw_res_size = sock.recv(4)
        if not raw_res_size or len(raw_res_size) < 4:
            raise ConnectionError(
                "[WARMUP Fatal] Incomplete or missing response header from Jetson (connection dropped)."
            )

        res_size = struct.unpack('>I', raw_res_size)[0]

        # 4. Receive complete payload
        res_data = b""
        while len(res_data) < res_size:
            chunk = sock.recv(min(res_size - len(res_data), 4096))
            if not chunk:
                break
            res_data += chunk

        end_t = time.perf_counter()
        latency_ms = (end_t - start_t) * 1000.0

        if len(res_data) < res_size:
            raise ConnectionError(
                f"[WARMUP Fatal] Incomplete payload received: expected {res_size} bytes, got {len(res_data)} bytes."
            )

        # 5. Deserialize response
        response_dict = pickle.loads(res_data)
        action_value = response_dict['action']
        output_data = response_dict['output_data']

        return action_value, output_data, latency_ms

    except socket.timeout:
        raise TimeoutError(
            f"[WARMUP Fatal] Jetson failed to respond within {max_allowed_sec}s threshold."
        )
    except Exception as e:
        if isinstance(e, (ConnectionError, TimeoutError)):
            raise e
        raise ConnectionError(f"[WARMUP Fatal] Socket communication failure: {e}")

def jetson_step(observations, sock, max_allowed_sec=80.0):
    """
    Sends observations to the Jetson board and measures inference round-trip latency.
    If execution exceeds max_allowed_sec (80s), response is dropped and status is marked as 'DUE'.
    
    Returns:
        (action_value, output_data, latency_ms, status_code)
        status_code: True (OK within {max_allowed_sec}s), 'DUE' (Timeout > {max_allowed_sec}s), False (Socket/Network error)
    """
    try:
        # Set socket timeout slightly above max threshold to avoid indefinite hangs
        sock.settimeout(max_allowed_sec + 10.0)
        
        # 1. Serialize observations
        data_to_send = pickle.dumps(observations, protocol=2)
        msg_size = struct.pack('>I', len(data_to_send))
        
        # Start latency benchmark timer
        start_t = time.perf_counter()
        
        # 2. Transmit observations payload
        sock.sendall(msg_size + data_to_send)
        
        # 3. Receive 4-byte response size header
        raw_res_size = sock.recv(4)
        if not raw_res_size or len(raw_res_size) < 4:
            print("[Jetson Error] Failed to receive 4-byte response header.")
            return None, None, 0, False
            
        res_size = struct.unpack('>I', raw_res_size)[0]
        
        # 4. Read complete response payload
        res_data = b""
        while len(res_data) < res_size:
            chunk = sock.recv(min(res_size - len(res_data), 4096))
            if not chunk:
                break
            res_data += chunk
            
        # Stop benchmark timer
        end_t = time.perf_counter()
        elapsed_sec = end_t - start_t
        latency_ms = elapsed_sec * 1000.0

        # =====================================================================
        # 80-SECOND TIMEOUT CHECK (DUE - Detected Unrecoverable Error)
        # =====================================================================
        if elapsed_sec > max_allowed_sec:
            print(f"\n[DUE] Execution limit exceeded ({elapsed_sec:.2f}s > {max_allowed_sec}s)!")
            print("[DUE] Dropping response and flushing socket buffer...")
            
            # Flush lingering bytes in socket buffer
            sock.settimeout(0.1)
            try:
                while sock.recv(4096):
                    pass
            except (socket.timeout, BlockingIOError):
                pass
            
            sock.settimeout(None)
            return None, None, latency_ms, "DUE"

        if len(res_data) < res_size:
            print("[Jetson Error] Incomplete payload received.")
            return None, None, 0, False
            
        # Deserialize output dictionary
        response_dict = pickle.loads(res_data)
        action_value = response_dict['action']
        output_data = response_dict['output_data']
        
        return action_value, output_data, latency_ms, True

    except socket.timeout:
        print(f"[DUE] Socket timeout! No response within {max_allowed_sec}s.")
        return None, None, 0, "DUE"
        
    except Exception as e:
        print(f"[Jetson Error] Bidirectional communication failure: {e}")
        return None, None, 0, False