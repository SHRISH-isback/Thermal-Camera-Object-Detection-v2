import time
import numpy as np

try:
    import board
    import busio
    import adafruit_mlx90640
    HARDWARE_AVAILABLE = True
except ImportError:
    HARDWARE_AVAILABLE = False

class ThermalSensor:
    def __init__(self):
        if HARDWARE_AVAILABLE:
            self.i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
            self.mlx = adafruit_mlx90640.MLX90640(self.i2c)
            self.mlx.refresh_rate = adafruit_mlx90640.RefreshRate.REFRESH_16_HZ
            self.frame = [0] * 768
            print("[INFO] Connected to live MLX90640 sensor hardware over I2C.")
        else:
            print("[WARN] Hardware interface missing. Booting script in simulation environment.")
            self.frame = None

    def get_raw_matrix(self):
        if HARDWARE_AVAILABLE:
            try:
                self.mlx.getFrame(self.frame)
                return np.array(self.frame).reshape((24, 32))
            except Exception:
                # Catch temporary hardware dropouts without interrupting code execution loops
                return None
        else:
            time.sleep(0.0625) # Mimic native 16Hz hardware timing clock
            matrix = np.full((24, 32), 24.5 + 0.1 * np.sin(time.time() * 0.05))
            
            # Synthesize an agnostic hot profile and cold profile to verify processing logic
            t = time.time() * 0.3
            cx1, cy1 = int(16 + 6 * np.cos(t)), int(12 + 4 * np.sin(t))
            cx2, cy2 = int(10 + 3 * np.sin(t * 1.5)), int(18 + 2 * np.cos(t * 1.2))
            
            matrix[cy1-1:cy1+2, cx1-2:cx1+2] = 34.0  # Hot Target Signatures
            matrix[cy2, cx2] = 16.5                  # Cold Target Signatures (e.g., cold object in sunlight)
            return matrix
