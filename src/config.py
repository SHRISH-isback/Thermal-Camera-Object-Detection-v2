import numpy as np

# --- PHYSICAL HARDWARE GEOMETRY ---
CAMERA_HEIGHT_CM = 75.0          
SENSOR_FOV_DEGREES = 110.0       

# --- PHYSICAL LAYOUT PLANE (INCHES) ---
REAL_WORLD_DIMS = (10.0, 10.0)    
UPSCALED_RES = (640, 480)        

# --- DYNAMIC REFERENCE CALIBRATION ---
# Area configurations tuned for a 10cm reference distance
REF_HEIGHT_CM = 10.0
REF_MIN_AREA_SPAWN = 2500  # Large target footprint expected near lens
REF_MIN_AREA_KEEP = 800

# Fallback limits to prevent settings from scaling to infinity or zero
ABSOLUTE_MIN_AREA_SPAWN = 45 
ABSOLUTE_NOISE_FLOOR = 0.65

# --- PERSISTENCE FILTER GATING ---
# Minimum consecutive frames an object must be tracked before printing telemetry
MIN_TRACKING_AGE = 3             

# --- AMBIENT COMPENSATION BASIS ---
BACKGROUND_LEARNING_RATE = 0.005  
TEMPORAL_SMOOTHING_ALPHA = 0.35  

# --- TRACKING ASSOCIATION GATES ---
MAX_ASSOCIATION_DISTANCE = 5.5    
EDGE_MARGIN_PERCENT = 0.04

# --- MAXIMIZED FULL-VIEW CALIBRATION CORNERS ---
CAMERA_SRC_POINTS = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]])

# --- RADIAL OPTICAL UNWARPING COORDINATES ---
CAMERA_MATRIX = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1.0]], dtype=np.float32)
DIST_COEFFS = np.array([-0.1, 0.05, 0, 0, 0], dtype=np.float32)
DIAGNOSTIC_WRITE_INTERVAL_SEC = 1.0
