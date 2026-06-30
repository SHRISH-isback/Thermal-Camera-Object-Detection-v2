import cv2
import numpy as np
import config

class SpatialTransformer:
    def __init__(self):
        w_px, h_px = config.UPSCALED_RES
        
        self.dst_points = np.float32([
            [0, 0],
            [w_px, 0],
            [w_px, h_px],
            [0, h_px]
        ])
        
        self.H = cv2.getPerspectiveTransform(config.CAMERA_SRC_POINTS, self.dst_points)
        self.K = config.CAMERA_MATRIX
        self.dist = config.DIST_COEFFS
        self.recalibrate_geometry()

    def recalibrate_geometry(self):
        fov_rad = np.deg2rad(config.SENSOR_FOV_DEGREES)
        # Total ground width covered by camera view field (in cm converted to inches)
        self.view_width_inches = 2 * config.CAMERA_HEIGHT_CM * np.tan(fov_rad / 2) * 0.393701
        # Scale height based on aspect ratio (640x480 -> 4:3)
        self.view_height_inches = self.view_width_inches * (config.UPSCALED_RES[1] / config.UPSCALED_RES[0])

        # Capture width resolution pixel scale mapping index
        self.inches_per_pixel = self.view_width_inches / config.UPSCALED_RES[0]

    def get_real_world_coords(self, px, py):
        center_x = config.UPSCALED_RES[0] / 2
        center_y = config.UPSCALED_RES[1] / 2
        
        real_x = (px - center_x) * self.inches_per_pixel
        real_y = (py - center_y) * self.inches_per_pixel
        return real_x, real_y

    def rectify_full_frame(self, frame):
        undistorted = cv2.undistort(frame, self.K, self.dist)
        rectified = cv2.warpPerspective(undistorted, self.H, config.UPSCALED_RES)
        return rectified
