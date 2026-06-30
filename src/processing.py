import cv2
import numpy as np
import config

class HeatDetector:
    def __init__(self):
        from spatial import SpatialTransformer
        self.transformer = SpatialTransformer()
        self.learning_rate = config.BACKGROUND_LEARNING_RATE
        self.background_model = None
        self.smoothed_frame = None

    def process_frame(self, raw_matrix):
        raw_float = raw_matrix.astype(np.float32)
        
        if self.smoothed_frame is None:
            self.smoothed_frame = raw_float.copy()
        else:
            cv2.accumulateWeighted(raw_float, self.smoothed_frame, config.TEMPORAL_SMOOTHING_ALPHA)
            
        # FIX: Filter noise at the native low-res layer before upscaling expands it
        clean_raw = cv2.GaussianBlur(self.smoothed_frame, (3, 3), 0)
        
        fine_thermal = cv2.resize(clean_raw, config.UPSCALED_RES, interpolation=cv2.INTER_CUBIC)
        fine_thermal = self.transformer.rectify_full_frame(fine_thermal)
        fine_thermal = cv2.bilateralFilter(fine_thermal, 7, 15, 15)

        if self.background_model is None:
            self.background_model = fine_thermal.copy()
            
        raw_diff = cv2.absdiff(fine_thermal, self.background_model)

        diff_median = np.median(raw_diff)
        diff_std = np.std(raw_diff)
        
        bounded_std = np.clip(diff_std, 0.1, 1.2)
        adaptive_thresh = diff_median + (2.5 * bounded_std)
        
        # FIX: Scale noise floor down as height scales up to counter thermal dilution
        height_ratio = config.REF_HEIGHT_CM / config.CAMERA_HEIGHT_CM
        dynamic_noise_floor = max(config.ABSOLUTE_NOISE_FLOOR, 1.5 * height_ratio)
        thresh_val = max(dynamic_noise_floor, adaptive_thresh)

        _, binary_mask = cv2.threshold(raw_diff, thresh_val, 255, cv2.THRESH_BINARY)
        binary_mask = binary_mask.astype(np.uint8)

        # FIX: Morphological kernel sizes scale with height to prevent swallowing tiny distant targets
        morph_size = max(5, int(21 * (config.REF_HEIGHT_CM / config.CAMERA_HEIGHT_CM)))
        if morph_size % 2 == 0: morph_size += 1
        
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_size, morph_size))
        
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)

        inverse_mask = cv2.bitwise_not(binary_mask)
        cv2.accumulateWeighted(fine_thermal, self.background_model, self.learning_rate, mask=inverse_mask)

        return fine_thermal, binary_mask
