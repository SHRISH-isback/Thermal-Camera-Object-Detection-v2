import time
import cv2
import numpy as np
import config
from hardware import ThermalSensor
from processing import HeatDetector
from tracker import CentroidTracker

def main():
    sensor = ThermalSensor()
    detector = HeatDetector()
    tracker = CentroidTracker(max_disappeared=5)
    
    w_px, h_px = config.UPSCALED_RES
    margin_w = int(w_px * config.EDGE_MARGIN_PERCENT)
    margin_h = int(h_px * config.EDGE_MARGIN_PERCENT)
    
    print("\n" + "="*65)
    print("  Unified Object Coordinate Tracker Core Booted")
    print("  Adaptive Height Scale & Localized Hysteresis Connected")
    print("="*65 + "\n")
    
    time.sleep(1.0)
    prev_frame_time = time.time()
    last_diagnostic_write = 0.0

    try:
        while True:
            raw_matrix = sensor.get_raw_matrix()
            if raw_matrix is None:
                continue
                
            detector.transformer.recalibrate_geometry()
            fine_thermal, binary_mask = detector.process_frame(raw_matrix)
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            raw_detections = []
            
            # FIX: Calculate dynamic target size expectations based on physical Inverse-Square law
            height_scale = (config.REF_HEIGHT_CM / config.CAMERA_HEIGHT_CM) ** 2
            current_min_spawn = max(config.ABSOLUTE_MIN_AREA_SPAWN, int(config.REF_MIN_AREA_SPAWN * height_scale))
            current_min_keep = max(config.ABSOLUTE_MIN_AREA_SPAWN // 2, int(config.REF_MIN_AREA_KEEP * height_scale))
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                rx, ry, rw, rh = cv2.boundingRect(cnt)
                
                if rx < margin_w or ry < margin_h or (rx + rw) > (w_px - margin_w) or (ry + rh) > (h_px - margin_h):
                    if area < (current_min_spawn * 2.0):
                        continue
                
                M = cv2.moments(cnt)
                if M["m00"] == 0: continue
                cx_px = M["m10"] / M["m00"]
                cy_px = M["m01"] / M["m00"]
                
                # FIX: Localized Spatial Hysteresis
                # Check if this contour falls inside or near an existing active track's bounding box
                near_existing_track = False
                for obj_id, data in tracker.objects.items():
                    bx, by, bw, bh = data["bbox"]
                    pad = 40  # Pixel padding around existing tracks
                    if (bx - pad <= cx_px <= bx + bw + pad) and (by - pad <= cy_px <= by + bh + pad):
                        near_existing_track = True
                        break
                
                # Apply localized area verification rules
                if near_existing_track:
                    if area < current_min_keep: continue
                else:
                    if area < current_min_spawn: continue
                
                cx_in, cy_in = detector.transformer.get_real_world_coords(cx_px, cy_px)
                
                mask = np.zeros(binary_mask.shape, dtype=np.uint8)
                cv2.drawContours(mask, [cnt], -1, 255, -1)
                contour_temps = fine_thermal[mask > 0]
                contour_bg = detector.background_model[mask > 0]
                
                if len(contour_temps) > 0:
                    abs_deltas = np.abs(contour_temps - contour_bg)
                    peak_delta_idx = np.argmax(abs_deltas)
                    representative_temp = contour_temps[peak_delta_idx]
                else:
                    representative_temp = 0.0
                
                raw_detections.append([
                    float(cx_in), float(cy_in), 
                    int(rx), int(ry), int(rw), int(rh), 
                    float(representative_temp)
                ])
            
            tracked_objects = tracker.update(raw_detections)
            current_time = time.time()
            
            confirmed_objects = {}
            frame_output_lines = []
            
            for obj_id, data in tracked_objects.items():
                if data["hits"] >= config.MIN_TRACKING_AGE:
                    cx_in, cy_in = data["centroid"]
                    confirmed_objects[obj_id] = data
                    
                    x_val, y_val = round(float(cx_in), 2), round(float(cy_in), 2)
                    t_val = round(float(data["temperature"]), 1)
                    frame_output_lines.append(f"[ID {obj_id:02d}] X: {x_val:5.2f} in | Y: {y_val:5.2f} in | Temp: {t_val:4.1f}°C")
            
            if len(frame_output_lines) > 0:
                print(f"\n--- Timestamp: {current_time:.2f} ---")
                for line in frame_output_lines: print(line)
            
            # UI Render Engine
            f_min, f_max = np.min(fine_thermal), np.max(fine_thermal)
            if (f_max - f_min) < 2.0: f_max = f_min + 2.0
            norm_thermal = np.clip(fine_thermal, f_min, f_max)
            norm_thermal = cv2.normalize(norm_thermal, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            display_frame = cv2.applyColorMap(norm_thermal, cv2.COLORMAP_JET)
            workspace_canvas = np.full((h_px, w_px, 3), 245, dtype=np.uint8)
            
            for i in range(1, 10):
                grid_x, grid_y = int((i / 10.0) * w_px), int((i / 10.0) * h_px)
                cv2.line(workspace_canvas, (grid_x, 0), (grid_x, h_px), (225, 225, 225), 1)
                cv2.line(workspace_canvas, (0, grid_y), (w_px, grid_y), (225, 225, 225), 1)
            
            for obj_id, data in confirmed_objects.items():
                cx_in, cy_in = data["centroid"]
                rx, ry, rw, rh = data["bbox"]
                
                cv2.rectangle(display_frame, (int(rx), int(ry)), (int(rx + rw), int(ry + rh)), (255, 255, 255), 1)
                half_w = detector.transformer.view_width_inches / 2
                half_h = detector.transformer.view_height_inches / 2
                px_cx = int(((cx_in + half_w) / detector.transformer.view_width_inches) * w_px)
                px_cy = int(((cy_in + half_h) / detector.transformer.view_height_inches) * h_px)
                
                if 0 <= px_cx < w_px and 0 <= px_cy < h_px:
                    cv2.circle(workspace_canvas, (px_cx, px_cy), 6, (0, 140, 255), -1)
                    cv2.putText(workspace_canvas, f"ID {obj_id:02d}: {data['temperature']:.1f}C", (px_cx + 10, px_cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (50, 50, 50), 1, cv2.LINE_AA)
            
            fps = 1.0 / (current_time - prev_frame_time)
            prev_frame_time = current_time
            cv2.putText(display_frame, f"Thermal Field | {fps:.1f} FPS", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(workspace_canvas, f"Spatial Canvas ({config.CAMERA_HEIGHT_CM}cm)", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (75, 75, 75), 1, cv2.LINE_AA)
            
            diagnostic_panel = np.hstack([display_frame, workspace_canvas])
            if current_time - last_diagnostic_write >= config.DIAGNOSTIC_WRITE_INTERVAL_SEC:
                cv2.imwrite('live_view.jpg', diagnostic_panel)
                last_diagnostic_write = current_time
                
            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n[HALT] Tracking program terminated.")

if __name__ == "__main__":
    main()
