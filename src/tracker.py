import numpy as np
import time
import config

class CentroidTracker:
    def __init__(self, max_disappeared=6):
        self.next_object_id = 1
        self.objects = {}       
        self.disappeared = {}   
        self.max_disappeared = max_disappeared

    def register(self, centroid, bbox, temp):
        self.objects[self.next_object_id] = {
            "centroid": centroid,
            "bbox": bbox,
            "temperature": temp,
            "speed": 0.0,
            "last_seen": time.time(),
            "hits": 1
        }
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.array([r[:2] for r in rects])
        
        if len(self.objects) == 0:
            for i in range(len(rects)):
                self.register(rects[i][:2], rects[i][2:6], rects[i][6])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = np.array([self.objects[oid]["centroid"] for oid in object_ids])

            D = np.linalg.norm(object_centroids[:, np.newaxis] - input_centroids, axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                
                # Links moving tracking centers using dynamic association gates
                if D[row, col] > config.MAX_ASSOCIATION_DISTANCE: 
                    continue

                object_id = object_ids[row]
                prev_data = self.objects[object_id]
                
                dt = time.time() - prev_data["last_seen"]
                speed = (D[row, col] / dt) if dt > 0 else prev_data["speed"]
                new_centroid = prev_data["centroid"] if D[row, col] < 0.10 else rects[col][:2]

                self.objects[object_id] = {
                    "centroid": new_centroid,
                    "bbox": rects[col][2:6],
                    "temperature": rects[col][6],
                    "speed": 0.6 * prev_data["speed"] + 0.4 * speed,
                    "last_seen": time.time(),
                    "hits": prev_data["hits"] + 1
                }
                self.disappeared[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            for row in set(range(D.shape[0])).difference(used_rows):
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for col in set(range(D.shape[1])).difference(used_cols):
                self.register(rects[col][:2], rects[col][2:6], rects[col][6])

        return self.objects
