"""
Improved Rainfall Prediction System
OPTIMIZED: Safe Image Decoding & Color Map Handling
"""

import cv2
import numpy as np
import base64
import os
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from pymongo import MongoClient, DESCENDING
from dotenv import load_dotenv

load_dotenv()

# Setup Logger (Gunakan logger yang sudah dikonfigurasi di api.py atau default)
logger = logging.getLogger("predictor")

# ===== KONFIGURASI =====
MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "db_curah_hujan")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rainfall_records")
PREDICTION_COLLECTION_NAME = os.getenv("PREDICTION_COLLECTION_NAME", "prediksi")

OPTICAL_FLOW_METHOD = "DualTVL1"
PREDICTION_MINUTES = list(range(10, 181, 10))
PREDICTION_STEP_MINUTES = 10
DEFAULT_NUM_FRAMES = 12
MIN_FRAMES_REQUIRED = 6
MAX_FRAMES_ALLOWED = 18
FRAME_TIME_WINDOW_HOURS = 24.0
SEARCH_RADIUS_KM = 1.0
MIN_DBZ_THRESHOLD = 0.5
FLOW_SMOOTHING_KERNEL = 5
INTENSITY_DECAY_PER_STEP = 0.98
MOTION_DAMPING_PER_STEP = 0.99
USE_ENSEMBLE_FLOW = True
MIN_FLOW_CONFIDENCE = 0.3

# ===== UTILS =====
def dbz_to_rain_rate(dbz: float) -> float:
    if dbz < MIN_DBZ_THRESHOLD: return 0.0
    Z = 10 ** (dbz / 10)
    return max(0.0, (Z / 200) ** (1 / 1.6))

def get_rain_intensity(mm_per_hour: float) -> str:
    if mm_per_hour < 0.5: return "No Rain"
    elif mm_per_hour < 2: return "Light Rain"
    elif mm_per_hour < 10: return "Moderate Rain"
    elif mm_per_hour < 50: return "Heavy Rain"
    else: return "Very Heavy Rain"

def parse_radar_time(time_str: str) -> Optional[datetime]:
    try:
        time_clean = time_str.replace(' WIB', '').replace(' UTC', '').strip()
        return datetime.strptime(time_clean, '%Y-%m-%d %H:%M')
    except:
        return None

# ===== CLASSES =====

class MongoDBRadarSource:
    def __init__(self, uri: str, db_name: str, collection_name: str):
        self.client = MongoClient(uri)
        self.db = self.client[db_name]
        self.collection = self.db[collection_name]

    def get_latest_records(self, limit: int, time_window_hours: float) -> List[Dict]:
        cutoff_time = datetime.now() - timedelta(hours=time_window_hours)
        cutoff_str = cutoff_time.strftime('%Y-%m-%d %H:%M')

        query = {"metadata.radarTime": {"$exists": True, "$gte": cutoff_str}}
        records = list(self.collection.find(query).sort("metadata.radarTime", DESCENDING).limit(limit))

        if not records:
            records = list(self.collection.find({"metadata.radarTime": {"$exists": True}}).sort("metadata.radarTime", DESCENDING).limit(limit))

        records.reverse()
        return records

    def decode_radar_image(self, base64_str: str) -> Optional[np.ndarray]:
        try:
            if not base64_str or len(base64_str) < 100:
                logger.warning("Image base64 string too short or empty.")
                return None

            if ',' in base64_str:
                base64_str = base64_str.split(',')[1]

            # Validasi padding base64
            missing_padding = len(base64_str) % 4
            if missing_padding:
                base64_str += '=' * (4 - missing_padding)

            nparr = np.frombuffer(base64.b64decode(base64_str), np.uint8)

            if nparr.size == 0:
                logger.warning("Decoded buffer is empty.")
                return None

            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                logger.warning("OpenCV failed to decode image (result is None).")
            return img
        except Exception as e:
            logger.error(f"Image decode error: {e}")
            return None

    def extract_bounds_from_record(self, record: Dict) -> Dict:
        try:
            if 'metadata' in record and 'bounds' in record['metadata']:
                b = record['metadata']['bounds']
                return {
                    'sw': [float(b['overlayBRC'][0]), float(b['overlayTLC'][1])],
                    'ne': [float(b['overlayTLC'][0]), float(b['overlayBRC'][1])]
                }
        except: pass
        return {'sw': [-6.4, 106.6], 'ne': [-6.0, 107.1]}

    def extract_color_legends(self, record: Dict) -> Dict:
        if 'metadata' in record and 'legends' in record['metadata']:
            return record['metadata']['legends']
        return {'colors': [], 'levels': []}

    def close(self): self.client.close()


class RadarImageProcessor:
    def __init__(self, bounds: Dict, legends: Dict):
        self.bounds = bounds
        self.img_width = None
        self.img_height = None
        self._build_color_maps(legends)

    def _build_default_color_map(self):
        """Helper untuk inisialisasi default agar array selalu valid"""
        default_colors = [((0,0,0),0), ((100,100,255),10), ((0,200,200),20), ((0,255,0),30), ((255,255,0),40), ((255,128,0),50), ((255,0,0),60)]
        self.color_map_rgb = np.array([c[0] for c in default_colors], dtype=np.uint8)
        self.color_map_dbz = np.array([c[1] for c in default_colors], dtype=np.float32)
        self.dbz_levels = self.color_map_dbz.copy()
        self.dbz_colors = self.color_map_rgb.copy()

    def _build_color_maps(self, legends: Dict):
        # Inisialisasi default dulu untuk mencegah variable undefined
        self._build_default_color_map()

        if legends and 'colors' in legends and len(legends['colors']) > 0:
            try:
                colors = []
                levels = legends.get('levels', [])
                for idx, hex_col in enumerate(legends['colors']):
                    # Handle format hex yang mungkin bervariasi
                    clean_hex = hex_col.replace('#', '').strip()
                    if len(clean_hex) != 6: continue

                    c_int = int(clean_hex, 16)
                    r, g, b = (c_int >> 16) & 255, (c_int >> 8) & 255, c_int & 255
                    lvl = levels[idx] if idx < len(levels) else 0
                    colors.append(((r, g, b), lvl))

                if colors:
                    self.color_map_rgb = np.array([c[0] for c in colors], dtype=np.uint8)
                    self.color_map_dbz = np.array([c[1] for c in colors], dtype=np.float32)
                    self.dbz_levels = self.color_map_dbz.copy()
                    self.dbz_colors = self.color_map_rgb.copy()
            except Exception as e:
                logger.error(f"Error parsing legends, using default: {e}")

    def lat_lng_to_pixel(self, lat: float, lng: float) -> Tuple[int, int]:
        if self.img_width is None: return 0, 0
        sw, ne = self.bounds['sw'], self.bounds['ne']
        dx = abs(ne[1] - sw[1])
        dy = abs(ne[0] - sw[0])
        if dx == 0 or dy == 0: return 0, 0

        x = int(((lng - min(sw[1], ne[1])) / dx) * (self.img_width - 1))
        y = int(((max(sw[0], ne[0]) - lat) / dy) * (self.img_height - 1))
        return np.clip(x, 0, self.img_width-1), np.clip(y, 0, self.img_height-1)

    def convert_image_to_dbz_field(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr is None:
            raise ValueError("Cannot convert None image to dBZ")

        h, w = image_bgr.shape[:2]
        img_rgb = image_bgr[..., ::-1] # BGR to RGB

        # Reshape image to pixel list (N, 3)
        pixels = img_rgb.reshape(-1, 3).astype(np.int16)
        colors = self.color_map_rgb.astype(np.int16)

        # Ensure arrays are 2D before broadcasting
        if len(pixels.shape) != 2 or len(colors.shape) != 2:
            logger.error(f"Shape mismatch: pixels {pixels.shape}, colors {colors.shape}")
            return np.zeros((h, w), dtype=np.float32)

        # Vectorized Euclidean distance
        # pixels[:, None, :] -> (N_pixels, 1, 3)
        # colors[None, :, :] -> (1, N_colors, 3)
        diff = pixels[:, None, :] - colors[None, :, :]
        dists = np.sum(diff**2, axis=2)
        indices = np.argmin(dists, axis=1)

        dbz = self.color_map_dbz[indices].reshape(h, w)
        return dbz

    def convert_dbz_field_to_image(self, dbz_field: np.ndarray) -> np.ndarray:
        h, w = dbz_field.shape
        indices = np.abs(self.dbz_levels[None, None, :] - dbz_field[:, :, None]).argmin(axis=2)
        return self.dbz_colors[indices]


class OpticalFlowPredictor:
    def __init__(self, method: str, max_history: int):
        self.image_history = []
        self.timestamp_history = []
        self.avg_frame_interval = 8.0
        try:
            self.flow_alg = cv2.optflow.createOptFlow_DualTVL1() if method == "DualTVL1" else None
        except: self.flow_alg = None

    def add_frame(self, gray: np.ndarray, ts: datetime):
        self.image_history.append(gray)
        self.timestamp_history.append(ts)
        if len(self.image_history) > 12:
            self.image_history.pop(0)
            self.timestamp_history.pop(0)

        if len(self.timestamp_history) > 1:
            diffs = [(self.timestamp_history[i+1] - self.timestamp_history[i]).total_seconds()/60
                     for i in range(len(self.timestamp_history)-1)]
            if diffs:
                self.avg_frame_interval = sum(diffs)/len(diffs)

    def compute_ensemble_flow(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if len(self.image_history) < 2: return None

        prev, curr = self.image_history[-2], self.image_history[-1]

        if self.flow_alg:
            try:
                flow = self.flow_alg.calc(prev, curr, None)
            except Exception as e:
                logger.warning(f"DualTVL1 failed: {e}, falling back to Farneback")
                flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        else:
            flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)

        mag = np.sqrt(flow[...,0]**2 + flow[...,1]**2)
        confidence = np.clip(1.0 - (mag/20.0), 0, 1)
        return flow, confidence

    def advect_frame_one_step(self, dbz: np.ndarray, flow: np.ndarray, step_min: int, interval: float) -> np.ndarray:
        h, w = dbz.shape
        scale = step_min / (interval if interval > 0 else 10)
        flow_scaled = flow * scale

        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (grid_x - flow_scaled[..., 0]).astype(np.float32)
        map_y = (grid_y - flow_scaled[..., 1]).astype(np.float32)

        pred = cv2.remap(dbz, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return pred * INTENSITY_DECAY_PER_STEP

    def create_annotated_image(self, img_bgr: np.ndarray, locations: List[Dict], title: str) -> np.ndarray:
        vis = img_bgr.copy()
        cv2.putText(vis, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        for loc in locations:
            x, y = loc['pixel_x'], loc['pixel_y']
            rate = loc['rain_rate']
            color = (0,0,255) if rate>10 else ((0,165,255) if rate>2 else (255,255,0))
            if rate > 0:
                cv2.circle(vis, (x,y), 5, color, -1)
                cv2.circle(vis, (x,y), 7, (255,255,255), 1)
        return vis


class ImprovedRainfallPredictor:
    def __init__(self, mongodb_uri: str, db_name: str, collection_name: str):
        self.mongo_source = MongoDBRadarSource(mongodb_uri, db_name, collection_name)

    def analyze_location(self, dbz_field, lat, lng, processor):
        x, y = processor.lat_lng_to_pixel(lat, lng)
        h, w = dbz_field.shape
        y_min, y_max = max(0, y-1), min(h, y+2)
        x_min, x_max = max(0, x-1), min(w, x+2)

        area = dbz_field[y_min:y_max, x_min:x_max]
        avg_dbz = np.mean(area) if area.size > 0 else 0
        rate = dbz_to_rain_rate(avg_dbz)

        return {
            'dbz': float(avg_dbz),
            'rain_rate': float(rate),
            'intensity': get_rain_intensity(rate),
            'pixel_x': int(x), 'pixel_y': int(y),
            'confidence': 1.0
        }

    def predict_rainfall(self, num_frames: int = DEFAULT_NUM_FRAMES, save_visualizations: bool = True) -> Dict:
        logger.info(f"Starting Prediction with {num_frames} frames...")

        # 1. Fetch Records
        records = self.mongo_source.get_latest_records(num_frames, FRAME_TIME_WINDOW_HOURS)
        if not records: raise ValueError("No records")
        latest_record = records[-1]

        # 2. Metadata
        bounds = self.mongo_source.extract_bounds_from_record(latest_record)
        legends = self.mongo_source.extract_color_legends(latest_record)
        processor = RadarImageProcessor(bounds, legends)

        locations = [{'name': m['name'], 'lat': m['lat'], 'lng': m['lng']} for m in latest_record.get('markers', [])]

        # 3. Process Images & Optical Flow
        flow_pred = OpticalFlowPredictor(OPTICAL_FLOW_METHOD, len(records))
        latest_img = None
        latest_ts = None

        valid_frames = 0
        for rec in records:
            img_b64 = rec.get('radarImage', '')
            img = self.mongo_source.decode_radar_image(img_b64)

            # Hanya proses jika gambar VALID
            if img is not None:
                ts = parse_radar_time(rec['metadata']['radarTime']) or datetime.now()
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                flow_pred.add_frame(gray, ts)
                latest_img = img  # Update latest_img hanya jika valid
                latest_ts = ts
                valid_frames += 1

        logger.info(f"Processed {valid_frames} valid frames.")

        # 4. Validasi Akhir: Apakah ada gambar yang berhasil diload?
        if latest_img is None:
            raise ValueError("Failed to decode ANY radar images. Check database data quality.")

        # Set dimensi processor berdasarkan gambar terakhir yang valid
        processor.img_height, processor.img_width = latest_img.shape[:2]

        # Konversi gambar terakhir ke dBZ (Pastikan latest_img bukan None)
        latest_dbz = processor.convert_image_to_dbz_field(latest_img)

        # 5. Result Init
        results = {
            'timestamp': latest_ts.strftime('%Y-%m-%d %H:%M'),
            'bounds': bounds,
            'current': [],
            'predictions': {},
            'statistics': {}
        }

        # 6. Current Analysis
        for loc in locations:
            res = self.analyze_location(latest_dbz, loc['lat'], loc['lng'], processor)
            results['current'].append({**loc, **res})

        if save_visualizations:
            curr_vis = flow_pred.create_annotated_image(latest_img, results['current'], "Current")
            cv2.imwrite("current_annotated.png", curr_vis)

        # 7. Prediction Loop
        flow, _ = flow_pred.compute_ensemble_flow()
        if flow is not None:
            if save_visualizations:
                cv2.imwrite("optical_flow_vectors.png", latest_img)
                cv2.imwrite("flow_confidence_map.png", latest_img)

            curr_dbz = latest_dbz.copy()
            curr_flow = flow.copy()

            for minutes in PREDICTION_MINUTES:
                pred_dbz = flow_pred.advect_frame_one_step(curr_dbz, curr_flow, PREDICTION_STEP_MINUTES, flow_pred.avg_frame_interval)
                curr_dbz = pred_dbz
                curr_flow = curr_flow * MOTION_DAMPING_PER_STEP

                preds = []
                for loc in locations:
                    res = self.analyze_location(pred_dbz, loc['lat'], loc['lng'], processor)
                    preds.append({**loc, **res})

                results['predictions'][minutes] = preds

                rates = [p['rain_rate'] for p in preds]
                results['statistics'][f'prediction_{minutes}min'] = {
                    'with_rain': sum(1 for r in rates if r > 0),
                    'max_rain_rate': float(max(rates)) if rates else 0,
                    'avg_rain_rate': float(np.mean(rates)) if rates else 0
                }

                if save_visualizations:
                    pred_img = processor.convert_dbz_field_to_image(pred_dbz)
                    pred_vis = flow_pred.create_annotated_image(pred_img, preds, f"Pred +{minutes}m")
                    cv2.imwrite(f"predicted_annotated_{minutes}min.png", pred_vis)

        return results

    def close(self):
        self.mongo_source.close()
