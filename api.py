"""
FastAPI Backend
OPTIMIZED: NumPy JSON Scrubbing + AUTO SCHEDULER (Every 2 Hours)
"""

import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import json
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pymongo import MongoClient, DESCENDING
from bson import json_util
from dotenv import load_dotenv

# LIBRARY BARU UNTUK JADWAL OTOMATIS
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger
import asyncio

# Import Logic Utama
from main import (
    ImprovedRainfallPredictor, MONGODB_URI, DB_NAME, COLLECTION_NAME,
    PREDICTION_COLLECTION_NAME, DEFAULT_NUM_FRAMES
)

load_dotenv()

# ===== SETUP LOGGING =====
if not os.path.exists('logs'):
    os.makedirs('logs')

file_handler = RotatingFileHandler("logs/app.log", maxBytes=5*1024*1024, backupCount=3, encoding='utf-8')
stream_handler = logging.StreamHandler(sys.stdout)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[file_handler, stream_handler]
)
logger = logging.getLogger("api")

app = FastAPI(title="Rainfall Prediction API", version="4.9.0")

# CORS
origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:4000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

prediction_cache = {"data": None, "is_processing": False}

class PredictionRequest(BaseModel):
    num_frames: Optional[int] = DEFAULT_NUM_FRAMES
    save_visualizations: Optional[bool] = True

# ... [CLASS NumpyEncoder SAMA SEPERTI SEBELUMNYA] ...
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, (datetime,)): return obj.isoformat()
        return super(NumpyEncoder, self).default(obj)

def sanitize_for_mongodb(data: Any) -> Any:
    try:
        json_str = json.dumps(data, cls=NumpyEncoder)
        return json.loads(json_str)
    except Exception as e:
        logger.error(f"Sanitization failed: {e}")
        return data

def parse_json(data):
    return json.loads(json_util.dumps(data))

# ... [FUNGSI run_prediction_task SAMA SEPERTI SEBELUMNYA] ...
async def run_prediction_task(request: PredictionRequest, task_id: str):
    global prediction_cache
    prediction_cache["is_processing"] = True
    logger.info(f"[Task {task_id}] STARTED Prediction Task (Auto/Manual)")

    predictor = None
    try:
        predictor = ImprovedRainfallPredictor(MONGODB_URI, DB_NAME, COLLECTION_NAME)
        raw_results = predictor.predict_rainfall(request.num_frames, request.save_visualizations)

        logger.info(f"[Task {task_id}] Scrubbing NumPy data...")
        clean_results = sanitize_for_mongodb(raw_results)

        client = MongoClient(MONGODB_URI)
        db = client[DB_NAME]

        doc = clean_results.copy()
        doc['createdAt'] = datetime.now()
        doc['task_id'] = task_id

        logger.info(f"[Task {task_id}] Inserting to MongoDB...")
        db[PREDICTION_COLLECTION_NAME].insert_one(doc)
        client.close()

        logger.info(f"[Task {task_id}] SUCCESS - Results saved to MongoDB")
        prediction_cache["data"] = clean_results

    except Exception as e:
        logger.error(f"[Task {task_id}] FAILED: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
    finally:
        prediction_cache["is_processing"] = False
        if predictor: predictor.close()
        logger.info(f"[Task {task_id}] FINISHED")

# ===== SCHEDULER LOGIC =====

def check_and_run_auto_prediction():
    """
    Fungsi ini akan dipanggil setiap 5 menit oleh Scheduler.
    Dia mengecek kapan terakhir kali prediksi dibuat.
    Jika > 2 jam, dia akan menjalankan prediksi baru.
    """
    global prediction_cache

    # Jangan jalankan jika sedang proses manual
    if prediction_cache["is_processing"]:
        return

    try:
        client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=3000)
        db = client[DB_NAME]

        # Cek prediksi terakhir di DB
        last_pred = db[PREDICTION_COLLECTION_NAME].find_one({}, sort=[('createdAt', DESCENDING)])

        should_run = False
        if not last_pred:
            should_run = True # Belum ada data sama sekali
            logger.info("No previous prediction found. Running initial prediction.")
        else:
            last_run_time = last_pred.get('createdAt')
            if last_run_time:
                # Hitung selisih waktu
                diff = datetime.now() - last_run_time
                # Jika lebih dari 2 jam (7200 detik)
                if diff.total_seconds() > 2 * 3600:
                    should_run = True
                    logger.info(f"Last prediction was {diff.total_seconds()/3600:.1f} hours ago. Triggering update.")
            else:
                should_run = True

        if should_run:
            # Kita butuh cara menjalankan async function dari sync scheduler
            # Cara termudah: Panggil endpoint sendiri atau jalankan logic di thread baru
            # Tapi karena kita punya akses langsung ke fungsi, kita bisa wrap di asyncio

            task_id = f"AUTO_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            req = PredictionRequest(num_frames=DEFAULT_NUM_FRAMES, save_visualizations=True)

            # Jalankan async task di event loop yang ada
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            if loop.is_running():
                # Jika loop sedang jalan (biasanya iya di FastAPI), create task
                loop.create_task(run_prediction_task(req, task_id))
            else:
                loop.run_until_complete(run_prediction_task(req, task_id))

    except Exception as e:
        logger.error(f"Auto Scheduler Error: {e}")
    finally:
        if 'client' in locals(): client.close()

# Jalankan Scheduler saat startup
@app.on_event("startup")
def start_scheduler():
    scheduler = BackgroundScheduler()
    # Cek setiap 5 menit apakah sudah waktunya update
    # Kenapa 5 menit? Agar tidak terlalu membebani CPU cek terus menerus
    scheduler.add_job(check_and_run_auto_prediction, IntervalTrigger(minutes=5))
    scheduler.start()
    logger.info("⏰ Auto-Prediction Scheduler Started (Checks every 5 mins)")

# ... [API ENDPOINTS LAIN TETAP SAMA] ...
@app.post("/api/predict")
async def trigger_prediction(bg_tasks: BackgroundTasks, req: PredictionRequest = PredictionRequest()):
    if prediction_cache["is_processing"]:
        raise HTTPException(429, "Prediction already in progress")

    task_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info(f"Triggering Task ID: {task_id}")
    bg_tasks.add_task(run_prediction_task, req, task_id)
    return {"status": "started", "task_id": task_id}

@app.get("/api/results/latest")
async def get_latest():
    global prediction_cache
    if prediction_cache["data"]:
        return parse_json(prediction_cache["data"])

    client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=3000)
    try:
        db = client[DB_NAME]
        doc = db[PREDICTION_COLLECTION_NAME].find_one({}, sort=[('createdAt', DESCENDING)])
        if not doc: raise HTTPException(404, "No prediction data found")

        prediction_cache["data"] = parse_json(doc)
        return prediction_cache["data"]
    except Exception as e:
        logger.error(f"DB Error: {str(e)}")
        raise HTTPException(500, str(e))
    finally:
        client.close()

@app.get("/api/images/current")
async def get_current_image():
    path = Path("current_annotated.png")
    if path.exists(): return FileResponse(str(path), headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
    raise HTTPException(404, "Current image not found")

@app.get("/api/images/prediction/{minutes}")
async def get_prediction_image(minutes: int):
    filename = f"predicted_annotated_{minutes}min.png"
    path = Path(filename)
    if path.exists(): return FileResponse(str(path), headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
    raise HTTPException(404, f"Image {filename} not found")

@app.get("/api/images/flow")
async def get_flow_image():
    path = Path("optical_flow_vectors.png")
    if path.exists(): return FileResponse(str(path), headers={"Cache-Control": "no-cache"})
    raise HTTPException(404)

@app.get("/api/images/confidence")
async def get_confidence_image():
    path = Path("flow_confidence_map.png")
    if path.exists(): return FileResponse(str(path), headers={"Cache-Control": "no-cache"})
    raise HTTPException(404)

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting API Server...")
    uvicorn.run("api:app", host="0.0.0.0", port=8002, reload=True)
