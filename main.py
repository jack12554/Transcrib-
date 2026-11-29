"""
Whisper test server (faster-whisper, CPU, int8) for Altare.

Start:  python main.py          (listens on 0.0.0.0:$PORT, falls back to $SERVER_PORT, then 8000)
Page:   GET  /                  -> test.html (same origin, so no CORS trouble)
API:    GET  /health            -> alive + RAM info (no key needed, use as Altare health-check path)
        POST /transcribe        -> multipart: file, model, language, word_timestamps, vad, beam  -> {"id": ...}
        GET  /jobs/{id}         -> status / live progress / result with timings
        DELETE /jobs/{id}       -> cancel

Why jobs (not one long request)? On a 1-core CPU a big model can take minutes, and proxies cut long requests.
So the upload returns at once and the page polls the job.

Env (all optional):
  WHISPER_API_KEY    if set, every call except /health and / needs header  x-api-key: <key>
  WHISPER_MODEL      default model (default large-v3-turbo)
  ALLOWED_MODELS     comma list the page may pick
  WHISPER_THREADS    CPU threads for ctranslate2 (default 2)
  MAX_UPLOAD_MB      upload limit (default 30)
  WHISPER_CACHE      where models are downloaded (default ./model_cache)
  ALLOWED_ORIGINS    CORS, comma list or * (default *)
"""
import gc
import hmac
import os
import queue
import re
import resource
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

HERE = Path(__file__).resolve().parent
API_KEY = os.getenv("WHISPER_API_KEY", "").strip()
DEFAULT_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo").strip()
ALLOWED_MODELS = [m.strip() for m in os.getenv("ALLOWED_MODELS", "tiny,base,small,medium,large-v3-turbo,large-v3").split(",") if m.strip()]
THREADS = max(1, int(os.getenv("WHISPER_THREADS", "2")))
MAX_MB = max(1, int(os.getenv("MAX_UPLOAD_MB", "30")))
CACHE_DIR = os.getenv("WHISPER_CACHE", str(HERE / "model_cache"))
PORT = int(os.getenv("PORT") or os.getenv("SERVER_PORT") or "8000")
ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

# Roman-script Hindi sample: nudges Whisper to write Hinglish in Latin letters instead of Devanagari.
HINGLISH_PROMPT = "Aaj hum AI tools ke baare mein baat karenge. Yeh bahut kaam ka hai, chaliye shuru karte hain."

@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=worker_loop, daemon=True, name="whisper-worker").start()
    yield


app = FastAPI(title="Whisper test server", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"])

JOBS: dict = {}
JOB_ORDER: list = []
QUEUE: "queue.Queue[dict]" = queue.Queue(maxsize=5)
STATE = {"model": None, "name": None}  # touched by the worker thread only
STARTED = time.time()


# ---------------------------------------------------------------- helpers
def check_key(x_api_key: Optional[str]) -> None:
    if API_KEY and not hmac.compare_digest((x_api_key or "").encode(), API_KEY.encode()):
        raise HTTPException(401, "API key galat ya missing hai")


def mem_info() -> dict:
    out: dict = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    out["rss_mb"] = int(line.split()[1]) // 1024
    except Exception:
        pass
    for key, path in (("limit_mb", "/sys/fs/cgroup/memory.max"), ("used_mb", "/sys/fs/cgroup/memory.current")):
        try:
            with open(path) as f:
                v = f.read().strip()
            if v != "max":
                out[key] = int(v) // (1024 * 1024)
        except Exception:
            pass
    return out


def peak_rss_mb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) // 1024  # Linux: KB


def truthy(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def public_job(job: dict) -> dict:
    return {k: v for k, v in job.items() if k not in ("path", "cancel", "opts")}


async def save_upload(file: UploadFile) -> str:
    suffix = re.sub(r"[^A-Za-z0-9.]", "", Path(file.filename or "").suffix)[:8] or ".bin"
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="up_")
    limit = MAX_MB * 1024 * 1024
    size = 0
    try:
        with os.fdopen(fd, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File {MAX_MB} MB se badi hai")
                f.write(chunk)
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    if size == 0:
        os.unlink(path)
        raise HTTPException(400, "File khali hai")
    return path


# ---------------------------------------------------------------- model + worker
def load_model(name: str):
    """Keep ONE model in RAM. Switching drops the old one first so RAM is not doubled."""
    if STATE["model"] is not None and STATE["name"] == name:
        return STATE["model"], 0.0
    t0 = time.time()
    STATE["model"], STATE["name"] = None, None
    gc.collect()
    from faster_whisper import WhisperModel  # imported late so the server boots (and passes health-check) fast

    STATE["model"] = WhisperModel(
        name, device="cpu", compute_type="int8", cpu_threads=THREADS, num_workers=1, download_root=CACHE_DIR
    )
    STATE["name"] = name
    return STATE["model"], time.time() - t0


def run_job(job: dict) -> None:
    o = job["opts"]
    job["status"] = "loading_model"
    model, load_s = load_model(o["model"])
    if job.get("cancel"):
        job["status"] = "cancelled"
        return
    job["status"] = "transcribing"
    lang = o["language"]
    prompt = None
    if lang == "hinglish":
        lang, prompt = "hi", HINGLISH_PROMPT
    elif lang == "auto":
        lang = None

    t0 = time.time()
    segments, info = model.transcribe(
        job["path"],
        language=lang,
        task="transcribe",
        beam_size=o["beam"],
        vad_filter=o["vad"],
        word_timestamps=o["words"],
        initial_prompt=prompt,
        condition_on_previous_text=False,
    )
    duration = float(info.duration or 0)
    job["audio_seconds"] = round(duration, 2)
    job["detected_language"] = info.language

    words, segs, text_parts = [], [], []
    for seg in segments:
        if job.get("cancel"):
            job["status"] = "cancelled"
            return
        segs.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()})
        text_parts.append(seg.text.strip())
        for w in seg.words or []:
            words.append({"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)})
        if duration > 0:
            job["progress"] = round(min(1.0, seg.end / duration), 3)
    took = time.time() - t0

    job["progress"] = 1.0
    job["result"] = {
        "text": " ".join(text_parts).strip(),
        "words": words,
        "segments": segs,
        "language": info.language,
    }
    job["timings"] = {
        "audio_seconds": round(duration, 2),
        "transcribe_seconds": round(took, 2),
        "model_load_seconds": round(load_s, 2),
        "speed_x": round(duration / took, 2) if took > 0 else None,  # >1 = faster than real time
        "peak_rss_mb": peak_rss_mb(),
    }
    job["status"] = "done"


def worker_loop() -> None:
    while True:
        job = QUEUE.get()
        try:
            if job.get("cancel"):
                job["status"] = "cancelled"
            else:
                run_job(job)
        except Exception as e:  # noqa: BLE001 - report every failure to the page
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"[:400]
        finally:
            job["finished_at"] = time.time()
            try:
                os.unlink(job["path"])
            except OSError:
                pass
            QUEUE.task_done()


# ---------------------------------------------------------------- routes
@app.get("/health")
def health():
    return {
        "ok": True,
        "uptime_s": int(time.time() - STARTED),
        "model_loaded": STATE["name"],
        "default_model": DEFAULT_MODEL,
        "models": ALLOWED_MODELS,
        "threads": THREADS,
        "max_upload_mb": MAX_MB,
        "auth": bool(API_KEY),
        "queue": QUEUE.qsize(),
        "mem": mem_info(),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    page = HERE / "test.html"
    if page.exists():
        return HTMLResponse(page.read_text(encoding="utf-8"))
    return HTMLResponse("<h3>Whisper server chal raha hai. test.html file nahi mili.</h3>")


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(""),
    language: str = Form("hinglish"),
    word_timestamps: str = Form("true"),
    vad: str = Form("true"),
    beam: str = Form("1"),
    x_api_key: Optional[str] = Header(None),
):
    check_key(x_api_key)
    model = model or DEFAULT_MODEL
    if model not in ALLOWED_MODELS:
        raise HTTPException(400, f"Model '{model}' allowed nahi. Options: {', '.join(ALLOWED_MODELS)}")
    if language not in ("hinglish", "hi", "en", "auto"):
        raise HTTPException(400, "language: hinglish, hi, en ya auto")
    try:
        beam_n = max(1, min(5, int(beam)))
    except ValueError:
        beam_n = 1
    if QUEUE.full():
        raise HTTPException(503, "Server busy hai, thodi der baad try karo")

    path = await save_upload(file)
    job = {
        "id": uuid.uuid4().hex[:12],
        "status": "queued",
        "progress": 0.0,
        "created_at": time.time(),
        "model": model,
        "path": path,
        "opts": {"model": model, "language": language, "words": truthy(word_timestamps), "vad": truthy(vad), "beam": beam_n},
    }
    JOBS[job["id"]] = job
    JOB_ORDER.append(job["id"])
    while len(JOB_ORDER) > 20:  # keep memory small
        JOBS.pop(JOB_ORDER.pop(0), None)
    try:
        QUEUE.put_nowait(job)
    except queue.Full:
        os.unlink(path)
        JOBS.pop(job["id"], None)
        raise HTTPException(503, "Server busy hai, thodi der baad try karo")
    return {"id": job["id"], "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str, x_api_key: Optional[str] = Header(None)):
    check_key(x_api_key)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job nahi mila (server restart hua ho sakta hai)")
    return JSONResponse(public_job(job))


@app.delete("/jobs/{job_id}")
def cancel_job(job_id: str, x_api_key: Optional[str] = Header(None)):
    check_key(x_api_key)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job nahi mila")
    job["cancel"] = True
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
