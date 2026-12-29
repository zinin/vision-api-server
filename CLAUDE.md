# Vision API Server

YOLO-based object detection API with FastAPI. Supports NVIDIA CUDA, AMD ROCm, and CPU backends.

## Quick Start

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Docker:
```bash
cd docker && ./docker-up-nvidia.sh   # NVIDIA GPU
cd docker && ./docker-up-amd.sh      # AMD GPU
cd docker && ./docker-up-cpu.sh      # CPU only
```

## Architecture

| Path | Purpose |
|------|---------|
| `app/main.py` | FastAPI app, endpoints, lifespan |
| `app/model_manager.py` | YOLO model lifecycle, two-tier caching |
| `app/video_utils.py` | FFmpeg two-pass frame extraction: motion scan, selected-frame fetch |
| `app/frame_selection.py` | Motion metric (`blob`) and the frame selection rule (grid + motion peaks) |
| `app/inference_utils.py` | Async inference with ThreadPoolExecutor |
| `app/image_utils.py` | Image validation, decoding |
| `app/visualization.py` | DetectionVisualizer, bbox rendering |
| `app/config.py` | Pydantic settings, env vars |
| `app/models.py` | Request/response Pydantic models |
| `app/dependencies.py` | FastAPI dependency injection |
| `app/hw_accel.py` | Hardware acceleration detection (NVIDIA/AMD/CPU) |
| `app/ffmpeg_pipe.py` | FFmpeg pipe-based video decoder/encoder (bgr24 or yuv420p frames) |
| `app/frame_threads.py` | Reader/writer threads that overlap ffmpeg pipe I/O with inference and drawing |
| `app/job_manager.py` | Video annotation job lifecycle, async queue, TTL cleanup |
| `app/video_annotator.py` | YOLO detection + hold mode video annotation pipeline |
| `app/batch_inference.py` | Video pass 1: LetterBox-exact pre-resize, batched predict, FP16/batch mode per device |
| `app/detection_stabilizer.py` | Detection track stabilizer, IoU matching, class voting |
| `app/supervisor.py` | Process watchdog: runs uvicorn as a child, restarts the container when `/health` hangs |

## Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/detect` | POST | Image detection (JSON) |
| `/detect/video` | POST | Video detection on motion-selected frames |
| `/detect/visualize` | POST | Image with drawn bboxes |
| `/extract/frames` | POST | Extract motion-selected frames as base64 |
| `/detect/video/visualize` | POST | Submit video for annotation (async, returns job_id) |
| `/jobs/{job_id}` | GET | Job status and progress |
| `/jobs/{job_id}/download` | GET | Download annotated video |
| `/jobs/{job_id}/cancel` | POST | Cancel queued or running job |
| `/models` | GET | List loaded/cached models |
| `/health` | GET | Health check |

## Configuration

`.env` file or environment variables:
```
YOLO_MODELS='{"yolo26s.pt":"cuda:0"}'  # JSON: model->device
YOLO_DEVICE=cuda                        # Default device for dynamic loads
YOLO_MODEL_TTL=900                      # Cache TTL seconds (min 60)
MODELS_DIR=/models                      # Model files directory (Docker volume)
MAX_FILE_SIZE=10485760                  # Max image size (default 10MB)
MAX_EXECUTOR_WORKERS=4                  # ThreadPool workers
INFERENCE_TIMEOUT=30.0                  # Timeout seconds
VIDEO_EXTRACT_TIMEOUT=300.0             # Wall-clock deadline for both ffmpeg passes of one video request
LOG_LEVEL=INFO                          # Logging level (DEBUG, INFO, WARNING, ERROR)
VIDEO_JOB_TTL=3600                      # Completed job TTL seconds
VIDEO_JOBS_DIR=/tmp/vision_jobs         # Job files directory
MAX_QUEUED_JOBS=10                      # Queue limit
DEFAULT_DETECT_EVERY=5                  # YOLO every N frames
VIDEO_CODEC=auto                        # auto (match source) | h264 | h265 | av1
                                        # To force previous behavior: VIDEO_CODEC=h264
VIDEO_CRF=18                            # Quality: 0=lossless, 18=near-lossless, 23=default
VIDEO_HW_ACCEL=auto                     # auto | nvidia | amd | cpu
VAAPI_DEVICE=/dev/dri/renderD128        # VAAPI render device path
VIDEO_FP16=auto                         # auto | true | false: FP16 YOLO in video annotation
VIDEO_BATCH_SIZE=auto                   # auto | 1-64 frames per YOLO call in video annotation
                                        # auto = FP16 + batch 8 on NVIDIA, FP32 + batch 1 on AMD/CPU
STABILIZER_CONF_FACTOR=0.4      # YOLO conf multiplier for stabilizer (0-1]
STABILIZER_IOU_THRESHOLD=0.3    # IoU threshold for track matching (0-1]
STABILIZER_MIN_VOTE_CONF=0.3    # Min conf for class voting [0-1]
STABILIZER_GRACE_CENTER=2.0     # Grace period seconds, object in center
STABILIZER_GRACE_EDGE=0.5       # Grace period seconds, object at edge
STABILIZER_CENTER_ZONE=0.6      # Frame fraction considered "center" (0-1]
STABILIZER_MAX_STALENESS=5.0    # Max seconds before track becomes stale
WATCHDOG_ENABLED=true           # false = run uvicorn without the watchdog (emergency lever)
WATCHDOG_HEALTH_URL=http://127.0.0.1:8000/health
WATCHDOG_INTERVAL=30            # seconds between /health probes
WATCHDOG_TIMEOUT=10             # probe HTTP timeout
WATCHDOG_FAILURES=3             # consecutive failures -> SIGKILL uvicorn, exit 3, Docker restarts
WATCHDOG_STARTUP_TIMEOUT=600    # wait for the first healthy answer (cold MIOpen compile)
WATCHDOG_MIN_UPTIME=600         # a hang before this uptime counts as flapping
WATCHDOG_FLAP_COOLDOWN=900      # delay before restarting a flapping container; 0 = off
WATCHDOG_STOP_GRACE=8           # seconds after SIGTERM before SIGKILL; keep below the compose
                                # stop_grace_period (10 s). The wait confirming the SIGKILL is >= 1 s
WATCHDOG_MAIL_TO=               # non-empty enables e-mail on every watchdog restart
WATCHDOG_MAIL_FROM=vision-api@<hostname>
WATCHDOG_SMTP_HOST=             # required for mail; port 587 + STARTTLS by default
WATCHDOG_SMTP_PORT=587
WATCHDOG_SMTP_USER=             # login only when set
WATCHDOG_SMTP_PASSWORD=
WATCHDOG_SMTP_STARTTLS=true
HSA_USE_SVM=0                   # AMD, set by docker-compose-amd.yml with the next two: the host memory
HSA_USERPTR_FOR_PAGED_MEM=0     # shared with the GPU comes from driver buffers the kernel cannot move.
GPU_PINNED_MIN_XFER_SIZE=1024   # Otherwise page migration hangs a Radeon 780M (.claude/rules/docker.md)
# MIOPEN_FIND_MODE=FAST         # AMD emergency lever: fewer MIOpen kernel compiles (the ROCm
                                # fd-leak trigger) at inference-perf cost (generic fallback
                                # kernels). NOT read from .env — enable by uncommenting the line
                                # in docker-compose-amd.yml. Keep off unless the fd-leak rate
                                # does not drop after the cache-volume fix.
```

## Testing

Tests must run inside a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests/ -v
```

Tests cover config, Pydantic models, JobManager, VideoAnnotator (mocked YOLO/FFmpeg), the process watchdog (`tests/test_supervisor.py`, fake child + fake clock, two real-subprocess smoke tests) and deployment invariants of the compose files and Dockerfiles (`tests/test_compose.py`), motion frame selection (`tests/test_frame_selection.py`: the rule and the metric on arrays; `tests/test_video_extraction_integration.py`: both ffmpeg passes and both video endpoints on lavfi clips), and the annotation pipeline pieces (`tests/test_frame_threads.py`, `tests/test_batch_inference.py` incl. a byte-exact check against Ultralytics' LetterBox, `tests/test_model_manager.py`; `tests/test_video_annotation_integration.py`: `annotate()` with real ffmpeg on lavfi clips), and concurrent requests on one model instance (`tests/test_inference_concurrency.py`).

## Key Patterns

**Async Inference**: YOLO runs in ThreadPoolExecutor via `run_in_executor()`. Calls on one model instance take turns (`ModelEntry.predict_lock`, taken in the worker thread by `run_inference`): Ultralytics before 8.4.209 writes a call's arguments to the reused predictor before it takes its own lock, so concurrent requests ran with each other's `conf`/`imgsz`/`max_det`. `requirements.txt` still allows those versions, and the lock does not rely on library internals. Every `predict()` passes `iou=NMS_IOU` (0.7, `app/config.py`): Ultralytics 8.4.208 lowered the predict default to 0.5, which changes which overlapping boxes survive.

**Two-Tier Caching**: Preloaded (never evicted) + cached (TTL-based eviction).

**Motion Frames**: Two ffmpeg passes. Pass 1 streams gray 640 px frames through a pipe and computes `blob`, the area of the largest changed region between neighbouring frames; pass 2 decodes again and reads out the selected frames with `select`, which drops the other frames after decoding. Selection: frame 0, a grid every `max_gap` (4 s, or `min_interval` when that is larger) thinned to `max_frames − 1` so one slot always stays free, then the strongest motion peaks above `motion_threshold` (0.001) at least `min_interval` (1 s) apart, capped at `max_frames` (6); the held-back frame returns to the grid when no peak can use it. A segment whose median `blob` exceeds 0.02 (rain, snow in IR) gets the grid only. Real pts from `showinfo`; `video_duration` from ffprobe. Tests use lavfi-generated clips, no binary fixtures.

**Video Annotation**: Async job API — YOLO every Nth frame + hold mode (reuse detections) for intermediate frames. Single worker, in-memory job state (requires `workers=1`). The worker gets its own model instance (`ModelManager.get_video_model`): an Ultralytics model predicts through one cached predictor that holds a copy of the weights and the latest call's arguments, so on a shared instance `/detect` and a video job would rebuild it (deep copy, fuse, warm-up) whenever `quantize` alternates between their calls, and each call would replace the `conf`/`imgsz` that the other thread's run reads. Pass 1 decodes BGR on a `ThreadedFrameReader` thread that shrinks detection frames to the inference size exactly like Ultralytics' LetterBox (cv2 INTER_LINEAR; ffmpeg's scalers change detections), and the main thread runs YOLO in batches (`BatchDetector`: `VIDEO_BATCH_SIZE`, `VIDEO_FP16`, the batch halves on GPU out-of-memory). Pass 2 keeps frames in yuv420p from decoder to encoder, draws boxes on the Y/U/V planes (BT.601, the matrix the old BGR→yuv420p conversion used) and writes on a `ThreadedFrameWriter` thread. Both decoders and the encoder share one constant frame grid, the rate from `_parse_fps` (avg_frame_rate): left alone, ffmpeg resamples a pipe decode to r_frame_rate, which camera timestamp jitter can push to several times the real rate (every frame repeated, a slow-motion result cut by `-shortest`). Measured on a frigate-analyzer request (yolo26x@1024, 2560×1920 HEVC full range, 1606 frames): RTX 3090 76.8 s → 37.3 s in the production container; pass 2 runs about 2 s above the NVENC ceiling on full-range sources, where swscale converts the range on the CPU. Radeon 680M in `auto` gains 3 % (inference-bound), a 6-vCPU CPU 1.21×.

**Detection Stabilizer**: Two-pass decode pipeline. Pass 1 decodes video + collects YOLO detections with lowered conf (no disk cache). DetectionStabilizer links detections into tracks via IoU, votes on stable class, fills gaps bidirectionally with position-aware grace periods. Pass 2 decodes video again + renders stabilized boxes. Class filtering applied after stabilization.

**NVENC CPU fallback**: Pass 2 automatically retries on the CPU encoder (`libx265`/`libx264`/`libsvtav1`, CRF mode — source bitrate is dropped because CPU single-pass at 50–100 Mbps adds no visual gain) when `hevc_nvenc`/`h264_nvenc`/`av1_nvenc` fails to initialise. Classifier is encoder-side only: NVDEC / CUDA decode OOM will still surface as a hard failure. Pass 1 and stabilization are not re-run (the `stabilized` dict is reused). Every job tries NVENC first; no sticky disable. Operator note: the retry doubles Pass 2 wall-clock (one failed decode + one full CPU decode+encode), and CPU encoding runs ≈3–10× slower than NVENC — expect noticeable latency on affected jobs.

**Process Watchdog**: `app/supervisor.py` is the container command; uvicorn is its child in its own process group, tini is PID 1 (`init: true`). The supervisor polls `/health` (30 s interval, 10 s timeout); 3 consecutive failures — or no healthy answer within 600 s of start — SIGKILL the process group and exit with code 3, and `restart: unless-stopped` recreates the container. Why a process and not a thread: the 2026-08-30 incident was a ROCm busy-spin holding the GIL, so nothing inside the uvicorn process could run for 2.5 days. Why uvicorn must not be PID 1: the kernel ignores SIGKILL sent to PID 1 from inside its own PID namespace. Anti-flapping is stateless: a hang less than 600 s after start waits 900 s (still probing, a healthy answer cancels) before killing. Standard library only, no application imports. `WATCHDOG_ENABLED=false` exec's uvicorn directly.

## Limits

- Images: 10 MB default, 100 MB max configurable
- Videos: 500 MB
- Formats: jpg, jpeg, png, webp, bmp | mp4, avi, mov, mkv, webm, wmv, flv

## Port Mapping

Container: 8000 → Host: 3001

## Modular Docs

See `.claude/rules/` for detailed documentation:
- `api.md` — Endpoints, parameters, examples
- `docker.md` — Docker deployment, scripts

## Jira

Project tracker: https://jira.zinin.ru/ (project key: **VAS**)
Available via `atlctl` (profile `personal`, project key `VAS`).
When creating issues, assign them to user **azinin**.
