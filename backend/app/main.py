from collections import Counter
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Annotated, Literal
from uuid import uuid4

from dotenv import load_dotenv
load_dotenv()

import os
import threading
import hmac
import time
from time import perf_counter

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .db import Base, Feedback, Message, Scan, Settings, STORAGE, engine, session
from .access import COOKIE, SESSION_SECONDS, access_key, protect_hosted_api, session_token
from .knowledge import answer, entry
from .model import MAX_BYTES, ModelUnavailable, classify, decode, describe, preprocess, quality, runtime, sanitize
from .reports import report

@asynccontextmanager
async def lifespan(_):
    if os.getenv("RAILWAY_ENVIRONMENT") and len(access_key()) < 20:
        raise RuntimeError("Configure a hosted access key of at least 20 characters.")
    Base.metadata.create_all(engine)
    yield

app = FastAPI(title="AgriVision AI", version="1.0.0", lifespan=lifespan)
app.middleware("http")(protect_hosted_api)
app.add_middleware(CORSMiddleware,
    allow_origins=[os.getenv("AGRIVISION_ORIGIN", "http://localhost:5173")],
    allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Content-Type"])

class UploadLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/v1/scans":
            await self.app(scope, receive, send)
            return
        limit = MAX_BYTES + 32 * 1024
        headers = dict(scope.get("headers", []))
        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            await Response(status_code=413, content="Choose an image up to 8 MB.")(scope, receive, send)
            return
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "Choose an image up to 8 MB.")
            return message

        await self.app(scope, limited_receive, send)

app.add_middleware(UploadLimit)

@app.middleware("http")
async def protect_local_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    allowed = {os.getenv("AGRIVISION_ORIGIN", "http://localhost:5173"), str(request.base_url).rstrip("/")}
    if request.method in {"POST", "PATCH", "DELETE"} and origin and origin not in allowed:
        return Response(status_code=403)
    return await call_next(request)

api = APIRouter(prefix="/api/v1")
DB = Annotated[Session, Depends(session)]
Language = Literal["en", "ur"]
Status = Literal["healthy", "diseased", "uncertain", "unsupported"]
file_lock = threading.RLock()

class Candidate(BaseModel):
    label: str
    crop: str
    disease: str
    status: Literal["healthy", "diseased"]
    confidence: float

class Result(BaseModel):
    status: Status
    prediction: Candidate | None
    candidates: list[Candidate]
    warnings: list[str]
    model_version: str
    calibrated: bool = False

class ScanOutput(Result):
    id: str
    name: str
    field: str
    notes: str
    created: str
    duration_ms: float
    explained: bool
    timings_ms: dict[str, float] = Field(default_factory=dict)

class UpdateScan(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    notes: str | None = Field(None, max_length=2000)
    field: str | None = Field(None, max_length=120)

class Preferences(BaseModel):
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    language: Language = "en"
    theme: Literal["light", "dark", "system"] = "light"

class Correction(BaseModel):
    correction: str = Field(min_length=2, max_length=160)

class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    scan_id: str | None = Field(None, max_length=32)
    language: Language = "en"

class AccessRequest(BaseModel):
    password: str = Field(min_length=1, max_length=256)

def serialize(scan):
    return dict(scan.result, id=scan.id, name=scan.name, field=scan.field, notes=scan.notes,
                created=scan.created.isoformat() + "Z", duration_ms=scan.duration_ms, explained=scan.explained)

def find(db, scan_id):
    scan = db.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(404, "Scan was not found.")
    return scan

def media(scan, heat=False):
    return STORAGE / (scan.id + (".cam.png" if heat else ".jpg"))

def active_model():
    try:
        return runtime()
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc

@api.get("/health")
def health():
    return {"status": "ok"}

@api.post("/access", status_code=204)
def authorize_access(data: AccessRequest):
    key = access_key()
    if not key or not hmac.compare_digest(key.encode(), data.password.encode()):
        raise HTTPException(401, "Invalid workspace access key.")
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.set_cookie(COOKIE, session_token(key, int(time.time()) + SESSION_SECONDS),
                        max_age=SESSION_SECONDS, path="/", httponly=True, secure=True, samesite="lax")
    return response

@api.get("/model")
def model_info():
    try:
        model = runtime()
    except ModelUnavailable as exc:
        return {"ready": False, "message": str(exc), "classes": []}
    meta = model.meta
    return {"ready": True, "architecture": meta["architecture"], "version": meta["version"],
            "dataset": meta.get("dataset"), "classes": [describe(label) for label in meta["labels"]],
            "evaluation": meta.get("evaluation"), "external_evaluation": meta.get("external_evaluation"),
            "threshold": meta["threshold"]}

@api.get("/model/readiness")
def readiness():
    return {"ready": model_info()["ready"]}

@api.get("/crops")
def crops():
    return sorted({item["crop"] for item in model_info()["classes"]})

@api.get("/diseases")
def diseases(crop: str = "", q: str = "", lang: Language = "en"):
    return [dict(item, knowledge=entry(item["label"], lang))
            for item in model_info()["classes"]
            if (not crop or crop == item["crop"])
            and q.casefold() in (item["crop"] + " " + item["disease"]).casefold()]

@api.get("/diseases/{label}")
def disease(label: str, lang: Language = "en"):
    for item in model_info()["classes"]:
        if item["label"] == label:
            return dict(item, knowledge=entry(label, lang))
    raise HTTPException(404, "Class is unavailable.")

@api.post("/scans", status_code=201, response_model=ScanOutput)
def predict(db: DB, image: Annotated[UploadFile, File()],
            crop_hint: Annotated[str, Form(max_length=80)] = "",
            field: Annotated[str, Form(max_length=120)] = "",
            notes: Annotated[str, Form(max_length=2000)] = ""):
    started = perf_counter()
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Choose an image up to 8 MB.")
    try:
        original = decode(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    model = active_model()
    if crop_hint and crop_hint not in {describe(label)["crop"] for label in model.meta["labels"]}:
        raise HTTPException(422, "Choose a supported crop hint.")
    preferences = db.get(Settings, 1)
    threshold = preferences.threshold if preferences else None
    # Analyze the same sanitized pixels persisted for reports and explanations.
    original, stored_data = sanitize(original)
    processing = perf_counter()
    tensor = preprocess(original, model.meta)
    warnings = quality(original)
    preprocessing_ms = (perf_counter() - processing) * 1000
    inference = perf_counter()
    try:
        if "reliability" in model.meta:
            logits, distance, support = model.cached_inference(tensor.tobytes())
        else:
            logits, distance, support = model.cached_logits(tensor.tobytes()), None, None
        result = classify(logits, model.meta, warnings, crop_hint, threshold, distance, support)
    except (ValueError, ModelUnavailable) as exc:
        raise HTTPException(503, "Model inference failed.") from exc
    selected = result["prediction"] or {}
    timings = {"preprocessing": preprocessing_ms, "inference_and_gate": (perf_counter() - inference) * 1000}
    scan = Scan(id=uuid4().hex, name=field or selected.get("crop") or "Leaf scan", field=field,
                notes=notes, status=result["status"], crop=selected.get("crop"), disease=selected.get("disease"),
                confidence=result["candidates"][0]["confidence"] if result["candidates"] else 0,
                duration_ms=(perf_counter()-started)*1000,
                result=dict(result, timings_ms=timings), fingerprint=model.fingerprint)
    path = media(scan)
    try:
        path.write_bytes(stored_data)
        saving = perf_counter()
        db.add(scan)
        db.commit()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    response = serialize(scan)
    response["timings_ms"] = dict(timings, database_save=(perf_counter() - saving) * 1000)
    return response

@api.get("/scans", response_model=list[ScanOutput])
def scans(db: DB, q: str = Query("", max_length=200), crop: str = "", disease: str = "",
          status: Status | None = None, start: date | None = None, end: date | None = None,
          field: str = "", offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100),
          order: Literal["newest", "oldest"] = "newest"):
    stmt = select(Scan)
    if q:
        stmt = stmt.where(Scan.name.icontains(q, autoescape=True) | Scan.notes.icontains(q, autoescape=True)
                          | Scan.field.icontains(q, autoescape=True))
    for name, value in (("crop", crop), ("disease", disease), ("status", status), ("field", field)):
        if value:
            stmt = stmt.where(getattr(Scan, name) == value)
    stmt = dates(stmt, start, end)
    stmt = stmt.order_by(Scan.created.desc(), Scan.id.desc()) if order == "newest" else stmt.order_by(Scan.created, Scan.id)
    return [serialize(scan) for scan in db.scalars(stmt.offset(offset).limit(limit))]

def dates(stmt, start, end):
    if start and end and start > end:
        raise HTTPException(422, "Start date must precede end date.")
    if start:
        stmt = stmt.where(Scan.created >= datetime.combine(start, datetime.min.time()))
    if end:
        stmt = stmt.where(func.date(Scan.created) <= end.isoformat())
    return stmt

@api.get("/scans/{scan_id}", response_model=ScanOutput)
def scan_detail(scan_id: str, db: DB):
    return serialize(find(db, scan_id))

@api.get("/scans/{scan_id}/knowledge")
def scan_knowledge(scan_id: str, db: DB, lang: Language = "en"):
    prediction = find(db, scan_id).result.get("prediction")
    return {"knowledge": entry(prediction["label"], lang) if prediction else None}

@api.patch("/scans/{scan_id}", response_model=ScanOutput)
def update_scan(scan_id: str, update: UpdateScan, db: DB):
    scan = find(db, scan_id)
    for key, value in update.model_dump(exclude_none=True).items():
        setattr(scan, key, value)
    db.commit()
    return serialize(scan)

@api.delete("/scans/{scan_id}", status_code=204)
def delete_scan(scan_id: str, db: DB):
    with file_lock:
        scan = find(db, scan_id)
        db.delete(scan)
        db.commit()
        media(scan).unlink(missing_ok=True)
        media(scan, True).unlink(missing_ok=True)
    return Response(status_code=204)

@api.get("/scans/{scan_id}/image")
def image_file(scan_id: str, db: DB, heat: bool = False):
    with file_lock:
        path = media(find(db, scan_id), heat)
        if not path.is_file():
            raise HTTPException(404, "Image is unavailable.")
        return Response(path.read_bytes(), media_type="image/png" if heat else "image/jpeg")

@api.post("/scans/{scan_id}/grad-cam")
def explain(scan_id: str, db: DB):
    with file_lock:
        scan = find(db, scan_id)
        if not scan.result["prediction"]:
            raise HTTPException(409, "Grad-CAM requires an accepted prediction.")
        path = media(scan, True)
        if scan.explained and path.is_file():
            return {"explained": True}
        model = active_model()
        identity = {"version": scan.result["model_version"], "onnx_sha256": scan.fingerprint}
        active = {"version": model.meta["version"], "onnx_sha256": model.fingerprint}
        if identity != active and identity not in model.meta.get("compatible_explanations", []):
            raise HTTPException(409, "Install the scan's original model to generate Grad-CAM.")
        try:
            index = model.meta["labels"].index(scan.result["prediction"]["label"])
            with Image.open(media(scan)) as image:
                model.explain(image.convert("RGB"), index).save(path)
        except (OSError, ImportError, RuntimeError, ModelUnavailable, ValueError) as exc:
            raise HTTPException(503, "Grad-CAM is unavailable. Verify the matching PyTorch checkpoint and dependencies.") from exc
        scan.explained = True
        db.commit()
    return {"explained": True}

@api.get("/scans/{scan_id}/report")
def scan_report(scan_id: str, db: DB, lang: Language = "en"):
    with file_lock:
        scan = find(db, scan_id)
        heat = media(scan, True)
        pdf = report(scan, media(scan), heat if scan.explained and heat.is_file() else None, lang)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="agrivision-{scan.id}.pdf"'})

@api.post("/scans/{scan_id}/feedback", status_code=201)
def feedback(scan_id: str, data: Correction, db: DB):
    find(db, scan_id)
    db.add(Feedback(scan_id=scan_id, correction=data.correction))
    db.commit()
    return {"saved": True}

@api.get("/analytics")
@api.get("/dashboard")
def analytics(db: DB, start: date | None = None, end: date | None = None, field: str = ""):
    stmt = dates(select(Scan.status, Scan.crop, Scan.disease, Scan.confidence, Scan.created, Scan.duration_ms), start, end)
    if field:
        stmt = stmt.where(Scan.field == field)
    statuses, by_crop, by_disease, activity, confidence = (Counter() for _ in range(5))
    time_sum = 0.0
    for status, crop, disease, score, created, elapsed in db.execute(stmt).yield_per(512):
        statuses[status] += 1
        if crop:
            by_crop[crop] += 1
        if disease and status == "diseased":
            by_disease[disease] += 1
        activity[created.date().isoformat()] += 1
        if status != "unsupported":
            bucket = min(90, int(score * 10) * 10)
            confidence[f"{bucket}–{bucket + 10}%"] += 1
        time_sum += elapsed
    total = statuses.total()
    return {"total": total, "status": dict(statuses), "crops": dict(by_crop), "diseases": dict(by_disease),
            "activity": dict(sorted(activity.items())), "confidence": dict(sorted(confidence.items())),
            "average_ms": time_sum/total if total else None}

@api.post("/assistant")
def assistant(data: Question, db: DB):
    scan = find(db, data.scan_id) if data.scan_id else None
    result = answer(data.question, data.language, scan.result if scan else None)
    db.add(Message(scan_id=data.scan_id, question=data.question, response=result))
    db.commit()
    return result

@api.get("/settings", response_model=Preferences)
def settings(db: DB):
    row = db.get(Settings, 1)
    return Preferences(threshold=row.threshold, language=row.language, theme=row.theme) if row else Preferences()

@api.patch("/settings", response_model=Preferences)
def save_settings(pref: Preferences, db: DB):
    db.merge(Settings(id=1, **pref.model_dump()))
    db.commit()
    return pref

app.include_router(api)

