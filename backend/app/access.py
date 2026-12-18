import hashlib
import hmac
import os
import time

from fastapi import Request
from fastapi.responses import Response

COOKIE = "agrivision_access"
SESSION_SECONDS = 12 * 60 * 60

def access_key() -> str:
    return os.getenv("AGRIVISION_ACCESS_KEY", "")

def session_token(key: str, expiry: int) -> str:
    stamp = str(expiry)
    signature = hmac.new(key.encode(), ("agrivision-session:" + stamp).encode(), hashlib.sha256).hexdigest()
    return stamp + "." + signature

def session_valid(key: str, token: str) -> bool:
    stamp, _, _ = token.partition(".")
    if not stamp.isascii() or not stamp.isdecimal() or len(stamp) > 12:
        return False
    expiry = int(stamp)
    return time.time() < expiry and hmac.compare_digest(token.encode(), session_token(key, expiry).encode())

async def protect_hosted_api(request: Request, call_next):
    key = access_key()
    if (key and request.method != "OPTIONS"
        and request.url.path not in {"/api/v1/health", "/api/v1/access"}
        and not session_valid(key, request.cookies.get(COOKIE, ""))):
        return Response(status_code=401, headers={"Cache-Control": "no-store"})
    response = await call_next(request)
    if key:
        response.headers["Cache-Control"] = "private, no-store"
    return response
