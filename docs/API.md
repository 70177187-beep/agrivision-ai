# API

Open the generated schema at http://127.0.0.1:8000/docs. The API uses the `/api/v1` prefix.

| Endpoint | Purpose |
| --- | --- |
| GET /health, /model/readiness, /model | Service status and installed model |
| GET /crops, /diseases, /diseases/{label} | Dynamic class inventory and localized knowledge |
| POST /scans | Multipart image, crop hint, field and notes |
| GET /scans, /scans/{id} | Paginated history and details |
| PATCH or DELETE /scans/{id} | Edit or delete an analysis |
| GET /scans/{id}/image | Sanitized source image or `heat=true` |
| POST /scans/{id}/grad-cam | Generate the explanation |
| GET /scans/{id}/report | PDF report in English or `lang=ur` |
| GET /analytics, /dashboard | Aggregates of local scan records |
| POST /scans/{id}/feedback, /assistant | Correction feedback and knowledge retrieval |
| GET or PATCH /settings | Theme, language and score threshold |

The service returns 422 for invalid inputs, 413 for oversized images, 404 for missing records and 503 when valid model weights are unavailable.

