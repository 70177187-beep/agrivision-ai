"""Optional local end-to-end check using a held-out PlantVillage sample."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("leaf", type=Path)
    parser.add_argument("--url", default="http://localhost:5173")
    args = parser.parse_args()
    raw = args.leaf.read_bytes()
    results = {}
    with httpx.Client(base_url=args.url, timeout=90, trust_env=False) as client:
        frontend = client.get("/")
        if frontend.is_success:
            assert "AgriVision AI" in frontend.text
        base = "/api/v1"
        assert client.get(base + "/health").raise_for_status().json()["status"] == "ok"
        assert client.get(base + "/model/readiness").raise_for_status().json()["ready"]
        identifiers = []
        try:
            durations, save = [], []
            for _ in range(3):
                start = perf_counter()
                scan = client.post(base + "/scans", files={"image": (args.leaf.name, raw)},
                                   data={"field": "Integration smoke check"}).raise_for_status().json()
                durations.append((perf_counter() - start) * 1000)
                save.append(scan["timings_ms"]["database_save"])
                identifiers.append(scan["id"])
            results.update(first_http_scan_ms=durations[0], warm_http_scan_median_ms=median(durations[1:]),
                           median_db_save_ms=median(save), scan_status=scan["status"], prediction=scan["prediction"])
            route = base + "/scans/" + scan["id"]
            assert client.get(route).raise_for_status().json()["id"] == scan["id"]
            assert client.get(route + "/image").raise_for_status().headers["content-type"] == "image/jpeg"
            start = perf_counter()
            client.post(route + "/grad-cam").raise_for_status()
            results["first_http_grad_cam_ms"] = (perf_counter() - start) * 1000
            assert client.get(route + "/image?heat=true").raise_for_status().content.startswith(b"\x89PNG")
            for language in ("en", "ur"):
                assert client.get(route + "/report", params={"lang": language}).raise_for_status().content.startswith(b"%PDF")
            results["verified_routes"] = ["frontend" if frontend.is_success else "backend-only", "prediction", "history", "Grad-CAM", "English PDF", "Roman Urdu PDF"]
        finally:
            for scan_id in identifiers:
                client.delete(base + "/scans/" + scan_id).raise_for_status()
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()

