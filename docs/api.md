# HTTP API

Interactive docs are at `/docs` once the server runs. This page is the short version.

All endpoints except `/api/health`, `/api/auth/token` and the very first `/api/auth/register` need `Authorization: Bearer <token>`.

## Auth

| method | path | who | notes |
|---|---|---|---|
| POST | `/api/auth/register` | anyone for the first account, then admin | first account is always admin |
| POST | `/api/auth/token` | anyone | form fields `username`, `password`; returns `access_token` |
| GET | `/api/auth/me` | any user | |

## Cameras and zones

| method | path | who |
|---|---|---|
| GET | `/api/cameras` | any user |
| POST | `/api/cameras` | admin. body `{"name", "location", "fps"}` |
| GET / DELETE | `/api/cameras/{id}` | GET any user, DELETE admin |
| POST | `/api/cameras/{id}/zones` | admin. body `{"name", "polygon": [[x, y], ...]}` in image pixels, at least 3 points |
| DELETE | `/api/cameras/{id}/zones/{zone_id}` | admin |
| POST | `/api/cameras/{id}/calibrate` | admin. multipart `video` of normal activity; fits the camera's anomaly model |
| POST | `/api/cameras/{id}/analyze` | any user. multipart `video`; returns a job |

Calibration needs at least 40 usable tracks (2 s or longer). A few minutes of ordinary foot traffic is usually enough. Until a camera is calibrated, analysis only runs the zone and loitering rules, and the job message says so.

Zones are not part of the learned model, so zones can be added or changed without recalibrating. Note that a calibrated model keeps the zones it was fitted with for its own rule half; the per-frame zone alerts always use the current zones.

## Jobs, events, stats

| method | path | notes |
|---|---|---|
| GET | `/api/jobs/{id}` | `status` is queued, running, done or failed; `message` explains failures |
| GET | `/api/events` | filters: `camera_id`, `kind`, `status`, `min_score`, `limit`, `offset` |
| PATCH | `/api/events/{id}` | `{"status": "confirmed" \| "dismissed" \| "new", "note": "..."}` |
| GET | `/api/stats` | counts by kind and status, plus `reviewed_precision` |

Event kinds:

- `zone_intrusion`: details `{"zone": name}`
- `loitering`: details `{"seconds", "spread_px"}`
- `anomaly`: details `{"why": [[feature, robust z], ...], "seconds"}`. Score is the calibrated tail probability; 0.99 means more unusual than 99% of the tracks in the calibration video.

`reviewed_precision` is confirmed / (confirmed + dismissed). If it drops, raise `ANOMALY_THRESHOLD` or recalibrate on more footage.

## Example with curl

```bash
TOKEN=$(curl -s -X POST localhost:8000/api/auth/token -d "username=admin&password=..." | jq -r .access_token)
H="Authorization: Bearer $TOKEN"

curl -s -X POST localhost:8000/api/cameras -H "$H" -H "Content-Type: application/json" -d '{"name":"plaza","fps":10}'
curl -s -X POST localhost:8000/api/cameras/1/zones -H "$H" -H "Content-Type: application/json" \
     -d '{"name":"service_door","polygon":[[470,380],[620,380],[620,470],[470,470]]}'
curl -s -X POST localhost:8000/api/cameras/1/calibrate -H "$H" -F video=@data/normal.mp4
curl -s -X POST localhost:8000/api/cameras/1/analyze -H "$H" -F video=@data/test.mp4
curl -s "localhost:8000/api/events?camera_id=1" -H "$H" | jq
```
