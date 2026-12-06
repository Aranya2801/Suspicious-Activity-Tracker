# Suspicious Activity Tracker

Detects suspicious behaviour of people in fixed CCTV footage from their
trajectories: where they walk, how fast, which way, and for how long. It
tracks people with a SORT-style tracker, applies the rules operators
usually configure (restricted zones, loitering), and scores every track
with a one-class model calibrated on normal footage from the same camera.
A small FastAPI server and dashboard sit on top.

Most of the repo is the study behind those choices: three experiments on
a simulated scene with labelled behaviours, run over several seeds. The
headline results:

- Scoring a track against where and in which direction people normally
  walk on this camera (a learned occupancy and flow prior) is what makes
  "wrong way" detectable at all: AUROC 0.39 without it, 0.998 with it.
- Rules plus a calibrated one-class SVM catch 76% of very subtle anomalies
  at a 1% false-alarm rate. Rules alone catch 39%, and Isolation Forest on
  motion features 25%.
- Tracking errors cost more than model choice. With noisy detections,
  training the same model on tracker output from the same camera instead
  of on clean trajectories raises detection at 5% false alarms from 41% to
  84%, and to 90% with the one-class SVM alone.
- A second matching pass on centre distance keeps SORT from losing fast
  movers. With noisy detections it cuts ID switches from 320 to 61 and
  raises IDF1 from 0.45 to 0.69.

![demo](docs/demo.gif)

*Rendered test clip run through the full pipeline (motion detector, tracker,
rules, anomaly model). Purple: anomaly. The person on the right walked into
the restricted area.*

## How it works

```
frame -> person detector -> SortTracker -> zone / loitering rules (every frame)
                                       \-> finished or long tracks -> features -> anomaly score
```

1. Detection. `MotionDetector` (OpenCV MOG2 background subtraction) needs
   no weights and works for a static camera. `YoloDetector` wraps
   Ultralytics YOLOv8 for real footage. `SimulatedDetector` corrupts
   ground truth boxes with noise, misses, occlusion and false positives,
   for experiments.
2. Tracking. SORT (Kalman filter on the box, Hungarian matching on IoU)
   with one addition: detections and tracks that IoU leaves unmatched get
   a second pass on centre distance, in units of box height. Without it,
   anyone moving more than half a box width per frame (running, at 10
   fps) gets a new track every frame.
3. Rules. Zone intrusion with a dwell time, so clipping the edge of a zone
   for one frame doesn't alarm. Loitering when every foot point in the last
   20 s is within 45 px of their mean; this also catches pacing back and
   forth, which a start-to-end displacement check misses.
4. Features per track (`ai_models/anomaly/features.py`):
   - 14 kinematic features: speed statistics, acceleration, turn rate,
     sharp turns, stop fraction, straightness, radius of gyration, the
     tightest 20 s window, and winding number (loops).
   - 4 context features from a `ScenePrior`: a grid over the image with
     visit counts and an 8-bin histogram of walking directions per cell,
     fitted on normal tracks. A track gets the mean and worst-window
     negative log likelihood of its cells and of its directions.
5. Scoring. A one-class SVM on those features. Its scores are calibrated
   out-of-fold against the normal tracks, so a score of 0.99 means "more
   unusual than 99% of the normal tracks this camera has seen". The rules
   raise their own events; when a single number per track is needed (the
   experiments), it is the maximum of the calibrated score and the rule
   hits. Every anomaly event lists the features furthest from normal
   (robust z-scores), e.g. `speed_p95 +9.9, speed_mean +9.7`.

## Why a simulator

The usual video anomaly datasets (UCSD Ped, CUHK Avenue, ShanghaiTech)
label frames or pixels, and their anomalies are mostly bikes and carts in
walkways. I wanted per-person labels for specific behaviours and control
over how bad the detections are, so the scene is generated
(`ai_models/sim/scene.py`).

It is a 640x480 plaza at 10 fps: two one-way walkways, one two-way
crossing, and a restricted area. Normal traffic includes stops, waiting,
chatting in place, turning back, detours and slow walkers, about a third of
all normal tracks, because without them every detector looks perfect. There
are six anomaly types: loitering, running, wrong way, erratic (zig-zag),
circling and intrusion. Each has a `subtlety` setting from 0 (textbook) to
1 (close to normal: running at 1.5x a brisk walk, loitering for 14-20 s,
one step into the restricted area for about a second).

![scene](results/figures/scene.png)

The obvious weakness is that it is a simulator. Real people are messier
and real detectors fail in other ways. The pipeline does run on real video
(`scripts/run_video.py --detector yolo`), but I have no labelled real
footage, so all the numbers below are from simulated data.

## Results

All numbers are means over 5 seeds (experiment 1) or 3 seeds (2 and 3);
each seed regenerates the data. Full tables with standard deviations are in
`results/*.md`, raw numbers in `results/*_raw.csv`.

### Experiment 1: which model and which features

Trained on 1000 normal trajectories, tested on 500 normal and 360
anomalous ones (60 per type), on clean ground-truth trajectories.

| model | AUROC, subtlety 1.0 | detection at 1% false alarms, subtlety 0 / 0.5 / 1.0 |
|---|---|---|
| Rules only (zone, loitering, speed limit) | 0.691 | 0.56 / 0.53 / 0.39 |
| Isolation Forest, kinematic features | 0.875 | 0.43 / 0.37 / 0.25 |
| Trajectory autoencoder (shape) | 0.869 | 0.82 / 0.75 / 0.54 |
| One-class SVM, kinematic features | 0.853 | 0.66 / 0.64 / 0.49 |
| One-class SVM, kinematic + context | 0.961 | 0.99 / 0.97 / 0.72 |
| Ensemble OC-SVM + Gaussian, kinematic + context | 0.980 | 0.99 / 0.95 / 0.73 |
| Rules + OC-SVM, kinematic + context (used) | 0.963 | 1.00 / 0.99 / 0.76 |

![benchmark](results/figures/benchmark_subtlety.png)

Per behaviour (AUROC at subtlety 1.0), the context features matter most for
wrong-way walking: 0.39 with kinematic features only, 0.998 with context.
Rules are perfect for what they encode (running at 1.00, intrusion at 1.00)
and at chance level for everything else. The autoencoder misses running
(0.33) because a time-resampled shape has no absolute speed in it.

![per behaviour](results/figures/per_behaviour.png)

### Experiment 2: tracking under detection noise

Same scenes and the same detections for every tracker; detection quality
goes from clean (1 px box noise, no misses) to very hard (5 px noise, 30%
missed, 0.5 false positives per frame).

| condition | tracker | MOTA | IDF1 | ID switches |
|---|---|---|---|---|
| moderate | greedy IoU | 0.755 | 0.354 | 695 |
| moderate | SORT | 0.861 | 0.804 | 53 |
| moderate | SORT + distance pass | 0.876 | 0.895 | 16 |
| very hard | greedy IoU | 0.138 | 0.090 | 2052 |
| very hard | SORT | 0.517 | 0.454 | 320 |
| very hard | SORT + distance pass | 0.631 | 0.691 | 61 |

![tracking](results/figures/tracking.png)

### Experiment 3: anomaly detection on tracker output

Experiment 1 scores clean, complete trajectories, which a real system never
has. Here the test people go through the simulated detector and the tracker,
and a person counts as flagged if any of their track fragments is flagged.
The model is rules + the OC-SVM/Gaussian ensemble, trained three ways,
plus a last row with the OC-SVM alone:

| detections | trained on | detection at 1% FA | at 5% FA |
|---|---|---|---|
| (no tracker, upper bound) | clean trajectories | 0.99 | 1.00 |
| clean | clean trajectories | 0.54 | 0.89 |
| clean | tracker output | 0.74 | 0.97 |
| clean | tracker output, OC-SVM alone | 0.85 | 0.99 |
| very hard | clean trajectories | 0.31 | 0.41 |
| very hard | clean trajectories + random crops | 0.31 | 0.44 |
| very hard | tracker output | 0.41 | 0.84 |
| very hard | tracker output, OC-SVM alone | 0.57 | 0.90 |

![end to end](results/figures/end_to_end.png)

Training on tracker output from the same camera closes most of the gap.
Random crops of clean trajectories, the cheap version of the same idea,
barely help, because crops don't reproduce the jitter and ID hops of real
tracks. This is why the server fits each camera's model from an uploaded
video of normal activity, not from a generic dataset.

This experiment also changed the default model. On clean trajectories the
OC-SVM + Gaussian ensemble looked better than the SVM alone (experiment
1). On tracker output the SVM alone was better in every condition (0.57 vs
0.41 at 1% false alarms with very hard detections). A benchmark on clean
data would have picked the wrong model.

### On real-looking video

On the rendered demo clip (`scripts/make_demo_video.py`, 20 normal people
plus one of each anomaly at subtlety 0), with the motion detector and a
model calibrated on 10 minutes of normal rendered footage, the default
threshold flags the runner, the intruder, the loiterer, the circler and the
wrong-way walker, with no alerts on normal people. The zig-zag walker is
missed (score 0.85).

## Running it

Python 3.10 or newer.

```bash
pip install -r backend/requirements.txt     # or requirements.txt for the AI core only
export PYTHONPATH=.

python -m pytest                            # 38 tests, ~40 s
ruff check .
```

Reproduce the experiments (about 15 minutes on a laptop; `--quick` for a
smoke run):

```bash
python -m experiments.benchmark
python -m experiments.tracking
python -m experiments.end_to_end
python -m experiments.plots
```

Run on a video without the server:

```bash
python scripts/make_demo_video.py --normal data/normal.mp4 --test data/test.mp4
python scripts/run_video.py data/test.mp4 --calibrate data/normal.mp4 \
    --zone "service_door:470,380,620,380,620,470,470,470" --out data/annotated.mp4
```

For real footage, use `--detector yolo` (needs `pip install ultralytics`)
and calibrate on a few minutes of ordinary activity from the same camera.

Server and dashboard:

```bash
cp .env.example .env          # set JWT_SECRET_KEY
export $(grep -v '^#' .env | xargs)
uvicorn backend.app.main:app
```

Open http://localhost:8000, register the first user (it becomes admin; the
first `/api/auth/register` call is open, every later one needs an admin
token), create a camera, add zones, upload a calibration video, then
analyse videos. The API is described in [docs/api.md](docs/api.md) and at
`/docs`.

## Layout

```
ai_models/
  sim/          simulated scene, trajectories, video rendering
  detection/    motion, YOLO and simulated detectors
  tracking/     Kalman box filter, SORT tracker, greedy IoU baseline
  behavior/     zone intrusion, loitering
  anomaly/      features, scene prior, one-class models, calibration, hybrid model
  eval/         AUROC / TPR@FPR, MOTA / IDF1
  pipeline.py   per-camera online pipeline
backend/app/    FastAPI app, SQLite via SQLAlchemy, JWT auth, dashboard
experiments/    the three experiments and the plotting script
scripts/        demo video, command-line runner
results/        tables, raw CSVs, figures
docs/           API, design notes, references
tests/, backend/tests/
```

## Limitations

- All quantitative results are on simulated data. The next step is a small
  labelled set of real footage; the code needs no changes for that, only
  labels.
- Short tracks are hard. Two seconds of someone standing still looks about
  as unusual as two seconds of someone running, and short fragments of
  normal people are most of the remaining false alarms.
- Behaviour is judged per person. Groups (following someone, a crowd
  forming) are not modelled.
- One camera at a time, no re-identification across cameras, and no
  appearance features in the tracker, so long occlusions in crowds still
  break tracks.
- Background subtraction needs a static camera, and anyone standing still
  for longer than the background history (2000 frames, 200 s at 10 fps)
  fades into the background.
- Videos are processed as uploaded files in background tasks. Live RTSP
  streams would need one worker process per camera.

[docs/design-notes.md](docs/design-notes.md) lists what went wrong while
building this and what changed because of it.

## References

The main ones are SORT (Bewley et al., ICIP 2016), CLEAR MOT
(Bernardin and Stiefelhagen, 2008), IDF1 (Ristani et al., 2016), the
one-class SVM (Schölkopf et al., 2001), Isolation Forest (Liu et al., 2008),
LOF (Breunig et al., 2000), MOG2 (Zivkovic, 2004) and the trajectory
analysis survey by Morris and Trivedi (2008). Full list with notes on where
each is used: [docs/references.md](docs/references.md).

## License

Apache 2.0, see [LICENSE](LICENSE).
