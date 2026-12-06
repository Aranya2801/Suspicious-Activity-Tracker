# Design notes

Things that went wrong while building this, and what changed because of
them. Most of the current design comes from one of these.

## 1. The first simulator was too easy

With normal people only walking straight lines, every model got AUROC
around 0.99 on every anomaly. Two changes made the numbers mean
something:

- normal traffic now includes harmless odd behaviour: short stops, waiting
  6-12 s, chatting in place, turning back for a few metres, detours around
  obstacles, slow walkers. About a third of normal tracks are one of these.
- every anomaly has a `subtlety` knob. At 1.0 "running" is 1.5x a brisk
  walk, loitering is 14-20 s, an intrusion is one step past the zone edge
  for about a second.

## 2. Calibrated scores tied at the top

`calibrate()` first clipped at the largest calibration score, so every
clear anomaly got the same value. That doesn't change AUROC much, but the
detection rate at 1% false alarms dropped from about 0.98 to about 0.5
because the hybrid could no longer rank strong anomalies against each
other. An exponential tail fixed it in theory but underflowed to exactly
1.0 in float64. The tail is now `1 - c / (1 + excess / scale)`.

## 3. A fixed calibration split was too small on real footage

With 1000 simulated tracks, holding out 25% for calibration is fine. A
few minutes of video gives 150-350 tracks, so about 40-80 calibration
scores, and "above the 99th percentile" means "above the top one or two".
Calibration is now out-of-fold (5 folds): every normal track is scored by
a model that didn't see it, then the final model is fitted on all of
them.

## 4. Models trained on whole walks flag every fragment

The tracker cuts people into pieces (occlusions, missed detections, the
edge of the frame). A model that only saw complete trajectories treats a
4-second piece of a normal walk as odd: short duration, small
displacement. Experiment 3 measures this. Training on random crops helps;
training on tracker output from the same camera helps most, which is why
`/calibrate` takes a video and not a list of trajectories.

## 5. SORT kept losing runners

At 10 fps a running person moves more than half a box width per frame.
IoU between consecutive boxes falls under 0.3 before the Kalman filter has
learned the velocity, and SORT starts a new track every frame. The runner
never gets a track long enough to score. `SortTracker` now does a second
matching pass on centre distance (in box heights) for whatever IoU left
unmatched. In experiment 2 it is also what makes the tracker hold up under
heavy detection noise (IDF1 0.45 -> 0.69 in the worst setting).

## 6. Background subtraction ate the loiterers

`MotionDetector` used MOG2 with a 200-frame history (20 s at 10 fps).
Someone standing still for 20 s became part of the background exactly
when the loitering rule needed them. The history is now 2000 frames.
A real detector (YOLO) doesn't have this problem, and with a moving
camera background subtraction doesn't work at all.

## 7. Most "false alarms" on normal video were tracking artefacts

Looking at the normal tracks that scored in the top 1% of the demo's
calibration video, most were not odd people:

- people entering or leaving at the image border. The box is cut off, and
  the foot point slides along the edge, which looks like sharp turns.
- tracks where the tracker hopped to a different person (a 40-50 px jump
  in one frame).
- people standing still, whose jittery box gives a random walking
  direction, which the flow prior scores as "wrong way".

`track_points()` now drops samples near the border and keeps the longest
segment without a jump, and the flow prior ignores directions when the
person moves slower than about 12 px/s. What is left in the top 1% is
mostly short fragments of people standing still, which really are about
as unusual as a 3-second runner. That is a limit of scoring short tracks
and I haven't solved it.

## 8. The one-class SVM saturates, but it still won

The RBF one-class SVM ranks borderline cases best, but far from the
training data all kernel terms go to zero and the score stops growing. A
person circling five times scores about the same as a mild outlier. The
Gaussian (Mahalanobis) score keeps growing but is worse near the
boundary, so I tried averaging the two after normalising each by its
training scores (`Ensemble`).

On clean trajectories (experiment 1) the ensemble looked better: AUROC
0.981 vs 0.963 at the hardest setting, same detection rate at 1% false
alarms. On tracker output (experiment 3) it lost to the SVM alone at 1%
false alarms in every condition (for example 0.41 vs 0.57 with very noisy
detections). The Gaussian half seems to react to the heavy tails that
tracking errors put into the normal data. Since deployment means tracker
output, the default is the SVM alone. The ensemble stays in the code and
in both experiments, because "the clean benchmark picked the wrong model"
is worth keeping visible.

## Things I tried that did not help

- Tuning the Kalman noise matrices on the simulator. Changes were within
  seed-to-seed noise, so the original SORT values stayed.
- A bigger autoencoder. The shape autoencoder is weak on running no matter
  the size, because the time-resampled shape doesn't carry absolute speed.
  It stays in the benchmark as a baseline.
- IsolationForest as the default. It is the usual pick for this kind of
  system, but in experiment 1 it was the weakest learned model at low
  false-alarm rates.
