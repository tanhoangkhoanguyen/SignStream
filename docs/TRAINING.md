# Training method

From recording to realtime. Landmark layout and normalization: see
[FORMAT.md](FORMAT.md).

## 1. Record

One **take** = one run of `record.py` for one label: 10 s countdown to form
the sign, then N seconds at a constant 30 fps. Hold the sign the whole take
while turning the body (up to ±60°), changing distance and hand height.

- `idle` takes: hands relaxed or out of frame, everyday actions, half-formed
  signs, moving between signs.
- A **continuous** recording of natural activity, for step 9.
- Videos are lossless (HuffYUV) and local only (never pushed). Keep them until
  the ETL benchmark and the C++/Python parity test are done, then delete them.
  Changing the extractor after that means re-recording.

## 2. Extract (C++)

Raw (unmirrored) frame → palm detector → hand landmark model (MediaPipe's
models, run with ONNX Runtime) → 21 points + handedness per hand → slots →
`(2, 21, 4)` raw pixels, stored in frame order per take.

- Slots: two hands → by wrist x (on raw frames the person's right hand has the
  smaller x); one hand → MediaPipe handedness (checked: the right hand is
  labelled `Right`).
- Detection thresholds are the same as in the realtime app.

## 3. Clean

1. **Automatic:** drop sign frames without the hands the sign needs
   (`unlimited_void`: right hand; every other sign: both). `idle` keeps all.
2. **Manual:** export each kept frame as an image with landmarks drawn
   (left/right hands in different colors). Deleting an image drops the frame.

## 4. Features

Per frame: each hand normalized to its own square box, plus the vector between
the wrists = 170 floats (see FORMAT.md). The per-hand box follows SPOTER; the
wrist vector is ours (SPOTER gets hand position from body pose, which we don't
use).

## 5. Split

Per label, by **whole take**: 60% train, 20% val, 20% test. Frames 33 ms apart
are near-identical, so a frame-level split would leak.

Model selection: 4-fold cross-validation by take over the non-test 80% (each
fold validates on 20% of the takes; the manifest's val split is one fold).
The final model trains on the train split with early stopping on val; the
test runs once, at the end.

## 6. Model

MLP on one frame: hidden layers with BatchNorm, ReLU and Dropout, softmax over
13 labels. `idle` is the "none" class. Class-weighted cross-entropy, ~3 seeds.
A GRU/Transformer over a window of frames only if the MLP falls short on cross-validation.

No augmentation in v1 (takes already cover many angles). If the model
overfits, add SPOTER's rotation/squeeze augmentation in pixel space, before
normalization. Never flip or swap hands: each hand has its own role.

## 7. Export

ONNX, with the label list stored in the model metadata so C++ can never use a
different label order.

## 8. Realtime (C++)

1. Camera thread keeps only the latest frame (no queue, no lag).
2. Landmarks → slots → features, with the same code as step 2.
3. No hands → `idle` without running the classifier.
4. **Single-time activation:** average the class probabilities over the last
   10 frames; fire when the top sign beats the second by more than τ (`idle`
   left out). Another sign fires at once; the same sign again only after 15
   `idle` frames in a row (0.5 s), so holding a sign fires it once. τ is
   chosen with the model (`signstream.train.tau`) and stored in its metadata.
5. Combo decoder: a combo's parts are kept, in any order and with no time
   limit, until the combo is complete; another sign drops them.

## 9. Evaluate

- Test takes: per-frame accuracy, per-class recall, confusion matrix; on
  cleaned frames and on raw frames (only realtime filters applied).
- Continuous recording: τ tuned on one half; on the other half report
  **Levenshtein accuracy** of fired signs vs ground truth (Köpüklü et al.),
  false triggers per minute and reaction latency.
- System: fps, p50/p99 latency per stage, RAM.

## Open issues

### Hand slot swap rate

Decision: order two hands by wrist x (FORMAT.md) and measure first.

- **Crossed every frame** (e.g. `nue`): the right hand lands in slot 1, but
  always, in training and realtime alike. Consistent, so harmless.
- **Risk 1, flips:** wrists lined up vertically → the x order flips between
  frames: hand shapes swap slots and the wrist vector flips sign.
- **Risk 2, mixed:** the same sign sometimes crossed, sometimes not.
- **Risk 3, wrong handedness:** with one hand visible, MediaPipe may label it
  wrongly, so it lands in the wrong slot.

Measure per label, per split and on the continuous recording: swap rate
(share of two-hand frames whose order differs from the previous frame) and
how often one-hand frames get the wrong handedness. Watch for low in train
but high in realtime. If it hurts accuracy, fixes cheapest first:

1. Order by hand centre instead of wrist.
2. Hysteresis: swap only if the order stays reversed by a margin for k frames.
3. Track: each hand keeps the slot nearest its previous position.
4. Handedness for two hands too (risky: interlocked fingers confuse it).
5. Slot-swap augmentation for that label only.

1–3 only need the stored landmarks (reassign at load time); 4 needs
handedness, which is not stored, so re-extract (videos are kept until the
benchmarks are done).

## References

- Boháček & Hrúz, [Sign Pose-based Transformer for Word-level Sign Language Recognition](https://openaccess.thecvf.com/content/WACV2022W/HADCV/html/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.html), WACV Workshops 2022
- Köpüklü et al., [Real-time Hand Gesture Detection and Classification Using CNNs](https://arxiv.org/abs/1901.10323), FG 2019
