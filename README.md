# ASL Alphabet Recognizer

Real-time American Sign Language fingerspelling recognition from a webcam, using MediaPipe hand landmarks and a classifier trained on a public dataset plus self-collected recordings, with a study of how well models generalize to a new signer.


## How it works

```
webcam frame → MediaPipe Hands → 21 3D landmarks → normalize → classifier → smoothed letter
```

- **Python 3.13 ready.** Uses MediaPipe's Tasks API (`HandLandmarker`). The hand model downloads automatically on first run.
- **Landmarks, not pixels.** MediaPipe reduces each frame to 21 (x, y, z) hand points. That makes the model small, fast and less sensitive to background or skin tone than a raw image CNN.
- **Normalization.** Points are centered on the wrist, scaled to unit size and left hands are mirrored, so the model learns hand *shape*.
- **Honest evaluation.** Test sets hold out entire recording sessions. Random frame-level splits leak near-duplicate frames and inflate accuracy.
- **Cross-dataset evaluation.** Models are trained on the public [Kaggle ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) dataset, then tested on webcam recordings of a signer the model has never seen, to measure how well it generalizes to a new person and setup.
- **Scope.** The 24 static letters. J and Z involve motion (see the roadmap).

## Quickstart

```bash
# Python 3.13 (3.10+ also works)
python3 -m venv .venv && source .venv/bin/activate   # Windows: python -m venv .venv  then  .venv\Scripts\activate
pip install -r requirements.txt

# 1. Import a public dataset (Kaggle ASL Alphabet, ~1 GB download, unzip it first)
python src/import_dataset.py --images ~/Downloads/archive --per-letter 400

# 2. Record yourself: 3 rounds of all 24 letters, varying lighting/distance each round
python src/collect_data.py --letter A --samples 200

# 3. Compare models, run the ablation study, save the best model
python src/train.py

# 4. Run the live demo
python src/app.py

# Tests
pytest
```

## Results

**Data:** 7,696 landmark samples extracted from the Kaggle ASL Alphabet dataset (one signer) + 14,400 samples I recorded on my webcam (3 sessions × 24 letters, varied lighting, distance and angle). All numbers are macro-F1 on held-out *sessions*, never random frames.

**Test sets**
- **Public test**: held-out chunks of the Kaggle data.
- **Unseen signer**: trained on Kaggle only, tested on all of my recordings.
- **Leave-one-round-out**: trained on Kaggle + 2 of my 3 recording rounds, tested on the third; averaged over all three rounds.

### 1. Model comparison

| Model | Public test | Unseen signer | Leave-one-round-out |
|---|---|---|---|
| kNN (baseline) | 0.927 | 0.246 | 0.790 |
| **Logistic regression** | 0.938 | **0.455** | **0.909** |
| Random forest | 0.937 | 0.315 | 0.797 |
| MLP | **0.955** | 0.418 | 0.894 |

### 2. Ablation (logistic regression)

| Change | Public test | Unseen signer | Leave-one-round-out |
|---|---|---|---|
| Baseline (normalized landmarks) | 0.938 | 0.455 | 0.909 |
| + mirror augmentation | 0.935 | 0.472 | 0.906 |
| + small rotation augmentation (±10°) | 0.944 | 0.470 | 0.904 |
| − depth (z) coordinate | 0.939 | 0.469 | 0.889 |
| **+ hand-shape features** | **0.956** | 0.460 | **0.931** |

Hand-shape features = fingertip-to-fingertip distances, thumb-tip-to-knuckle distances, finger-joint bend angles, palm and index-finger direction. The final model (logistic regression + hand-shape features, trained on all 22,096 samples) is what `app.py` runs.

### Key findings

1. **Public accuracy doesn't predict real-world accuracy.** All four models score 0.93–0.96 on public data but 0.25–0.46 on a new signer. kNN, which memorizes training examples, collapses the most.
2. **A little in-domain data beats every tweak.** Adding two short recording sessions of the target signer raised macro-F1 from 0.455 to 0.909. No augmentation came close.
3. **Engineered hand-shape features helped most** (+2.2 points), consistent with the error analysis: the failing letters differ by thumb placement and finger spacing, which these features measure directly.
4. **Some hypotheses were ruled out.** Mirror augmentation didn't help, so the gap isn't a left/right flip between datasets; it reflects real differences in how two people form the handshapes. Removing depth slightly hurt, so MediaPipe's z estimate carries useful signal.
5. **Simpler generalizes better.** The MLP wins on public data, but logistic regression wins on the new signer.

*Caveat:* with 3 recording rounds from one person, differences of 1–2 points are within noise. Results from more signers would make these conclusions much stronger.

### Error analysis

Trained on public data only, results on my recordings were all-or-nothing per letter (each session's frames are near-identical): 13 of 24 letters were recognized almost perfectly and 11 failed. The failures fall into three groups:
- **Fist letters that differ only by thumb placement:** M, N and T were misread as E or A. The thumb is partly hidden, so its landmarks are the noisiest.
- **Letters defined by hand orientation:** G, P and Q are sensitive to camera-angle differences between datasets.
- **Subtle finger differences:** U was read as V (finger spacing), F as B, C as D and D as L.
 
![Confusion matrix of the final model](reports/confusion_matrix.png)

**After adding my own data and hand-shape features** (final model, leave-one-round-out), 20 of 24 letters reach ≥92%, including M, N and T, which previously failed completely. The remaining errors are concentrated in one family:
- **U / V / R** (U: 50% correct, confused with R and V; V: 67%, confused with U). All three raise the index and middle fingers and differ only by spacing or crossing, which shows up as small changes in fingertip landmarks.
- **P → K** (67%). The same handshape as K, pointed downward; orientation remains the weak spot.
- **F → B** (84%, up from 0%).

The 67%/33% splits mean one of the three recording rounds failed entirely for that letter, so per-session conditions (camera angle, how the sign was formed that day) matter as much as the model. Next ideas: a finger-crossing feature to separate R from U, and more sessions for these letters.

## Roadmap

- [x] **v1** Static letters with sklearn models, cross-dataset evaluation, ablation study
- [ ] **v2** More signers: record friends to measure generalization across several people, not just one
- [ ] **v3** Rebuild the classifier in PyTorch and compare
- [ ] **v4** J and Z with a sequence model (LSTM or 1D-CNN over landmark sequences)
- [ ] **v5** Spell words: letter buffer, debounce, autocomplete
- [ ] **v6** Browser demo (MediaPipe JS + ONNX model) so anyone can try it with no install

## Limitations & ethics

Fingerspelling is a small part of ASL, which has its own grammar and relies on facial expressions and movement. This project is a technical exercise in hand-pose classification, not a translator. Feedback from Deaf signers is the best way to improve it.
