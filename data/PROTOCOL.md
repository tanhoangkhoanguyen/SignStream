# Recording protocol (self-recorded data)

Fixed before recording so all takes are comparable.

## Labels

Folder name = label. 13 classes, all from Jujutsu Kaisen.

| Label                         | Technique                          |
|-------------------------------|------------------------------------|
| `unlimited_void`              | Gojo, domain expansion             |
| `malevolent_shrine`           | Sukuna, domain expansion           |
| `chimera_shadow_garden`       | Megumi, domain expansion           |
| `coffin_of_the_iron_mountain` | Jogo, domain expansion             |
| `divine_dogs`                 | Megumi, summon                     |
| `nue`                         | Megumi, summon                     |
| `mahoraga`                    | Megumi, summon                     |
| `uro`                         | Part of combo `triple_domain`      |
| `ishigori`                    | Part of combo `triple_domain`      |
| `yuta`                        | Part of combo `triple_domain`      |
| `mahito_upper`                | Part of combo `self_embodiment`    |
| `mahito_lower`                | Part of combo `self_embodiment`    |
| `idle`                        | Not a sign, see below              |

Form each sign the same way every time. `unlimited_void` uses the right hand
only; every other sign uses both hands.

### Combos

A combo fires when all its signs appear, in any order, by one person in
sequence or several people at once, with no other sign in between. Combo
parts never fire on their own. The model only learns single signs; combos are
decoder rules.

| Combo             | Signs                            |
|-------------------|----------------------------------|
| `triple_domain`   | `uro` + `ishigori` + `yuta`      |
| `self_embodiment` | `mahito_upper` + `mahito_lower`  |

### `idle`

Anything that is **not** one of the signs above:
1. Hands visible but relaxed (resting at chest, scratching face, adjusting hair)
2. Hands down, out of frame or at the bottom edge
3. Random motion (waving, reaching, half-formed signs, moving between signs)

Without idle, the model always predicts some sign.

## Take

One run of `record.py` = one take = one person, one label.

- **Format:** 640x480 @ 30 fps, lossless HuffYUV (fixed by `record.py`).
- **Countdown:** 10 s to form the sign (not recorded).
- **Length:** N seconds, set with `--seconds`.
- **Content:** hold the sign for the whole take while turning the torso (up to
  ±60°), changing distance and hand height. Every frame gets the take's label.
- **Framing:** waist up, centered, ~1 m from the camera.

Discard a take if it shows the wrong sign. Frames where the sign's hands are
missing are dropped at cleaning (Phase 2), so a take need not be perfect.

## Setting

One setting for all takes: same room, lighting, background and clothes. The
goal is to show the signs can be recognized well in one setting; results do
not claim to hold in other settings.

Recording can span several sittings. Use `--session s1` every time; numbering
continues where it stopped.

## Files

```
data/raw/self/<label>/<session>_<idx>.mkv      e.g. data/raw/self/nue/s1_007.mkv
```

`idx` is 3-digit, zero-padded, per label and session. Videos stay local (never
pushed) and are deleted once the extraction benchmarks are done.

## Setting log

| Dates | Lighting | Clothes | Background | Takes | Notes |
|-------|----------|---------|------------|-------|-------|
|       |          |         |            |       |       |

## Known risks

- **Interlocked fingers:** the hand landmark model may lose a hand or mix up
  fingers. Check the detection rate per label after extraction (Phase 2).
- **Low light:** webcams often drop FPS in dim light. `record.py` drops
  takes below 28 fps.
- **Turned body:** one camera sees no depth, so at large angles "hands slightly
  apart" can look like "hands touching". Check the confusion matrix for such pairs.
