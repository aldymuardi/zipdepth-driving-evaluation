# Labelling of the point pairs

The labels are a human reference for one question: **which of two points is nearer to the camera?** All labels were completed before a depth model was run on the test clips.

## Data

There are 10 frames per clip and 5 pairs per frame, 150 pairs in total. The frames have a fixed spacing, except for TEST01, where only one frame was taken from the part in which the car stands still.

- 102 pairs compare two road users. The other 48 include another object, such as a sign or the road surface.
- Points on vehicles were placed near the centre of the object with the help of a segmentation model (YOLO26x-seg). Other points were placed by hand. No depth model was used.
- The pairs were prepared with AI assistance. The order of points A and B was randomised.

## Rules

1. Choose the point that is nearer to the camera, measured in the driving direction.
2. Judge the surface at the point, not the whole object.
3. An object that covers another object is nearer. For wheels on the road, a lower position in the image usually means a shorter distance.
4. Do not rely on the size of an object alone.
5. Choose "unsure" when no clear answer is possible.

## Rounds and final label

One person, the author, answered all pairs in three rounds, each in a new random order. The final label is the answer that was given in at least two of the three rounds.

| Clip | Same in 3 rounds | Same in 2 rounds | Used | Excluded |
|---|---|---|---|---|
| TEST01 | 38 | 8 | 46 | 4 |
| TEST02 | 42 | 7 | 49 | 1 |
| TEST03 | 42 | 5 | 47 | 3 |
| Total | 122 | 20 | **142** | 8 |

The answers in rounds 1 and 3 were the same for 125 of 150 pairs (83.3%, Cohen's kappa 0.69).

## Limitations

- All rounds were completed on the same day, within about 30 minutes. The agreement describes one person on one day, not different people or different days.
- The 8 excluded pairs are difficult cases. The accuracy on 142 pairs may therefore be slightly higher than on all pairs.
- Objects that the segmentation model did not find are less well represented.

## Columns of `data/labels.csv`

| Column | Meaning |
|---|---|
| `clip`, `frame` | Clip and frame number, starting from 0 |
| `ax`, `ay`, `bx`, `by` | Position of A and B in pixels, for 1920x1080 images |
| `object_a`, `object_b` | Object at each point |
| `pair_type` | Two road users, or a pair that includes another object |
| `round_1` to `round_3` | Answer in each round: `a`, `b` or `unsure` |
| `final_label` | Final answer; empty for excluded pairs |
| `votes` | Number of rounds with the same answer |
