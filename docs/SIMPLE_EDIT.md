# Copy what stays, draw what changes: image editing with a next-scale model

Code: `infinity/models/simple_edit.py`. Nothing is trained. Infinity-2B draws. Two frozen networks only look: SAM 2.1 (where is a thing?)
and DINO ViT-B/8 (which part is this?).

**Input:** photo, mask of the object or the place, source prompt, target prompt, `retain_object`. **Output:** the edited photo.

## 1. The idea

A next-scale model draws a picture in 13 scales, from 1 x 1 to 64 x 64 cells. The first scales hold place, pose and main colour, the last
ones fur and texture. So "how much of the photo is kept" is not a weight or a loss. It is a **number of scales that are copied**, and it can
be a different number at every place of the picture:

- 13 copied scales: this place stays exactly as it is.
- 0 copied scales: this place is drawn completely new.
- In between: the rough picture stays, the details are new.

Every drawing of the method is this one step with another map. What the map must look like depends on one question:

> **Does the object stay the same one?**

| | **A. Yes: it moves** | **B. No: something new appears** |
|---|---|---|
| examples | the dog sits down, the cat yawns, the dogs growl | a hat, pepperoni on the pizza, another car, a new background |
| where is the identity? | in the real coat, but at the wrong place: the pose is new | there is none to keep inside the mask; around it, everything must stay |
| so | **imagine, then dress:** let the model draw the new pose freely, then move the real coat onto it | **draw in place:** copy everything outside the mask completely, and draw only inside |
| what can go wrong otherwise | twisted legs (the pose is forced into the old shape), or another dog (the pose is drawn freely) | a copy-paste look, a wrong size, a wrong light |

It is branch A if `retain_object` is true, or if the two prompts differ only in what the object does ("sitting" becomes "growling"). All the
rest is branch B.

Both branches have the same four steps: **sketch, choose, compose, finish.**

## 2. The one drawing step

`draw(canvas, c, prompt)` with a map $c(x)$ of copied scales. $r_k$ are the bits of scale $k$, $e(\cdot)$ is their code, $\uparrow$ enlarges
to the finest grid and $\downarrow$ shrinks to the grid of scale $k$. The picture after scale $k$ is $F_k = F_{k-1} + \uparrow e(r_k)$ with

$$r_k(x) = \begin{cases} r_k^{\text{canvas}}(x) & k \le \min c \\ \text{sampled from } p(r_k \mid F_{k-1}, \text{prompt}) & k > c(x) \\
\text{sign}\big(\downarrow(F^{\text{canvas}} - F_{k-1})\big)(x) & \text{else} \end{cases}$$

The last line is what makes a map possible: when some places have already been drawn anew, the other places do not copy the old bits. They take the bits
that lead **back to the canvas** from where the picture is now.

## 3. Step 1: sketch

The target prompt draws 16 sketches (scales 1 to 10 are enough to see everything).

**A. It moves.** The whole picture is drawn again. 8 *careful* sketches copy the first 5, 4 or 3 scales of the photo: the same scene again. 8 *free*
ones copy only 2 or 1. They start from the photo seen from a step back (70 % of its size), so that there is room for stretched wings or a
handstand. Nothing pushes the model. That is why the poses look natural.

**B. Something new.** Outside the mask all 13 scales are copied. Inside, the first 5, 4, 3, 2 or 1. The model sees the real street while it draws the
new car, so size, direction and light fit by themselves.

**First: which part of the mask?** "A glass vase of pink flowers" becomes "a glass vase of red roses". The mask holds the vase and the flowers, but only
the flowers are replaced. The words say so: "pink flowers" is gone, "glass vase" stays. And the model shows where these words are: it reads the
photo with the source prompt (cross-attention). Where the lost words are read 1.5 times as much as the others, something disappears. If both
groups of words have such a part in the mask, only the part of the lost words is edited (small islands belong to the part around them). So the real
vase stays, and the roses are drawn into it.

**A new background has one problem.** The prompt is "a white horse running in a green field". The real horse is already there, but the model
still reads "white horse", and so it draws a second, larger one behind the real one. The cure is simple: **the words of the object are taken out of the
prompt** while the scene is sketched. The object is copied, it does not need its words. Which words are these? The model shows it in the source
photo: the cross-attention of "white", "horse" and "running" is stronger inside the horse than outside. New words never belong to the object.

## 4. Step 2: choose

The model itself answers how clearly a sketch shows the edit. $\ell(x \mid t)$ is the mean log-probability of the bits of every cell of
picture $x$ under the prompt $t$:

$$d(x) = \ell(x \mid \text{target}) - \ell(x \mid \text{source}), \qquad
\text{clear}(x) = 1000 \cdot \operatorname{mean}_{\text{top 5 \% of the cells}} \big( d(x) - d(\text{photo}) \big)$$

Words that both prompts share cancel out. Only the edit counts.

**One rule for both branches: take the most careful level where the edit is visible, and there the clearest sketch.** Visible means at least two thirds
as good as the best sketch of all, and a score of at least 24 (below this it is only noise). If the edit is visible nowhere, the model cannot draw
it; then a careful sketch is used, so that at least nothing is lost.

A clear sketch can still be useless, because the object does not fit into the photo. SAM 2 sees this. How good a sketch is, is therefore
**clear x fits**:

- **A.** fits = 1 if the whole object is in the picture, and 0 if the picture cuts it off.
- **B.** A replaced object should stand where the old one stood. So fits = the share of the old place that the new object fills. This sorts out a small
  tomato on a long stalk in the place of a large ball. (A basket that becomes a bowl is another thing for SAM 2, and it loses it. Then nothing is
  known, and fits = 1.)

**Careful only where it helps.** A careful sketch keeps more of the old object. But if only a hat is added, or the background is new, nothing of the old
object is taken from the sketch: it stays real anyway. Then there is nothing to be careful with, and simply the best sketch is used.

## 5. Step 3, branch A: dress the imagined object

**Find it.** Photo and sketch are shown to SAM 2 as if they were two pictures of one film. SAM 2 follows the object from the first into the second,
also when it turned around or lies down.

**Which part is which?** DINO gives one vector for each of 64 x 64 parts in a close-up of the object. For a sketch part $i$ and a photo part $j$

$$s_{ij} = \tfrac13 \big[ \cos(f_i, g_j) + \cos(f_i^{3}, g_j^{3}) + \cos(f_i^{5}, g_j^{5}) \big]$$

$f_i$ is the part alone (an eye finds an eye). $f_i^3$ and $f_i^5$ hold the part together with its 3 x 3 and 5 x 5 neighbours (the left
eye finds the left eye). Parts that are less than half as alike as the best ones are new: an open mouth has no partner in the photo.

**Colours.** Every neighbourhood of 7 x 7 parts of the drawing gets the mean colour $\mu$ and the contrast $\sigma$ of the photo parts that belong to it
(the classic colour transfer of Reinhard et al., 2001, but for every neighbourhood alone):

$$x' = \mu_{\text{photo}} + \frac{\sigma_{\text{photo}}}{\sigma_{\text{sketch}}}\,\big(x - \mu_{\text{sketch}}\big)$$

**The real coat.** Matches that hold in both directions are *sure*. Around every place $x$ the best shift, turn and resize is fitted to the sure matches
$p_i \to q_i$ (moving least squares, Schaefer et al., 2006). With places as complex numbers this is one line:

$$T_x(x) = \bar q + a\,(x - \bar p), \qquad
a = \frac{\sum_i w_i\, \overline{(p_i - \bar p)}\,(q_i - \bar q)}{\sum_i w_i\, |p_i - \bar p|^2}, \qquad
w_i = e^{-|x - p_i|^2 / 2\sigma^2}$$

The pixel at $x$ becomes the **real pixel** of the photo at $T_x(x)$. So stripes, spots, a collar and the eyes are not drawn again, they are moved. The
real coat is used only where the matches agree and where it comes from a part that is nearly as alike as the best one (80 %).

**Keep the edit, and the face.** Sometimes the real coat is exactly what must change: a sleeping cat must not get the open eyes of the photo.
The same score finds these places:

$$\text{undone}(i) \iff d_i(\text{sketch}) - d_i(\text{with the real coat}) > \tfrac15 \max d(\text{sketch})$$

In words: here the real coat takes the edit away. There, and 3 cells around it, the drawing stays, in the colours of the photo. In practice this is nearly
always the face. So the face is drawn in one piece and looks natural, and the body keeps the real coat. No face detector is needed.

**New things come along.** The bear shall eat a fish. The fish is no part of the bear, but the model drew it because of the new word. So when the
object may change (`retain_object` is false), the things that the new words name are cut out as well (as in branch B) and move with the object.

**Put it back.** A careful sketch already has the object at its place. The object of a free sketch gets the size at which its parts are as large as in the
photo, and stands on the same ground line. What was behind the old object? A careful sketch shows it, because it drew the whole scene; its
colours are brought to the light of the photo (below). Else the surroundings are continued (`clean_plate`).

## 6. Step 3, branch B: use only what is new

The sketch already fits into the photo. The only question is which parts of it are needed:

| what happens | what is taken from the sketch | how it is found |
|---|---|---|
| the prompt only adds something: a hat, pepperoni | only the new things; the cat under the hat and the pizza stay real | the model reads the new words in its sketch **and in the photo**. Where they are read more than before, something is new: there SAM 2 is clicked |
| an object is replaced: a tomato for a ball, roses for other flowers | the new object, and the ground where it does not stand | SAM 2 follows the object, as in branch A. If it loses it (a basket became a bowl), it is clicked where the new words are read |
| the background is new | everything but the real object | the mask |
| a change inside a place | the whole place | the mask |

- **Not every new word is a new thing.** "Filled with green water": the vase was there before, only its water changes. Then the things that can be cut out
  explain less than half of what is new, and the words simply name the thing that has changed.
- **The light of the surroundings.** Ground that was hidden behind the old object is drawn by the model, and its colour may be a little off. Around it, sketch and
  photo show the same street, so the difference can be measured there. It goes on smoothly into the gap (the idea of Poisson image editing, Pérez et al., 2003).
- **What did not change stays real.** Where a replaced object still looks the same at the same place in the same colour (the apples in another bowl), the real
  pixels come back, but not where the new words are read, and not where this would undo the edit (the rule of branch A).
- **Something is added to a whole object** (a saddle and a bridle, a rider on the elephant, a fish at the beak). The mask holds only the animal, so there is
  little room for a saddle and none for a rider. So the model first draws the whole picture, as in branch A (sketch, choose). Only the new things are cut
  out and put on the real animal, which is not touched.
  - In a *careful* sketch the same animal stands at the same place. So everything new in it fits: saddle, pad and bridle.
  - In a *free* sketch the animal has another shape. What stands outside it (the rider, the fish) is put next to the same parts of the real animal;
    DINO knows where the beak is. But things that lie on it would not fit: pepperoni would hang beside the real pizza. These are drawn in place.

## 7. Step 4: finish

Now everything stands in the photo, and this canvas is nearly right. The model draws on it once more, and the map says how much every place can be trusted:

| place | copied scales | what the model may do there |
|---|---|---|
| ground that was filled, and a strip of 1.5 cells around everything new | 6 | draw new ground, hide the seams |
| drawn parts (face, edges, new things) | 8 | draw sharp details; the shape stays |
| real coat that had to be bent (more than 1.4 times), and the rim of a real object in front of a new background | 10 | draw only the fine texture: stretched pixels no longer look like fur, and a thin tusk must not get lost |
| real pixels | 13 (all) | nothing |

Two rules keep the photo in charge. $C$ is the canvas, $P$ the painting, and $M_r$ a mean over $\pm r$ cells:

$$\text{same object} = P + M_r(C) - M_r(P), \qquad \text{ground next to the object} = C + M_3(P) - M_3(C)$$

- **On the same object the colours stay** ($r$ = 3, on bent coat $r$ = 1.5): only the details come from the painting. A new thing is free.
- **On the ground up to 3 cells around the object only the light changes**: a shadow belongs to the object, new things do not.

The two formulas are mirror images: one takes the details from the painting and the tone from the canvas, the other one the details from the photo
and the tone from the painting.

## 8. Fixed numbers, the same for every image

| number | value | meaning |
|---|---|---|
| `CAREFUL`, `FREE` | 5, 4, 3 (2, 2, 4 sketches); 2, 1 (4, 4) | copied scales of the sketches |
| `STEP` | 70 % | size of the photo after the step back |
| `SKETCH` | 10 | scales of a sketch |
| `GUIDE` | 4 | how strongly a drawing follows the prompt |
| `HALF`, `MOST` | 1/2, 80 % | every "half" and every "nearly all" in this text |
| `apart` | 1.5 | the lost words have their own part of the mask: they are read there 1.5 times as much as the others (on a tenth of it at least) |
| `VISIBLE`, `NOISE` | 2/3, 24 | the edit is visible: compared with the clearest sketch, and the smallest score |
| `REACH`, `ENOUGH`, `FITS` | 1.5, 3, 5; 2; 2 | moving the coat: $\sigma$, number of near matches, allowed error (in parts) |
| `LOSS` | 1/5 | real pixels may take away this share of the edit, not more |
| `BEND` | 1.4 | a coat that is stretched more gets a new texture |
| `GROUND`, `DRAWN`, `LATE` | 6, 8, 10 | the trust map: copied scales of the last painting |
| `THIN`, `NEAR`, `WIDE` | 0.5, 1.5, 3 cells | the only three widths: of all strips, soft borders and means (1 cell = 1/64 of the picture) |

Small helpers with their own limits (crumbs of masks, clicks of SAM) are written next to the code that uses them.

## 9. Results on IMBA

97 of the 104 cases, all with the same settings and one random seed. The 7 cases with real people were not run. "Version 2" is our
older and much longer method (`docs/TWIN_EDIT.md`). "Before" is the method of the evening of 1 January 2027
(88 finished cases; its code is not in this repository). The ChatGPT pictures are only a reference; the method never sees them.

- **CLIP:** does the picture fit the target prompt?
- **LPIPS, DreamSim, RMSE:** how much changed outside the mask? An object that grows or moves out of the mask costs points.
- **Identity:** are the parts of the source object found again in the result? (DINO ViT-B/8, best match of every patch.) The method itself
  uses DINO to move the coat, so this number is not fully independent.

**All, 97 cases**

| | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| Source, not edited | 21.27 | 27.39 | 0.000 | 0.000 | 0.00 | 1.000 |
| Old method (version 2) | 25.27 | 30.79 | **0.045** | **0.079** | **15.39** | **0.647** |
| New method | **25.86** | **31.08** | 0.078 | 0.118 | 22.52 | 0.619 |
| ChatGPT (reference) | 26.39 | 31.07 | 0.179 | 0.106 | 23.34 | 0.671 |

**Same object, new pose, 38 cases**

| | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| Source, not edited | 22.06 | 28.02 | 0.000 | 0.000 | 0.00 | 1.000 |
| Old method (version 2) | 24.78 | 30.44 | **0.058** | **0.119** | **18.67** | **0.671** |
| New method | **25.51** | **30.88** | 0.113 | 0.182 | 29.72 | 0.587 |
| ChatGPT (reference) | 25.72 | 30.77 | 0.199 | 0.154 | 26.31 | 0.693 |

**New object, 59 cases**

| | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| Source, not edited | 20.76 | 26.99 | 0.000 | 0.000 | 0.00 | 1.000 |
| Old method (version 2) | 25.58 | 31.02 | **0.037** | **0.053** | **13.28** | 0.632 |
| New method | **26.08** | **31.21** | 0.055 | 0.077 | 17.88 | **0.640** |
| ChatGPT (reference) | 26.83 | 31.27 | 0.166 | 0.075 | 21.42 | 0.658 |

**All, 88 cases that the version before also has**

| | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| Source, not edited | 21.51 | 27.58 | 0.000 | 0.000 | 0.00 | 1.000 |
| Old method (version 2) | 25.30 | 30.80 | **0.047** | **0.085** | **16.03** | **0.659** |
| Version before (1 January, evening) | **25.89** | **31.24** | 0.057 | 0.094 | 18.16 | 0.614 |
| New method | 25.88 | 31.12 | 0.081 | 0.124 | 23.27 | 0.628 |
| ChatGPT (reference) | 26.44 | 31.06 | 0.171 | 0.109 | 23.55 | 0.680 |

(Bold: the best of our methods.)

What the numbers say:

- **The prompt is followed better than with version 2** (CLIP 25.9 against 25.3, and 31.1 against 30.8). With the smaller CLIP model the value is
  the same as for the ChatGPT pictures (31.1).
- **More changes around the object than with version 2** (LPIPS 0.078 against 0.045), because objects really move and may grow out of the mask. By
  LPIPS this is still less than half of ChatGPT (0.179), by DreamSim it is a little more than ChatGPT (0.118 against 0.106).
- **The identity number is lower than with version 2** (0.62 against 0.65; ChatGPT 0.67), mostly in new poses. A part of this is that version 2 often
  leaves the animal almost as it was.
- **Against the version before** (88 cases): the same CLIP, a higher identity (0.628 against 0.614), but more changes around the object
  (LPIPS 0.081 against 0.057).

**How far from the ChatGPT picture?** (Whole pictures, only for the evaluation.)

| 97 cases | DreamSim distance ↓ | CLIP L/14 image similarity ↑ |
|---|---|---|
| Source, not edited | 0.188 | 88.4 |
| Old method (version 2) | 0.173 | 90.0 |
| New method | 0.173 | 90.4 |

For new poses alone the photo that is *not* edited is the nearest one (0.147; new method 0.164), so this measure also rewards doing nothing.

**Another random seed**, 16 cases (every sixth one), from scratch (case 72 with the rule before the last change):

| | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| seed 0 | 26.24 | 31.91 | 0.069 | 0.120 | 20.9 | 0.608 |
| seed 100 | 26.39 | 31.92 | 0.072 | 0.142 | 21.2 | 0.583 |

**By eye.** The AI assistant that built the method looked at all 97 results and read the full prompt of each one. "Good" means: the edit is
there and no clear defect is visible at this size. This is one opinion, not a user study.

| cases | good | partly good | failed |
|---|---|---|---|
| same object, new pose (38) | 18 | 12 | 8 |
| something new (59) | 31 | 21 | 7 |
| all (97) | 49 | 33 | 15 |

- New poses, partly good: 11, 12, 19, 41, 42, 44, 56, 80, 81, 82, 91, 93. Failed: 2, 8, 35, 47, 59, 77, 79, 87.
- Something new, partly good: 5, 7, 15, 18, 24, 28, 33, 39, 48, 49, 51, 64, 66, 67, 68, 71, 74, 85, 88, 89, 96. Failed: 45, 46, 50, 65, 70, 73, 103.

**Side by side with the version before** (88 cases, left and right mixed; the assistant knows both versions, so it is only half blind): in new poses the
new version is better in 19 cases, the old one in 13, equal 6. For something new the new version is better in 12, the old one in 18, equal 20. (First it
was 11 to 24. Then the rules for the vases, the bowl and the saddle were changed, and these cases were looked at again, not blind.) So branch A got
better. Branch B is easier to explain now, but its pictures are not better than before.

**Not a blind test.** All 97 cases were looked at while the method was built, and some rules were chosen because of some of them. All 97
cases were run with one random seed, 16 of them with a second one; with another seed single pictures will be different.

## 10. Cost

One case takes 65 to 170 seconds on an RTX 5090 that was shared with other programs (they used it almost completely), and 12.9 GB of GPU memory. Most of
it goes into the 16 sketches and their scores. When something is added to an object, two sets of sketches can be needed.

The pictures of this report were made from saved sketches, one step after the other. As a check, six cases (1, 15, 21, 39, 72, 98) were run from scratch
with the final code. The same sketch was chosen every time and five pictures are almost the same. Case 72 got its saddle again, but not the bridle:
the GPU does not round the same way in every run, so details can differ.

## 11. Known limits

- **What Infinity-2B cannot draw, the method cannot edit.** A flamingo with folded legs, half a pizza, a goat on the other side of the cat, a chair sawed in
  half, a peeled banana: no sketch shows it. Then a careful sketch is used, and the picture changes only a little, or the object becomes odd.
- **The face is not always the same one.** Where the edit changes the face, it is drawn. It looks natural, but it is not exactly this animal (the teddy
  bear in 57, 58 and 91). Small spots of a coat can move or get lost (the white horse in 61 and 94).
- **Real things next to the mask can be painted over**, up to 1.5 cells (the white door frame in 24).
- **Ground behind a replaced object** comes from the sketch. Sometimes it shows another scene (96).
- **Things that join from outside** are not always at the right place: the fish hangs under the beak (64), one person of the parade floats (67).
- **The same word twice.** "A cookie next to a glass of orange juice" can bring a second cookie into the mask (33).
