# Draw it in the photo: image editing with a next-scale model

Code: `infinity/models/simple_edit.py`. Nothing is trained. Infinity-2B draws. Two frozen networks only look: SAM 2.1 (where is a thing?)
and DINO ViT-B/8 (which part is this?).

**Input:** photo, mask of the object or the place, source prompt, target prompt, `retain_object`. **Output:** the edited photo.

## 1. The idea

An edit looks unreal when things are cut out, resized and pasted: the size, the ground, the shadow and the light do not fit. So we never
ask "how do I paste the new object into the photo?". **We let the model draw the edit inside the real photo**, and then we help it with the
only thing it cannot know: what exactly this dog looks like.

A next-scale model makes this easy. It draws a picture in 13 scales, from 1 x 1 to 64 x 64 cells. The first scales hold place, pose and main
colour, the last ones fur and texture. "How much of the photo stays" is therefore not a weight or a loss. It is a **number of scales that are
copied**, and it can be another number at every place: 13 = this place stays as it is, 1 = only the main colours stay.

The method has five steps, and each one answers one question:

| step | question | answer |
|---|---|---|
| 1. Sketch | How can the edit look **in this photo**? | the model draws it there several times, free at the old place, bound to the photo further away |
| 2. Choose | Which sketch shows the edit, and changes the least? | the most careful one in which the edit is clearly visible |
| 3. Join | Which part of the sketch is needed? | the object with its shadow, up to the line where sketch and photo look the same; a moved object enters an empty stage |
| 4. Identity | What does **this** object look like? | its colours and its real coat are moved onto the new pose, part by part |
| 5. Paint | How do we get one picture, not a collage? | the model paints the changed region once more in one piece, and looks at the photo while it paints |

Three kinds of edits use the same steps:

| | the object stays the same one and moves | something new replaces the object, or is added | the scene around the object is new |
|---|---|---|---|
| examples | the dog jumps, the cat turns around | a tomato for a ball, a hat on the cat | the horse now runs on grass |
| sketches | the whole object is drawn in the new pose | the new thing is drawn at the old place | the scene is drawn, the object stays |
| step 4 | yes | no: there is no identity to keep | no: the real object is not touched |

Which kind it is follows from the input: `retain_object`, the words that differ in the two prompts, and whether the mask covers the background.

## 2. The one drawing step

`draw(canvas, c, prompt)` with a map $c(x)$ of copied scales. $r_k$ are the bits of scale $k$, $e(\cdot)$ is their code, $\uparrow$ enlarges
to the finest grid and $\downarrow$ shrinks to the grid of scale $k$. The picture after scale $k$ is $F_k = F_{k-1} + \uparrow e(r_k)$ with

$$r_k(x) = \begin{cases} r_k^{\text{canvas}}(x) & k \le \min c \\ \text{sampled from } p(r_k \mid F_{k-1}, \text{prompt}) & k > c(x) \\
\text{sign}\big(\downarrow(F^{\text{canvas}} - F_{k-1})\big)(x) & \text{else} \end{cases}$$

The last line makes a map possible: where a place has to stay, it takes the bits that lead **back to the canvas** from where the picture is now.
Every picture of the method, a sketch or the final one, is made by this one step with another map.

## 3. Step 1: sketch, in the photo

The new pose needs room outside the mask (a tail, a jump), but the photo should stay. Both are true at once if the freedom fades with the distance.
Let $d(x)$ be the distance of a place to the mask, $A$ the area of the mask, and $c$ the number of scales that are copied at the old place:

$$c(x) = \min\Big(13,\; c + (13 - c)\, \frac{d(x)}{\rho \sqrt A}\Big)$$

In words: at the old place only the first $c$ scales stay. The further away, the more is kept, and from $\rho$ object sizes on everything. So the model
always sees the real place. It draws the dog there standing on the real grass, **with its shadow**, and nearly in the right size. ($\rho$ = 0.7 for a new pose, twice as much for the freest sketches with $c$ = 1, and 0.35 for a new thing, which needs less room.)

- **New pose:** 16 sketches, $c$ = 5, 4 (2 each) and 3, 2, 1 (4 each). Closing the eyes needs only the careful ones, a jump needs the free ones.
- **New thing:** 4 free sketches ($c$ = 2), then 4 careful ones ($c$ = 3).
- **New scene:** the map is turned around: 13 on the object, $c$ = 1 everywhere else (4 sketches). The words of the object are taken out of the prompt,
  else the model draws a second horse next to the real one. The model itself shows which words these are: it reads them in the photo inside the object
  (cross-attention).

**One trap, and its cure.** The first scales also hold the main colour. A careful sketch of "orange juice" in a glass of milk stays white. So the free
sketches come first. The clearest one shows the colour of the new thing (the mean colour where the new words are read most clearly). The old object
is brought to this colour, its shape and light stay, and the careful sketches start from there.

**Which part of the mask?** "A glass vase of pink flowers" becomes "a glass vase of red roses": only the flowers are replaced. The lost words ("pink
flowers") and the other ones ("glass vase") are read at different places of the photo. If both have a part of the mask for themselves, only the part
of the lost words is edited.

## 4. Step 2: choose

The model itself answers how clearly a sketch shows the edit. $\ell(x \mid t)$ is the mean log-probability of the bits of every cell of
picture $x$ under the prompt $t$:

$$d(x) = \ell(x \mid \text{target}) - \ell(x \mid \text{source}), \qquad
\text{clear}(x) = 1000 \cdot \operatorname{mean}_{\text{top 5 \% of the cells}} \big( d(x) - d(\text{photo}) \big)$$

Words that both prompts share cancel out. Only the edit counts.

A clear sketch can still be useless, so the score is multiplied by a second number, fits: does the thing belong here?

- **The same animal?** (new pose) Every part of the real object looks for its most similar part in the sketch, and the other way round (DINO). fits is the mean
  similarity. A distorted body or another breed finds worse partners.
- **The same place?** (new thing) fits is the share of the old place that the new thing fills: no small tomato on a long stalk.
- **Complete?** fits is 0 if the picture cuts off the moved object or the added thing.

$$\text{good}(x) = \max(\text{clear}(x) - 10,\, 0) \cdot \text{fits}(x)$$

A score of 10 is only noise, so it is subtracted first.

**The rule: take the most careful level where the edit is visible, and there the best sketch.** Visible means: at least two thirds as good as the best
sketch of all. Careful levels keep more of the photo, so this rule changes as little as possible. If no sketch shows the edit at all, the most
careful one is used, so that at least nothing is lost.

One last check, for a new pose:

- The object must not be there twice. Its name ("goat", "cat": the words that are read by far most strongly inside it) is read in the sketch as well. If something
  with this name stands beside the object, a third animal, the sketch is dropped and the next one is taken.

## 5. Step 3: join

The sketch shows the whole scene again, and it is nearly the real one. We need only the object with everything that belongs to it: shadow, ground, splashing
water. Where does the edit end? **At the line where sketch and photo look the same anyway.** There nobody can see the change.

$a$ is the photo and $b$ the sketch on a grid of 128 x 128 cells, $\delta = |a - b|$. The region $R$ must hold the old place and the new object, and it
minimizes

$$\sum_{(p,q) \in \partial R} \big(\delta_p + \delta_q\big) \;+\; \lambda \sum_{p \in R} \delta_p$$

The first sum is the visibility of the line. The second one is the price of changed ground: what does not have to change, should not. This is a minimum cut
and is solved exactly (as in image quilting and graph-cut textures).

- **Light.** The sketch may be a little darker or warmer. Outside the region both pictures show the same ground, so the difference can be
  measured there. It goes on smoothly into the region (Laplace's equation, the idea of Poisson image editing). Large differences are things and shadows, not
  light: they count little.
- **A moved object enters an empty stage.** The sketch of a new pose also draws the ground again, a little differently from the real one. So the old object is
  first taken out of the photo: its place is filled with patches of the photo itself (no network, as in PatchMatch). This is the empty stage.
- **It has its real size.** The model likes large animals. But the dog did not come nearer, so it must be as large as before. How much larger was it drawn? Two
  parts of its body, for example eye and ear, are further apart in the sketch than in the photo. The median of this ratio over all matched pairs that are
  near each other is the size $z$. The sketch is resized by $z$ around the middle of the old ground line, so the feet stay on the ground. Nothing is done if
  $z$ is within 5 % of 1, or if the picture cuts the object off (then its real size is not known).
- **Its shadow fades out.** Around the new pose the ground of the sketch is used, because its shadow is there. Its share falls from 1 at the object to 0 at a
  distance of 6 cells, where the empty stage is seen alone. So the shadow has no hard edge.
- **Something is added** (a hat, a cup, a rider): only the new thing is cut out of the sketch. It is put next to the same parts of the real object (the cup at
  the paw, DINO knows where the paw is). **The real object stays as it is**, only a strip of 3 cells around the new thing may change, for its shadow.
- **The mask is only a place** (above the cat's head): nothing outside the mask changes, except under the new thing.
- **A new scene:** everything is taken from the sketch, and the real object stands in front.

## 6. Step 4: identity (only if the object stays the same one)

The sketch shows *a* dog in the right pose. We need *this* dog.

**Which part is which?** SAM 2 follows the object from the photo into the sketch, as if they were two pictures of one film. DINO gives one vector for
each of 64 x 64 parts in a close-up. A sketch part $i$ and a photo part $j$ are compared alone and together with their 3 x 3 and 5 x 5 neighbours:

$$s_{ij} = \tfrac13 \big[ \cos(f_i, g_j) + \cos(f_i^{3}, g_j^{3}) + \cos(f_i^{5}, g_j^{5}) \big]$$

**Colours.** Every neighbourhood of the drawing gets the mean colour and the contrast of the photo parts that belong to it (the classic
colour transfer of Reinhard et al., for every neighbourhood alone).

**The real coat.** Around every place the best shift, turn and resize is fitted to the matches that hold in both directions (moving least squares, Schaefer et al.).
The pixel at $x$ becomes the real pixel of the photo at $T_x(x)$. So stripes, spots and a collar are not invented, they are moved. This is used only where the
matches agree.

**Not where it would undo the edit.** A sleeping cat must not get the open eyes of the photo. The score of step 2 finds these places: here the real coat takes
away more than a fifth of the edit. There the drawing stays, in the colours of the photo.

The moved coat is **only a hint** on the canvas. It is not the result. If it were kept as it is, the picture would look like a collage again.

## 7. Step 5: paint, and look at the photo

The model paints the region once more, in one piece. The map says how much the canvas is trusted:

| place | copied scales | so |
|---|---|---|
| outside the region | 13 (all) | these are the pixels of the photo |
| the ground inside the region | 10 | only the finest texture is new, which a sketch does not have |
| the object | 8 | place, pose and colours stay; fur, face and edges are drawn freshly and in one piece |

**How does it know the fur of this dog?** It looks at it. The model also reads the photo. In self-attention, every place asks with its query (what am I?),
compares with keys and collects values (what does it look like?). Queries and keys stay as they are, so the new pose stays. But at a place $x$ of the object, whose coat
comes from $T_x(x)$ in the photo, the value is mostly taken from there:

$$V_k(x) \leftarrow (1 - \gamma)\, V_k(x) + \gamma\, V_k^{\text{photo}}(T_x(x)), \qquad k = 9, 10, 11, \quad \gamma = 0.85$$

These are the scales of pattern and fur. The last two scales are free, so the eyes and the edges stay sharp.

Painting can shift the colours a little. The means over $\pm 3$ cells are set back to those of the canvas, for the object and for the ground alone.

## 8. Fixed numbers, the same for every image

| number | value | meaning |
|---|---|---|
| `POSES`; `FIRST`, `THEN`; `SCENE` | 5, 4, 3, 2, 1 (2, 2, 4, 4, 4 sketches); 2, 3 (4 each); 1 (4) | copied scales of the sketches |
| `ROOM` | 0.7; 0.35 | $\rho$: how far from the old place a new pose, a new thing may reach (double for $c$ = 1) |
| `SKETCH` | 10 | scales of a sketch: enough to see everything |
| `GUIDE` | 4 | how strongly a drawing follows the prompt |
| `VISIBLE`, `NOISE` | 2/3; 10 | the edit is visible: compared with the best sketch; the score that is only noise |
| `AREA` | 0.15 | $\lambda$: the price of changed ground |
| `BODY`, `EARTH` | 8, 10 | copied scales of the last painting |
| `LOOK`, `LOOK_AT` | 0.85; 9, 10, 11 | $\gamma$, and the scales at which the model looks at the photo |
| `REACH`, `ENOUGH`, `FITS`; `LOSS` | 1.5, 3, 5; 2; 2; 1/5 | moving the coat: how far matches count, how many, how exact; how much of the edit it may take away |
| `HALF`, `MOST` | 1/2, 80 % | every "half" and every "nearly all" |
| `THIN`, `NEAR`, `WIDE` | 0.5, 1.5, 3 cells | the widths of all strips, soft borders and means (1 cell = 1/64 of the picture) |

Small helpers with their own limits (crumbs of masks, clicks of SAM) are written next to the code that uses them.

## 9. Results on IMBA

97 of the 104 cases, all with the same settings and one random seed. The 7 cases with real people were not run. "Version 2" is our
older and much longer method (`docs/TWIN_EDIT.md`). "Before" is final26, the version of 2 January 2027, morning (commit 81fe232). The ChatGPT
pictures are only a reference; the method never sees them.

- **CLIP:** does the picture fit the target prompt?
- **LPIPS, DreamSim, RMSE:** how much changed outside the mask? An object that grows or moves out of the mask costs points.
- **Identity:** are the parts of the source object found again in the result? (DINO ViT-B/8, best match of every patch.) The method itself
  uses DINO to move the coat and to choose a sketch, so this number is not fully independent.

**All, 97 cases**

| | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| Source, not edited | 21.27 | 27.39 | 0.000 | 0.000 | 0.00 | 1.000 |
| Old method (version 2) | 25.27 | 30.79 | **0.045** | **0.079** | **15.39** | **0.647** |
| Version before (final26) | **25.86** | **31.08** | 0.078 | 0.118 | 22.52 | 0.619 |
| New method | 25.43 | 31.01 | 0.090 | 0.132 | 23.74 | 0.640 |
| ChatGPT (reference) | 26.39 | 31.07 | 0.179 | 0.106 | 23.34 | 0.671 |

**Same object, new pose, 38 cases**

| | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| Source, not edited | 22.06 | 28.02 | 0.000 | 0.000 | 0.00 | 1.000 |
| Old method (version 2) | 24.78 | 30.44 | **0.058** | **0.119** | **18.67** | **0.671** |
| Version before (final26) | **25.51** | **30.88** | 0.113 | 0.182 | 29.72 | 0.587 |
| New method | 24.44 | 30.47 | 0.117 | 0.185 | 28.42 | 0.643 |
| ChatGPT (reference) | 25.72 | 30.77 | 0.199 | 0.154 | 26.31 | 0.693 |

**New object, 59 cases**

| | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| Source, not edited | 20.76 | 26.99 | 0.000 | 0.000 | 0.00 | 1.000 |
| Old method (version 2) | 25.58 | 31.02 | **0.037** | **0.053** | **13.28** | 0.632 |
| Version before (final26) | **26.08** | 31.21 | 0.055 | 0.077 | 17.88 | **0.640** |
| New method | 26.07 | **31.36** | 0.073 | 0.097 | 20.73 | 0.637 |
| ChatGPT (reference) | 26.83 | 31.27 | 0.166 | 0.075 | 21.42 | 0.658 |

(Bold: the best of our methods.)

**What the numbers say.** The result is mixed.

- Better than before: identity in new poses (0.587 to 0.643) and CLIP B/16 for new objects (31.21 to 31.36).
- Worse than before: CLIP L/14 for new poses (25.51 to 24.44). Two rules (the same animal; the most careful sketch) make the choice more careful,
  and then the action is sometimes missing. The background also changes a little more (LPIPS 0.078 to 0.090), still half as much as in the ChatGPT pictures (0.179).
- Version 2 still changes the background least and has the highest identity of our methods, because it often changes very little at all.
- How near are the results to the ChatGPT pictures (whole picture, DreamSim distance, lower is nearer)? All: 0.173, before 0.173, source photo 0.188. New
  poses: 0.156, before 0.164. But there even the unchanged source photo has 0.147, so this number says little about poses. New objects: 0.184, before 0.179, source 0.215.

**By eye.** The AI assistant that built the method looked at all 97 results and read the full prompt of each one. "Good" means: the edit is
there and no clear defect is visible at this size. This is one opinion, not a user study, and not blind.

| cases | good | partly good | failed | before |
|---|---|---|---|---|
| same object, new pose (38) | 17 | 10 | 11 | 18 / 12 / 8 |
| something new (59) | 33 | 18 | 8 | 31 / 21 / 7 |
| all (97) | 50 | 28 | 19 | 49 / 33 / 15 |

- Good: 0, 1, 3, 4, 5, 6, 13, 14, 15, 16, 17, 19, 20, 21, 22, 33, 34, 38, 39, 40, 41, 42, 43, 44, 49, 53, 54, 55, 56, 57, 58, 60, 62, 66, 67, 69, 71, 72, 74, 85, 86, 88, 90, 91, 92, 94, 95, 96, 98, 102.
- Partly: 7, 10, 18, 23, 24, 25, 28, 32, 36, 37, 48, 51, 52, 59, 61, 63, 64, 68, 75, 76, 80, 81, 82, 83, 89, 93, 97, 99.
- Failed: 2, 8, 9, 11, 12, 27, 35, 45, 46, 47, 50, 65, 70, 73, 77, 79, 84, 87, 103.
- Side by side with the version before: better in 32 cases, about equal in 46, worse in 19 (7, 9, 10, 12, 18, 23, 24, 25, 36, 37, 52, 61, 63, 75, 79, 84, 92, 97, 99).

**Not a blind test.** All 97 cases were looked at while the method was built, and some rules were chosen because of some of them. With another
random seed single pictures will be different.

## 10. Cost

On one RTX 5090 that other jobs used at the same time: about 80 to 90 s for a new pose, 40 s for a new object and 20 s for a new scene, with 13 GB of GPU memory.

## 11. Known limits

- **Large new poses.** If no sketch shows the action, no later step can add it: the bear does not stand up (84), the flamingo does not sit (47), the elephant does not stand on two legs (87).
- **Sometimes too careful.** A freer sketch shows the action better, but a more careful one is chosen (61, 37). With the limit 80 % instead of two
  thirds 1, 37 and 61 get better, but 42, 33, 39, 92 and 4 get worse. So it was not changed.
- **Broken or changed things:** a cracked egg, a sawed chair, a peeled banana, a closed book are not drawn by the model (73, 46, 50, 27).
- **The empty stage** is made of patches. On a regular pattern (the fence in 99) they can be seen.
- **Tested and left out:** sketches from a "step back" with more room around the animal. They helped in 9 and 61, but brought their own
  branch and a visible rectangle into 8 and 11.

