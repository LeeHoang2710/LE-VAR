# Sketch, match, paint: image editing with a next-scale model

Code: `infinity/models/simple_edit.py`. Nothing is trained. The only model is Infinity-2B.

**Input:** image, mask of the object, source prompt, target prompt, `retain_object`. **Output:** the edited image.

## 1. The idea

The model draws a picture in 13 scales. The rough scales hold the place, the pose and the main colour. The fine scales
hold fur, face and texture. An edit is therefore a choice: **where does the shape come from, and where does the look
come from?** The sketch below is a rough picture that the model draws from the target prompt.

| kind of edit | shape | look | example |
|---|---|---|---|
| same object, new pose (`retain_object = True`) | sketch | source | the dog sits down |
| new object (`retain_object = False`) | source | sketch | the tennis ball becomes a tomato |
| new part (`retain_object = False`, nothing disappears) | sketch | sketch | the cat gets a hat |

An edit is a **new part** if every word of the source prompt still stands in the target prompt ("a horse" and "a horse
with a saddle"). Then nothing has to be removed. If the mask is the background, the edit counts as a new object.

All kinds have the same three steps.

| step | new pose | new object | new part |
|---|---|---|---|
| 1. Sketch | the prompt draws the object in the new pose | the prompt draws the new object | the prompt draws the picture with the new part |
| 2. Match | every part of the sketch finds the same part of the source object | the source object gets the colours of the sketch | the new part is cut out and put on the source |
| 3. Paint | copy the rough scales, draw the rest, read the matched source parts | copy the rough scales, draw the rest | copy the rough scales, draw the rest |

## 2. The one drawing step

`draw(canvas, area, prompt, copied)` is used for every sketch and every painting.

1. The first `copied` scales are taken from the canvas.
2. The prompt draws the other scales, only inside `area`.
3. Outside `area`, every scale goes back to the canvas. The original pixels are put back at the end.

In formulas: $r_k$ are the bits of scale $k$, $e(\cdot)$ is their code, $\uparrow$ enlarges to the finest grid,
$\downarrow$ shrinks to the grid of scale $k$, and $c$ is the number of copied scales. The picture after scale $k$ is

$$F_k = F_{k-1} + \uparrow e(r_k)$$

$$r_k = \begin{cases} r_k^{\text{canvas}} & k \le c \\ \text{sampled from } p(r_k \mid F_{k-1}, \text{prompt}) & k > c, \text{ inside the area} \\
\text{sign}\big(\downarrow(F^{\text{canvas}} - F_{k-1})\big) & k > c, \text{ outside the area} \end{cases}$$

## 3. Same object, new pose

**Sketch.** Copy $c = 2$ rough scales of the source and let the prompt draw up to scale 10. The area is the mask, made
larger by 6 % of the picture, so that a leg or a wing may leave the old outline.

**Match.** Cut the object out of the sketch: these are the places that read the object word in cross-attention. Give it
the mean and the spread of the source colours, and put it on the scene without the old object. Parts of the cut-out that lie
outside the area are dropped. Then compare the features
of block 8 at scale 10 (32 x 32 cells). For a sketch cell $i$ and a source cell $j$:

$$m(i) = \arg\max_j \; \cos\big(\bar f_i, \bar g_j\big)$$

$\bar f_i$ and $\bar g_j$ hold the features of a cell together with its 8 neighbours. A match is **sure** if the search
from the source back to the sketch ends at most 1.5 cells away from $i$. An eye finds the eye, a leg finds the leg.

**Place.** The object keeps its size: its width and height are divided by one factor, so that it covers as much of the
picture as the source object,

$$\text{factor} = \sqrt{|\text{sketched object}| \, / \, |\text{mask}|} \quad \text{(kept between 0.8 and 1.6)}$$

Then it is moved so that the middle of its sure matches lies on the middle of their source parts. After that the match is
repeated once.

**Paint.** Copy 4 rough scales of this picture and let the prompt draw the rest. The area is the object together with the place
where the old object stood, so that the ground behind the old object is drawn again, too. The source runs along as one more row in
the same pass. From scale 5 on, a sure cell takes 70 % of its self-attention **value** from its matched source part:

$$v_i \leftarrow (1-\lambda)\, v_i + \lambda\, v^{\text{source}}_{m(i)}, \qquad \lambda = 0.7$$

Queries and keys stay as they are. They decide *where* to look, so the new pose is kept. The values decide *what* is
seen there, so the look comes from the source.

## 4. New object, and new part

**New object.** The sketch copies only scale 1 and draws the new object in the mask. Then the source object gets the colours
of the sketched object: a yellow-green tennis ball becomes a red ball. The rough scales also carry the old colour, so
without this step the tomato stays green. At last, $c = 3$ rough scales of this picture are copied and the prompt draws the
rest.

**New part.** A hat has no shape in the source, so the sketch must give it. The sketch copies $c = 2$ scales. The new part is
cut out of it (the places that read its words) and put on the source picture. Then 4 rough scales are copied and the prompt
draws the rest, only around the new part. Everything else stays as it is.

## 5. Does the edit show?

The model scores the result itself: how much better does it fit the target prompt than the source prompt, compared with
the source picture? $\ell(x \mid t)$ is the mean log-probability of the bits of a cell of picture $x$ under prompt $t$:

$$d(x) = \ell(x \mid \text{target}) - \ell(x \mid \text{source}), \qquad
s = 1000 \cdot \operatorname{mean}_{\text{top 5 \% of the cells}} \big( d(\text{result}) - d(\text{source picture}) \big)$$

All steps are done twice, the second time with **one scale less copied**. Copying less makes the edit stronger but costs
identity. So the second result is used only for a clear gain: $s_2 \ge 2.5\, s_1$ and $s_2 \ge 24$. Otherwise the first result
is used.

## 6. Fixed numbers, the same for every image

| number | value | meaning |
|---|---|---|
| copied scales, new pose and new part | 2 (second try 1) | how much of the source layout the sketch keeps |
| copied scales, new object | 3 (second try 2) | how much of the source shape the result keeps |
| `PAINT` | 4 | copied scales when a cut-out object is painted onto the scene |
| `SKETCH` | 10 | last scale of the sketch |
| `PART_BLOCK`, `PART_SCALE` | 8, 10 | where the features tell the parts of an object |
| `LOOK_FROM`, `LOOK` | 5, 0.7 | from which scale on, and how much of the values comes from the source |
| `VISIBLE`, `CLEARER` | 24, 2.5 | smallest score of a visible edit; how much clearer the second result must be |

## 7. Results on IMBA

97 of the 104 cases, all with the same settings and one random seed. The 7 cases with real people were not run. "Version 2" is
our older and much longer method (`docs/TWIN_EDIT.md`). The ChatGPT pictures are only a reference; the method never sees them.

- **CLIP:** does the picture fit the target prompt?
- **LPIPS, DreamSim, RMSE:** how much changed outside the mask? An object that grows or moves out of the mask costs points.
- **Identity:** are the parts of the source object found again in the result? (DINO ViT-B/8, best match of every patch)

| cases | method | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|---|
| all (97) | version 2 | 25.27 | 30.79 | .045 | .079 | 15.39 | .647 |
| | **this method** | 25.16 | 30.56 | .051 | .083 | 17.63 | .623 |
| | ChatGPT | 26.39 | 31.07 | .179 | .106 | 23.34 | .671 |
| new pose (38) | version 2 | 24.78 | 30.44 | .058 | .119 | 18.67 | .671 |
| | **this method** | 24.55 | 30.15 | .081 | .154 | 24.72 | .645 |
| | ChatGPT | 25.72 | 30.77 | .199 | .154 | 26.31 | .693 |
| new object or part (59) | version 2 | 25.58 | 31.02 | .037 | .053 | 13.28 | .632 |
| | **this method** | 25.54 | 30.82 | .031 | .037 | 13.07 | .610 |
| | ChatGPT | 26.83 | 31.27 | .166 | .075 | 21.42 | .658 |

**What this says.** Over all cases the method is slightly behind version 2. For new objects the background is cleaner and CLIP is
the same. For new poses the scores are lower. One reason: in 14 of the 38 poses version 2 leaves the surroundings almost
untouched (LPIPS below .03) and gets identity .812, but CLIP only 24.12 (this method: 25.43). In the other 24 poses identity is
.588 for version 2 and .645 for this method, and CLIP is 25.16 and 24.05. This split uses the result of version 2 itself, so it
explains the difference but does not prove an advantage.

**Development and held-out cases.** The settings were chosen on 39 cases. On the other 58 cases the scores are CLIP 25.05 (version
2: 25.05), LPIPS .052 (.046) and identity .623 (.649). Some held-out poses were looked at while the method was built, so they are
not a strict test.

**Random seeds.** With three seeds on the 14 development poses, CLIP was 24.13 to 24.46, LPIPS .082 to .094 and identity .627 to
.653. Smaller differences on so few cases mean nothing.

## 8. What does each step give?

Development cases only.

| new pose (14 cases) | CLIP L/14 ↑ | LPIPS ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|
| full method | 24.24 | .082 | 23.8 | .653 |
| without reading the source parts ($\lambda = 0$) | 24.68 | .081 | 23.5 | .538 |
| without placing | 24.00 | .140 | 35.0 | .632 |
| without the source colours | 24.64 | .088 | 24.7 | .631 |

| new object or part (25 cases) | CLIP L/14 ↑ | LPIPS ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|
| full method | 25.91 | .030 | 13.8 | .607 |
| without the colours of the sketch | 25.93 | .030 | 13.7 | .635 |
| first try only | 25.71 | .031 | 13.5 | .643 |

- **Reading the matched source parts** gives most of the identity.
- **Placing** gives most of the clean background.
- **Colours, new pose:** a small gain in identity: .641 with and .621 without this step (mean of three seeds); on the 24 other
  poses .640 and .635.
- **Colours, new object:** the scores do not show a gain, but the pictures do. Without this step the tomato stays green (case 5).
- **Second try:** used in 11 of 97 cases, only once for a pose (the jumping goat, case 80). It brings the traffic jam (28), the
  bare tree (52) and the broken road (68).

## 9. Test on other pictures (PIE-Bench)

24 edits, chosen by a fixed rule before any result: all 10 animal poses and the first 14 object changes without people. The
results were judged by eye by the AI assistant that also built the method. This is a first check, not a user study.

- **New object:** about 11 of 14 are good. Failed: sharks instead of fish, a dog on a roof, a frog in a bowl.
- **New pose:** 4 of 10 are good. In 4 of the other cases the mask is the whole picture or only a part of the animal. After the
  first look at these poses the cut-out was limited to the surroundings of the mask, so they are no longer an untouched test.

## 10. Known limits

- Large changes of the body often fail: a handstand, a bear that stands up, a giraffe that eats from the ground, a horse that
  lifts its head.
- Breaking or falling objects (egg, chair) and small added things (a fish in the beak, a rider) are weak.
- The object often moves a little, even if only the eyes should close.
- The method needs a mask of the whole object, not of a part.
- Two animals can mix (a cat's face on a goat-like body, case 79).
