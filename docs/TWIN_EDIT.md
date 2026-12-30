# How much of the source can be copied? Image editing with a next-scale model, nothing trained

**Input:** image, mask, source prompt, target prompt, `retain_object`. **Output:** the edited image.
**Models:** Infinity-2B (draws) and SAM 2.1 (cuts objects out). Both are used as they are; nothing is trained.
**Code:** `infinity/models/twin_edit.py` on branch `cpam`. Results in this report: commit `8a89266`.

## 1. Summary

A next-scale model draws an image from coarse to fine in 13 scales. If the first scales are copied from the source image
and the target prompt draws the rest, one number decides the edit: **how many scales are copied.** Copy many and the
object stays itself but may not change. Copy few and it changes but is no longer the same object. Earlier versions
fixed this number by hand for each kind of edit. Here the model draws a few versions, scores each one with both
prompts, and the version that copies the most and still shows the edit is kept.

Four additions make this usable:

1. **New colour, old shape.** Copying scales also copies colour. So the source is first recoloured, then copied.
2. **Twin drafts for new poses.** A draft with the *source* prompt shows which mistakes the model makes, so they can be undone.
3. **The real coat.** Fur and texture of the real object are carried into the new picture, but not where the edit is.
4. **Checks against broken pictures:** no doubled object, no close-ups, shadow only where the object stands.

**Results on all 97 usable IMBA cases, judged by eye** (one reader, section 12):

| set | cases | good | partly | failed |
|---|---|---|---|---|
| **held-out edits (the fair number)** | **58** | **14 (24 %)** | **24 (41 %)** | **20 (34 %)** |
| development edits (used to choose the rules) | 39 | 14 | 14 | 11 |
| all | 97 | 28 (29 %) | 38 (39 %) | 31 (32 %) |

So about two of three edits show what was asked, but only about one of four is clean. New objects, hats and backgrounds work best.
Large new poses are the weakest part. **In numbers** (section 12): best LPIPS of all compared methods (0.087, CPAM-SDXL 0.118), RMSE in the upper group (21.9, CPAM-SDXL 18.9), but a weak
DreamSim (0.103, CPAM-SDXL 0.044), mostly because moved objects cover old background. The CLIP score is higher than that of AREdit (25.6 to 24.3) and close to the ChatGPT images (26.4).

## 2. Task and rules

| given | meaning |
|---|---|
| image | 1024 x 1024 pixels |
| mask | the object to edit; for a background edit, the background |
| source prompt, target prompt | what the picture shows now, and what it should show |
| `retain_object` | true: the object must stay the same one. false: it may become another one |

* The ChatGPT images are never an input. They are only used to compare results.
* No other language or vision model decides anything. All decisions come from Infinity's own probabilities, its
  attention, and simple geometry.
* Prompts follow one rule: name the object with its visible traits, say the pose in words, and for poses add "side view, full
  body" or "front view". For the held-out cases they were written before any result was seen. A compared method must get the same prompts.

**Kind of edit** (`edit_kind`), read from the prompts and `retain_object`, without looking at the image:

| kind | rule | examples |
|---|---|---|
| background | the mask is the background | cat in a green field |
| move | `retain_object` is true | dog sits, bird opens its wings, cat closes its eyes |
| replace | a word of the source prompt is missing in the target prompt | milk becomes juice, horse becomes zebra |
| change | the object is named in both prompts | door 13 becomes door 17 |
| add | the object word is new | hat, saddle, rider |

## 3. Background: how the model draws

Infinity stores an image as 13 grids of bits: 1x1, 2x2, 4x4, 6x6, 8x8, 12x12, 16x16, 20x20, 24x24, 32x32, 40x40, 48x48
and 64x64 cells, with 32 bits per cell. We number them 1 to 13. The picture is the sum of all scales, each one enlarged to
64x64 and decoded once at the end:

    F_k = F_(k-1) + enlarge( code(bits_k) )          picture = decode(F_13)

So each scale stores **what is still missing** after the scales before it. A transformer predicts the bits of scale k from the
prompt and from F_(k-1). Two facts matter for editing:

* **Coarse scales hold layout, size, pose and mean colour. Fine scales hold texture.** Changing scale 2 moves things;
  changing scale 12 changes hairs.
* The encoder turns any real picture into such bits. So a source scale can simply be copied, or measured.

## 4. The idea

| copied scales `d` | what stays | what may change |
|---|---|---|
| 4 | place, size, pose, colours: the same object | expression, texture, small parts |
| 3 | place, size, rough colours | the kind of object, parts of it |
| 2 | only the rough layout | nearly everything; the scene starts to tear |
| 1 | mean colour of the picture | everything |

No single `d` is right for all edits. Milk to juice needs a new colour but the same glass. A sitting dog needs a new
outline but the same fur. So `d` is chosen per image, by the model's own score.

![Overview of the method](twin_edit/overview.svg)

*Green: done for every edit. Orange: only for a new pose.*

## 5. One drawing pass

All pictures come from the same function (`scale_role_edit`). It goes through the 13 scales. Inside the mask, each scale has one job:

| scales | job | what is written |
|---|---|---|
| 1 ... d | copy | the source bits |
| d+1 ... 7 | shape | a source bit is kept while the target prompt agrees with it |
| 8 ... 13 | detail | bits sampled from the target prompt |

**Four readings of the same scale.** The model runs with several prompts side by side:

| name | prompt | picture so far | use |
|---|---|---|---|
| T | target | edited | the edit |
| N | empty | edited | guidance |
| S | source | source | how well a bit fitted the source |
| D | source | edited | push away from the source prompt, or find the edit |

**Shape (scales d+1 to 7).** For a source bit r, compare how likely it was in the source and how likely it is in the edit:

    drop = max(0,  P_S(r) - P_T(r) )           g = min(1, drop / 0.05)
    p(bit = r) = 0.8 + g (q(r) - 0.8)

If the target prompt likes the bit as much as before, g = 0 and the source bit stays (weight 0.8). If not, g = 1 and the
guided prediction q takes over. This is why the glass stays when only the drink changes.

**Guidance.** q comes from logits that move towards the target prompt and, up to scale 7, away from the source prompt:

    logits = N + 4 (T - N) + 2 (1 - (k-1)/12) (T - D)          k = scale, temperature 0.5

**Outside the mask.** A rim of about 2 % of the image width around the mask may change. Everywhere else, each scale writes the bits that close the
gap to the source, so the outside returns to the source and errors do not add up.

## 6. Edits in place

This is done for every edit (`edit_in_place`).

**Step 1. Draw a few versions.**

| kind | versions (copied scales; c = recoloured source) |
|---|---|
| move | 4 |
| change | 4, 3 |
| add | 3, 2 |
| replace | 3, 3c, 2 |
| background | 4, 4c, 3, 3c |

**Step 2. New colour, old shape (the "c" versions).** Colour sits in the first scales, together with the place. If they are
copied, milk stays white. If they are not, the glass moves. So both are separated:

    free      = drawing with only 1 copied scale (right colours, wrong places)
    shift(x)  = blur( free - source ) at place x, only inside the mask, blur width 20 % of the image
    recoloured source = source + shift                then copy its scales 1 ... d

The blur keeps "the ground turns green, the sky stays pale". One mean colour for the whole mask turned the sky green too.

![Milk to juice](twin_edit/recolour.jpg)

*Case 33, milk to orange juice. The free drawing gives only the colours. The recoloured source keeps the glass. The version 3c wins.*

**Step 3. Score every version.** The finished picture is encoded again and shown to the model scale by scale. The model says how likely
these bits are under each prompt, at every place i of a 64x64 grid (mean over scales 2 to 10):

    g(i)   = [log P_T - log P_S](picture, i) - [log P_T - log P_S](source image, i)

    gain   = 1000 x mean of the highest 25 % of g(i) in the mask        is the edit there?
    likely = 1000 x mean over the mask of (2 log P_T - log P_S)         is it a good picture of the target prompt?

`gain` uses only the best quarter of the places, because a small hat must count as much as a new body. The source image is
subtracted, so a picture that did not change gets about 0.

**Step 4. Choose.** At the same depth, the recoloured version is used only if it is clearly more likely (20 points; 0 for a background,
which has no look of its own to keep). Then the version with the **most copied scales** wins, if its gain is at least a share of the best gain:
0.5 for *replace* and *background*, 0.3 for *change* and *add*, where the object must stay itself.

**Step 5. Finish.**

* *move, change, add*: bring back the real coat (section 8), unless this costs more than 15 points of gain.
* *background*: put the real object back (section 9).
* *move*: also try to move the object (section 7).

## 7. New poses: by moving

A dog that sits leaves its old outline. Copying 4 scales cannot do that. So for *move* the object is also drawn anew, placed and refined
(`edit_by_moving`). Both results are compared: if the picture in place already has at least 75 % of the gain of the moved one, it is kept. A cat
that only closes its eyes therefore stays where it is.

![Steps for a new pose](twin_edit/moving.jpg)

*Case 84, "the bear stands on its hind legs". The target draft is too large and stands too low. The twin shows a part of this mistake on the walking bear and
gives the factor 0.89. The check with the parts (step C3) finds the rest, so the placed draft has 0.75 of the drawn size.*

**A. Empty scene** (`clean_plate`). The object is removed and the hole is filled with patches from the same image: first a coarse solution, then
blocks of real pixels, then a smooth correction so that no seam is visible.

**B. Twin drafts.** Two quick drawings (scales 1 to 8) from the **same noise**: one with the target prompt, one with the source prompt.

| picture | what it shows |
|---|---|
| target draft | the edit + the model's mistakes |
| twin (source prompt) | only the mistakes, because the right answer, the source image, is known |

From the target draft alone nobody can tell what is edit and what is mistake. With the twin we can. The body is held to the source up to scale 4,
its surroundings only up to scale 2. Scales 3 to 5 are sampled, so each seed gives another pose. SAM 2 cuts the drawn objects out, guided by the
attention to the object words. `fill_gaps` gives back pieces that it left out (a white collar), `whole` drops loose pieces.

**2 or 1 copied scales?** Two keep the object best, but can block a large change. So for 3 seeds and both depths:

    change(d) = mean of  overlap(twin, mask) - overlap(target draft, mask)         after the best resize and shift

If change(1) - change(2) > 0.18, the second scale was blocking the edit, and only 1 scale is copied. This decides for all seeds.

**C. Undo the mistakes.**

1. Find the resize and shift that put the *twin* on the source mask. Apply them to the *target draft*. The new pose keeps its shape, because only
   the twin is fitted.
2. Match the draft's colours to the source object (mean and covariance, strength 0.8).
3. Check with the parts: match the parts of the draft to the source object (section 8a). The same parts must have the same size and stay in their column (the draft is only made smaller, at most 1.5 times):

       size  = median over pairs of matched cells of  (distance in the edit) / (distance in the source)
       shift = median over matched cells of           (source column) - (edited column)

4. Never sink below the old ground line. Keep the draft's shadow only where the object touches the ground.

**D. Pick one of 6 seeds.** Drop drafts that show another view, such as a close-up of the head: the twin must shrink below 0.65, or the object
covers more than twice its old area. Drafts cut off by the image border come last. Of the rest, the placed draft with the highest `likely` wins.
If nothing is left, the picture in place is the result.

![Six seeds](twin_edit/seeds.jpg)

*Case 84: the six placed drafts with their `likely` score. Four are cut off by the image border, so they come last. Of the other two, seed 2 has the higher score.*

**E. Refine.** Scales 1 to 7 of the placed draft are copied, scales 8 to 13 are drawn again, once plain and once with the real coat. The coat is kept if it costs
less than 15 points of gain.

## 8. Carrying the real coat (queries, keys and bits)

The draft has the right breed but invented fur. The real fur is in the source image, only in another place. For the kinds *move, change* and *add*
it is carried over at scales 8 to 13.

**a. Where did each part go? (attention)** At scales 7, 8, 9, in blocks 5-8 and 13-15 of 32, queries of the edit meet keys of the source:

    A(i, j) = mean over blocks and heads of softmax( Q_T(i) . K_S(j) / sqrt(dim) )

Only 40 % of the usual position angle is used, so that content counts more than place. `match_flow` keeps matches that hold in both
directions, lets neighbours vote, and returns a smooth motion field: cell i of the edit comes from place m(i) of the source, with confidence c(i).

**b. What must not be carried? (bits)** T and D look at the same picture and differ only in the prompt. Where they disagree, the edit is:

    e(i) = mean over the 32 bits of | P_T(bit = 1) - P_D(bit = 1) |,        added up over scales 6 to 10

Where e is more than 2.5 times its median in the object (1.5 times for edits in place), carrying fades out. So the closed eyes stay closed.

**c. Carry.** Move the source image along m and mix it into the draft with weight w = c x (inside the mask) x (not the edit). Encode the mix; its features are F.
At scales 8 to 13, inside the object:

    b = (1 - w) b_sampled + w b_carried,          b_carried = the bits that close the gap F - (sum so far)

**d. Safety.** Nothing is carried where the matched part is mirrored or strongly squeezed (the head now looks the other way), or where its smoothed
colour differs too much from the drawing (45 of 255 for a new pose, 25 in place).

**Attention values are never changed.** Attention is only read to find the matches. The image is changed only through its bits. Replacing keys and values, as many
diffusion methods do, was tested and washed out faces (section 11).

![The real coat](twin_edit/coat.jpg)

*Case 84, enlarged. Left: source. Middle: placed draft with smooth, invented fur. Right: result with the real fur.*

## 9. New background

The scene is drawn **together with** the object, so that ground and light fit. This drawn copy never stands exactly where the real object stands, so a second ear or
leg would stick out behind the real one. `no_double` cuts the drawn copy out with SAM 2, fills what would stick out with scenery, and then the real object is
put back on top, pixel by pixel, with a soft rim.

![New background](twin_edit/background.jpg)

*Case 32. Left: source. Second: drawn scene with its own bear. Third: the copy is removed where it would stick out. Right: result with the real bear.*

## 10. All settings

One setting for all images. None is chosen per case.

| setting | value | meaning |
|---|---|---|
| `enough` / `enough_same` | 0.5 / 0.3 | share of the best gain that is enough (new object / same object) |
| `repaint` | 20 | recoloured version must be this much more likely (0 for background) |
| `reach` | 0.2 | blur width of the new colours, share of the image width |
| `away` | 2.0 | push away from the source prompt, edits in place, up to scale 7 |
| `worse` | 15 | gain that the real coat may cost |
| `stay` | 0.75 | keep the picture in place if it has this share of the moved picture's gain |
| `unlock` | 0.18 | copy 1 scale instead of 2 in drafts |
| `seeds` | 6 | drafts for a new pose |
| `smallest` / `larger` | 0.65 / 2.0 | limits for "another view" |
| `colour` | 0.8 | strength of the colour match of drafts |
| guidance, temperature, top-k, top-p | 4, 0.5, 900, 0.97 | sampling, as in earlier versions |
| source bit weight, fit limit | 0.8, 0.05 | shape rule in section 5 |

## 11. What was tried and dropped

All of this was judged on the development cases only.

| tried | what happened |
|---|---|
| twin drafts for every kind of edit (the previous method) | 22 of 32 new cases failed: a second object inside the old one, torn roads and glasses |
| always the same number of copied scales | 2: scene tears, object lost. 4: many edits do not show |
| 2 copied scales for *change* | the object is no longer the same one |
| 4 copied scales tried first for *add* | one case better, but hats became worse |
| recolouring with 2 copied scales | a chocolate cake became a white cake |
| one mean colour for the whole mask | the sky turned green together with the grass |
| colours averaged over 10 % instead of 20 % | a second bear appeared behind the real one |
| empty scene for new backgrounds | object looks pasted: no shadow, wrong light |
| smoothing seams afterwards (Laplace equation) | light edges around objects stay |
| keeping source bits up to scale 13 instead of 7 | no visible change |
| stronger or weaker guidance | no clear gain |
| choosing the seed whose twin fits best | does not find the better drawing |
| pasting cut-off parts back | ears return, but old legs too |

**Ways to keep the identity.** Four *move* cases, the same drafts. *Texture distance* compares 7x7 colour patches of the edited and the source object (sliced
Wasserstein distance, lower is closer).

| what is carried | texture distance | what we see |
|---|---|---|
| nothing | 1.2 to 1.4 | right breed, invented coat |
| attention values, keys of the twin | 1.1 | washed out, faces worse |
| attention values, keys of the source | 1.2 | washed out, faces worse |
| attention values, only near the match | 1.1 | washed out, faces worse |
| bits, whole match, no protection of the edit | 0.9 | real coat, but the cat's eyes open and background leaks in |
| bits, only from inside the mask | 0.8 | no leaks, eyes still open |
| **bits, protected where the two prompts disagree (used)** | **0.6** | real coat, eyes closed |

Small gaps mean nothing here, because the rows use different seeds. The step from 1.2 to 0.6 is on the same drafts.

## 12. Experiments

### Data and protocol

IMBA has 104 cases on 41 different images. We ran **97**. Seven were left out because they realistically change photos of real people: 26, 29, 30, 31, 78 (gestures or persons) and 100, 101
(a famous footballer).

| set | cases | use |
|---|---|---|
| development | 39 | all settings and rules were chosen on these |
| **held-out** | **58** | results never seen before; prompts and code fixed first (`8a89266`), one run per case |

The held-out run was interrupted after 4 cases and finished later with the same code. The held-out numbers are the fair ones, with one
limit: **the edits are new, but the images are not.** All 24 held-out images also appear in the development set with another edit. Really new images may be harder.

**Judgement by eye**, by one reader (Claude), against prompt, source and ChatGPT image. This is not a user study.

* *good*: the edit is there, the object is right, no obvious flaw
* *partly*: the edit is there, but with a clear flaw
* *failed*: no edit, or a broken picture

### Result by eye

| kind | held-out: good / partly / failed | development: good / partly / failed | all: good / partly / failed |
|---|---|---|---|
| replace | 5 / 10 / 2 | 4 / 6 / 1 | 9 / 16 / 3 |
| add | 2 / 2 / 2 | 3 / 2 / 1 | 5 / 4 / 3 |
| background | 1 / 1 / 1 | 2 / 1 / 0 | 3 / 2 / 1 |
| change | 2 / 1 / 5 | 1 / 1 / 3 | 3 / 2 / 8 |
| move | 4 / 10 / 10 | 4 / 4 / 6 | 8 / 14 / 16 |
| **total** | **14 / 24 / 20** | **14 / 14 / 11** | **28 / 38 / 31** |

* *Replace* rarely fails (3 of 28), but often has a flaw. *Change* and *move* fail most often.
* On the 32 cases where the previous version had 3 good, 7 partly and 22 failed, this one has 9, 12 and 11. These 32 cases were used to develop it, so this is progress, not proof.

Every picture with its verdict and reason: `all.html` (all 104 cases), `test.html` (held-out) and `dev.html` (development).

![Good cases](twin_edit/good.jpg)

*Good held-out cases. In each group: source, ours, ChatGPT.*

### Quantitative metrics

**CPAM metrics.** CLIPScore compares the whole picture with the short prompt of the dataset. LPIPS, DreamSim and RMSE compare only the **background**, which means everything
outside the given mask, with the source image. "No edit" is the source image encoded and decoded.

| method | cases | CLIP, paper | CLIP ViT-L/14 | CLIP ViT-B/16 | LPIPS | DreamSim | RMSE |
|---|---|---|---|---|---|---|---|
| SDEdit | 104 | 28.19 | | | 0.386 | 0.239 | 57.16 |
| MasaCtrl | 104 | 28.82 | | | 0.246 | 0.121 | 32.51 |
| PnP | 104 | 29.03 | | | 0.238 | 0.075 | 24.36 |
| FPE | 104 | 29.02 | | | 0.201 | 0.056 | 22.06 |
| DiffEdit | 104 | 28.58 | | | 0.182 | 0.080 | 35.81 |
| Pix2Pix-Zero | 104 | 27.01 | | | 0.229 | 0.117 | 31.30 |
| LEDITS++ | 104 | 28.74 | | | 0.210 | 0.104 | 43.30 |
| Imagic (fine-tuned) | 104 | 30.34 | | | 0.462 | 0.286 | 81.55 |
| CPAM-SD1.5 | 104 | 29.26 | | | 0.180 | 0.072 | 23.42 |
| CPAM-SD2.1 | 104 | 29.08 | | | 0.125 | **0.044** | 19.13 |
| CPAM-SDXL | 104 | 29.77 | | | 0.118 | **0.044** | **18.90** |
| AREdit (Infinity-2B) | 97 | | 24.30 | 29.63 | 0.095 | 0.054 | 21.30 |
| **ours** | 97 | | 25.57 | 30.75 | **0.087** | 0.103 | 21.88 |
| ours, only the 58 held-out | 58 | | 25.42 | 30.85 | 0.084 | 0.105 | 20.74 |
| ours + source pixels put back | 97 | | 25.48 | 30.83 | 0.066 | 0.101 | 20.93 |
| *ChatGPT images* | 97 | | 26.39 | 31.07 | 0.179 | 0.106 | 23.34 |
| *no edit* | 97 | | 21.42 | 27.35 | 0.047 | 0.005 | 8.83 |

The rows with 104 cases are copied from Table II of the CPAM paper.

**What it says**

* **LPIPS: the best** (0.087). The gap to AREdit is too small to be sure of (95 % interval of the difference: -0.019 to 0.004).
* **RMSE: 4th of 13**, behind CPAM-SDXL, CPAM-SD2.1 and AREdit.
* **DreamSim: 8th of 13.** This is the weak number. It comes mostly from new poses: when an object leaves its old outline, it covers background, and this counts as error. The ChatGPT images
  have the same problem (0.106). Without the 38 *move* cases ours has 0.073 and AREdit 0.081. But for *replace*, ours is also behind AREdit.
* **CLIPScore: our columns must not be compared with the paper column.** The paper does not name its CLIP model. With ViT-L/14 even the ChatGPT images reach only 26.4, less than every
  method in the paper, so the paper probably used another model. ViT-B/16 gives values in the same range, but this is a guess until the authors' script is checked.
* **With the same CLIP model, ours is higher than AREdit**: 1.3 points with ViT-L/14 (95 % interval 0.7 to 1.8), 1.1 with ViT-B/16.

| kind | cases | CLIP ViT-L/14: ours / AREdit | LPIPS | DreamSim | RMSE |
|---|---|---|---|---|---|
| replace | 28 | 25.6 / 25.1 | 0.100 / 0.118 | 0.098 / 0.071 | 23.2 / 25.7 |
| add | 12 | 26.4 / 25.8 | 0.097 / 0.141 | 0.060 / 0.106 | 21.0 / 29.2 |
| background | 6 | 26.5 / 25.3 | 0.017 / 0.112 | 0.016 / 0.137 | 9.8 / 43.3 |
| change | 13 | 25.3 / 24.0 | 0.089 / 0.096 | 0.057 / 0.055 | 22.1 / 25.8 |
| move | 38 | 25.2 / 23.2 | 0.084 / 0.060 | 0.150 / 0.012 | 23.0 / 10.5 |

For *move*, AREdit mostly stays inside the old outline. On the six cases of its first sheet (0 to 4 and 8), two poses changed clearly, with a damaged head, and four changed little.

**PIE-Bench style metrics** (the edit region is black in both pictures; structure distance uses the whole picture)

| 97 cases | PSNR (higher is better) | SSIM (higher) | MSE x1000 (lower) | structure distance x1000 (lower) |
|---|---|---|---|---|
| **ours** | 23.8 | 0.884 | 6.1 | 29.3 |
| ours + source pixels put back | 24.3 | 0.931 | 5.6 | 29.0 |
| *ChatGPT images* | 23.1 | 0.811 | 7.2 | 27.3 |
| *no edit* | 32.3 | 0.886 | 1.3 | 1.1 |

**Limits of the comparison**

* **A low error does not mean a good edit.** A picture without any edit has nearly the best numbers. Our failed cases have an RMSE of 19.9, our partly good ones 25.8. No metric here counts legs or tails.
* Our rows leave out 7 cases with real people. For AREdit these are easy cases (RMSE 20.6 with them, 21.3 without), so leaving them out does not help our numbers.
* 39 of the 97 cases were used to choose the settings. The held-out row is nearly the same.
* We drew with longer prompts than the dataset gives. The other methods probably used other prompts, so this is not yet a fair test of the methods. The scores use the short dataset prompt for every method.
* Most methods of the paper work at 512 pixels, ours at 1024. At 512 pixels ours has LPIPS 0.081 and RMSE 21.1, so size changes little.
* "Source pixels put back" replaces the encoder copy with the original pixels outside the edited area, for edits in place. It was added after the run, so it is shown apart.
* AREdit's CLIP with ViT-B/16 is measured on 300-pixel crops of its sheets. With ViT-L/14 the crops give 24.08 and the full pictures 24.01.
* **Check of the setup:** on the "no edit" pictures it gives the same numbers as the earlier AREdit evaluation (CLIP 21.42, LPIPS 0.047, DreamSim 0.005, RMSE 8.83).

**Where our error sits:** 74 % of the squared error is within 48 pixels of the mask, 17 % between 48 and 150 pixels (mostly moved objects), 9 % further away. The rim is the part to improve.

### Does the model know when it failed?

Partly. The table uses the `gain` of the chosen picture on the 58 held-out cases.

| verdict | median gain |
|---|---|
| good | 49 |
| partly | 64 |
| failed | 12.5 |

* **Ignored edits are found.** All 9 have a gain between 1 and 13. Of the 15 held-out cases below 14, 11 failed (9 ignored, 2 broken), 1 is partly good and 3 are good (4, 25, 94). So a low gain is a
  useful warning, but not a proof.
* **Broken pictures are not found.** Cases 42, 67 and 103 are broken but have a gain of 93, 109 and 91. The score sees that the edit is there, not that the body is wrong.

### Cost

| | time per image (RTX 5090) | highest GPU memory |
|---|---|---|
| edit in place | 7 to 10 s | 10.8 GB, or 16.2 GB when the real coat is carried |
| new pose, 6 seeds | about 53 s | 16.3 GB |

Of the 24 held-out *move* cases, 18 used the moved picture and 6 the picture in place. The real coat was carried in 21 of 24.

## 13. Why cases fail

The 20 failed held-out cases fall into two groups, and many "partly" cases share a third problem.

**1. Broken picture (11 cases).** Mostly large pose changes, or a large new object. The coarse scales of the draft are already wrong, and nothing later can repair them. The score does not
notice, because it adds up places and does not count legs or tails: the broken jumping cat (42) has a gain of 93, higher than most good cases.

![Broken cases](twin_edit/broken.jpg)

*Broken pictures: source, ours, ChatGPT.*

**2. Edit ignored (9 cases).** For *change*, 4 and 3 scales are tried. For a peeled banana or a sawn chair this is too much source: the gain stays below 14 for both, and the method still has
to pick one. For *move*, all six drafts can miss the pose (bird leaning down).

![Ignored edits](twin_edit/ignored.jpg)

*Ignored edits: source, ours, ChatGPT.*

**3. Too much changed (many "partly" cases).** The mask covers the vase and the flowers, but only the flowers should change. The method has no way to know which part of the mask the edit is about,
so the vase changes too.

![Too much changed](twin_edit/changed.jpg)

*Too much changed: source, ours, ChatGPT.*

## 14. Limits

* The method is **not reliable yet**. Large new poses are the weakest part.
* All thresholds come from 39 cases on few images. Some rest on one or two examples: only the bird that opens its wings needs the rule "copy 1 scale".
* `retain_object` = true keeps fur and colour well, but faces can change, and the head often turns.
* Parts that the source does not show (inner wings, new leg shapes) are invented.
* The mask is given. A coarse mask gives coarse edges.
* For edits in place, the picture outside the edited area is the encoder's copy of the source, so it differs a little everywhere. Moved objects and new backgrounds keep the original pixels.
* The judgement by eye has one reader who also built the method. A paper needs several independent readers.

## 15. For the paper

**What looks new and is supported by the results**

* The number of copied scales as the single control of an edit, chosen per image by the model's own likelihood under both prompts.
* Recolouring the source before copying its scales, to separate colour from shape.
* The source-prompt twin as a way to measure the model's own mistakes, because its right answer is known.
* Carrying identity through *bits* along attention matches, protected where the two prompts disagree.

**What is not supported yet**

* "Better than other methods": only LPIPS is the best, DreamSim is weak, and no other method was run with the same prompts.
* "Robust": 20 of 58 held-out cases fail.
* "Each part is needed": the parts were tested one by one on few cases, not switched off one at a time on the whole set.

Related work must be checked carefully before claiming novelty. Copying or keeping source tokens of early scales is already used by VAR editing methods such as AREdit.

## 16. Next steps

1. **Ignored edits.** If the best gain is very low, try 2 scales inside the mask, or treat the edit as *replace*. The score already shows these cases.
2. **Broken poses.** Compare the parts of the result with the source (number of legs and tails, one head) before accepting a draft, and fall back to the picture in place.
3. **Too much changed.** Find the part of the mask that the prompts disagree about, and keep the rest of the object.
4. **A cleaner rim.** Most of the background error is within 48 pixels of the mask. Letting the rim change only where the new object needs it is the real gain. Pasting the original
   pixels back further out is free and was tested: RMSE for *change* 22.1 to 19.3, for *add* 21.0 to 19.6, for *replace* 23.2 to 22.5. It should become part of the method.
5. **Proof.** Ablations on the whole set, two or three other methods with the same prompts, independent readers, and new images for the final test.

## 17. How to run it

    # GPU
    SAM=/path/to/sam2.1 IDS=0,1,5 PROMPTS=tools/twin_edit_prompts.json bash scripts/imba_scale_role.sh

    # GPU of another machine, no files written there
    python3 tools/run_scale_role_remote.py --ssh "-p PORT user@host" --python PY --weights DIR --sam DIR \
        --out_dir DIR --jobs '[{"id": 1, "prompts": true}]'

    # tests on a tiny random model
    python3 tools/test_scale_role.py

    # metrics on run folders: without any model, or all of them on a rented GPU machine
    PIXELS_ONLY=1 bash scripts/eval_imba_all_metrics.sh RUN_DIR
    INSTALL=1 bash scripts/eval_imba_all_metrics.sh RUN_DIR
    # on a CPU: run tools/eval_imba_cpam.py with --part 0/4 ... 3/4 side by side

| file | content |
|---|---|
| `infinity/models/twin_edit.py` | the method: kinds, versions, scores, twin drafts, all settings |
| `infinity/models/scale_role_editor.py` | one drawing pass, attention matches, carrying, `prompt_fit` |
| `infinity/models/clean_plate.py` | empty scene |
| `infinity/models/object_cutout.py` | SAM 2 cutout, `fill_gaps`, `whole` |
| `infinity/models/object_place.py` | placing, colour match, contact shadow |
| `tools/twin_edit_prompts*.json` | prompts of all 97 cases |
| `tools/eval_imba_cpam.py` | metrics |

`--method staged` runs the older version with choices per case (`docs/SCALE_ROLE_EDIT.md`).
