# How much of the source can be copied? Image editing with a next-scale model, nothing trained

**Input:** image, mask, source prompt, target prompt, `retain_object`. **Output:** the edited image.
**Models:** Infinity-2B (draws) and SAM 2.1 (cuts objects out). Both are used as they are; nothing is trained.
**Code:** `infinity/models/twin_edit.py` on branch `cpam`. Results in this report: commit `a38f2e4` (version 2). Version 1 is `8a89266`.

## 1. Summary

A next-scale model draws an image from coarse to fine in 13 scales. If the first scales are copied from the source image
and the target prompt draws the rest, one number decides the edit: **how many scales are copied.** Copy many and the
object stays itself but may not change. Copy few and it changes but is no longer the same object. Earlier versions
fixed this number by hand for each kind of edit. Here the model draws a few versions, scores each one with both
prompts, and the version that copies the most and still shows the edit is kept.

Six additions make this usable:

1. **New colour, old shape.** Copying scales also copies colour. So the source is first recoloured, then copied.
2. **Keep the rest.** The same scores show *where* the edit is. Everything else keeps the original pixels.
3. **New objects stand on the empty scene**, so no ghost of the old object stays beside them.
4. **Twin drafts for new poses.** A draft with the *source* prompt shows which mistakes the model makes, so they can be undone.
5. **The real coat.** Fur and texture of the real object are carried into the new picture, but not where the edit is.
6. **An edit that does not show costs nothing.** If the model cannot draw the pose, the object stays as it is.

**Results on 97 IMBA cases, judged by eye** (one reader, section 12):

| set | cases | good | partly | failed |
|---|---|---|---|---|
| **held-out edits** | **58** | **18 (31 %)** | **21 (36 %)** | **19 (33 %)** |
| development edits (used to choose the rules) | 39 | 18 | 14 | 7 |
| all | 97 | 36 (37 %) | 35 (36 %) | 26 (27 %) |
| *version 1, all* | 97 | 28 (29 %) | 38 (39 %) | 31 (32 %) |

So about seven of ten edits show what was asked, and more than one of three is clean. New objects and hats work best. Large new poses are still the weakest part.

**In numbers** (section 12): the lowest background error of all 13 compared methods, with LPIPS 0.045 (CPAM-SDXL 0.118) and RMSE 15.4 (CPAM-SDXL 18.9). DreamSim is 0.079 (7th), because moved
objects cover old background. The CLIP score is higher than that of AREdit (25.3 to 24.3) and lower than that of the ChatGPT images (26.4).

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

*Green: done for every edit. Orange: only when the object is drawn anew.*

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

**Outside the mask.** A rim of about 3 % of the image width around the mask may change. Everywhere else, each scale writes the bits that close the
gap to the source, so the outside returns to the source and errors do not add up.

## 6. Edits in place

This is done for every edit (`edit_in_place`). The object stays where it is.

**Step 1. Copy many scales first, then fewer.**

| kind | copied scales, in this order (c = also from the recoloured source) |
|---|---|
| move | 4 |
| change | 4, then 3, 2, 1 |
| add | 3, then 2, 1 |
| replace | 3 and 3c, 2, and 1 only if nothing else shows the edit |
| background | 4 and 4c, 3 and 3c |

For *change* and *add* the object must stay itself, so the method **stops at the first picture in which the edit is clearly visible**. If it is never
visible, the most faithful picture is kept: an edit that does not work must not destroy the picture.

**Step 2. New colour, old shape (the "c" versions).** Colour sits in the first scales, together with the place. If they are
copied, milk stays white. If they are not, the glass moves. So both are separated:

    free      = drawing with only 1 copied scale (right colours, wrong places)
    shift(x)  = blur( free - source ) at place x, only inside the mask, blur width 20 % of the image
    recoloured source = source + shift                then copy its scales 1 ... d

The blur keeps "the ground turns green, the sky stays pale". One mean colour for the whole mask turned the sky green too.

![Milk to juice](twin_edit/recolour.jpg)

*Case 33, milk to orange juice. The free drawing gives only the colours. The recoloured source keeps the glass. The version 3c wins.*

**Step 3. Where is the edit, and is it visible?** The finished picture is encoded again and shown to the model scale by scale. The model says how likely
these bits are under each prompt, at every place i of a 64x64 grid (mean over scales 2 to 10):

    g(i)   = [log P_T - log P_S](picture, i) - [log P_T - log P_S](source image, i),   smoothed over 5x5 places

    gain   = 1000 x mean of the highest 5 % of g(i) in the mask         is the edit there?
    likely = 1000 x mean over the mask of (2 log P_T - log P_S)         is it a good picture of the target prompt?

The source image is subtracted, so a picture that did not change gets about 0. `gain` uses only the strongest places, because a small hat must count
as much as a new body. **A gain of 32 or more means "clearly visible".** On the development cases the gain separates shown from ignored edits
well (AUC about 0.96), but not perfectly: a few visible edits score lower.

**Step 4. Choose, for a new object** (*replace*, *background*). At the same depth, the recoloured version is used only if it is clearly more likely (20 points; 0 for a background,
which has no look of its own to keep). Then the version with the **most copied scales** wins, if it has at least half of the best gain.

**Step 5. Keep the rest** (`edited_part`, `snug`). The map g also says *where* the edit is.

    part = places with g above 25 % of its strong values, one place wider, soft edge
    if part covers less than 70 % of the mask:  only this part is taken from the drawing      (flowers change, the vase stays)
    else:                                       the object is new, the whole mask is taken

Everything else gets the **original pixels** back. The border follows the given mask closely: small gaps in the mask (2 % of the width) are closed, and 1 % outside the mask the
picture is again the source, pixel by pixel. Then scales 8 to 13 are drawn once more over the joined picture, so that no seam is left.

![Keep the rest](twin_edit/keep.jpg)

*Above: "red roses". The drawing changes the jug too, but the edit is only in the flowers, so the real jug stays. Below: "a cyclist". The drawing changes the houses, the result keeps the real street.*

**Step 6. A new object on the empty scene** (*replace*, `on_clean_scene`). A new object is often smaller than the old one. The drawing then leaves a pale ghost of the old object
beside it: zebra ears above the horse, a jug handle beside the new vase. So before the joining in step 5:

1. SAM 2 cuts the new object out of the drawing, guided by the map g.
2. The object goes on the empty scene (`clean_plate`, section 7A), so the ghost is gone.
3. If a small gap opens below it (up to 15 % of the old height), the object is stretched down to the old base. It stands where the old one stood, and its top does not move.

The drawing stays as it was in two cases, because then something real would be lost: the cutout misses more than 25 % of the evidence, or the part that would go differs more from the
empty scene than the object itself. A ghost is always weaker than the object.

![Ghosts](twin_edit/ghost.jpg)

*Case 6: the dark ears of the zebra and the white patch are gone. Case 5: the tomato stands on the ground. Case 21: the traces of the old flowers are gone.*

**Step 7. Finish.**

* *move, change, add*: bring back the real coat (section 8), unless this costs more than 20 points of gain.
* *background*: put the real object back (section 9).
* *move*, and *change* or *add* that do not show with 3 or more copied scales: also try to draw the object anew (section 7).

## 7. Drawing the object anew

A dog that sits leaves its old outline. Copying 4 scales cannot do that. So for *move* the object is also drawn anew, placed and refined
(`edit_by_moving`). The same is done for *change* and *add* when the edit does not show with 3 or more copied scales. At the end both ways are compared (step G).

![Steps for a new pose](twin_edit/moving.jpg)

*Case 84, "the bear stands on its hind legs". The target draft is too large and stands too low. The twin shows a part of this mistake on the walking bear and
gives the factor 0.82. The check with the parts (step C3) finds the rest, so the placed draft has 0.77 of the drawn size.*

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

**D. Refine every draft.** Scales 1 to 7 of each placed draft are copied, scales 8 to 13 are drawn again.

**E. Pick one of 6.** The best picture fits the target prompt *and* still shows the same object:

    same  = (share of the source object that is found again) x (share of the edited object with a sure counterpart in the source)
    score = likely + 100 x same

Lost parts lower the first factor, invented parts the second. The matches come from section 8a. Drafts that show another view are dropped before: the twin must shrink below 0.65, or the object
covers more than twice its old area. Drafts cut off by the image border come last.

![Six seeds](twin_edit/seeds.jpg)

*Case 12, "an open box". Seed 1 had the best score before refining, but has invented cardboard under the box. The score after refining picks a clean one.*

**How good is this pick? Not proven.** We judged every draft of 13 development cases by eye (0 to 2 points) and then compared the picks:

| rule | first drafts, 13 cases | new drafts, 9 cases |
|---|---|---|
| chance | 1.09 | 1.20 |
| this score | 1.31 | 1.11 |
| best possible | 1.69 | 2.00 |

The new drafts use other noise and were judged before any score was seen. There the score is not better than chance. So it can refuse drafts without the edit or cut off at the border, but it does not see
which body is drawn well. This is the largest open problem of the method.

**If no draft shows the pose** (*move* only). When all drafts stay below a gain of 24, the copied body blocks the edit. Then six more drafts are drawn with only 2 copied scales in the body
instead of 4, and the pick is made among those that reach 24 and are not cut off. If there is still none, the object stays as it is: a pose that the model cannot draw must not cost the object its identity.
On the development cases this limit separates well: every pose that worked had a best draft of 27 or more, every failed one 19 or less. The second round solved one of the five failed poses.

![Freeing the body](twin_edit/free.jpg)

*Case 8, "looks back over its shoulder". Left to right: source, best draft with 4 copied scales in the body, result with 2.*

**F. Coat.** The chosen picture gets the real coat (section 8), if this costs less than 20 points of gain.

**G. In place or drawn anew?**

* No usable draft, or none that shows the edit (gain 24 for *move*, 10 for *change* and *add*): the picture in place is kept.
* *move*: the picture in place is kept if it has at least 75 % of the gain of the new one. A cat that only closes its eyes therefore stays where it is.
* *change* and *add*: with 3 or more copied scales it is the same object for sure, so a visible edit is simply kept. Below that, the in-place picture often shows *another* elephant.
  Then drafts with 2 and 1 copied scales (3 seeds each) compete with it: `likely` of the picture in place against the score of the best draft.

## 8. Carrying the real coat (queries, keys and bits)

The draft has the right breed but invented fur. The real fur is in the source image, only in another place. For the kinds *move, change* and *add*
it is carried over at scales 8 to 13.

**a. Where did each part go? (attention)** At scales 7, 8, 9, in blocks 5-8 and 13-15 of 32, queries of the edit meet keys of the source:

    A(i, j) = mean over blocks and heads of softmax( eta x cos(Q_T(i), K_S(j)) )          eta = learned factor of the model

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
| `visible` / `kept` | 32 / 0.75 | gain of a clearly visible edit; share of it that the finished picture must keep |
| `enough` | 0.5 | new object: share of the best gain that is enough |
| `where` / `cover` | 0.25 / 0.7 | the edit is where the evidence reaches this share of its strong values; above this share of the mask, the whole mask is used |
| `missed` / `stand` | 0.25 / 0.15 | new object: evidence that its cutout may miss; largest stretch down to the old base |
| `repaint` | 20 | recoloured version must be this much more likely (0 for background) |
| `reach` | 0.2 | blur width of the new colours, share of the image width |
| `away` | 2.0 | push away from the source prompt, edits in place, up to scale 7 |
| `worse` | 20 | gain that the real coat may cost |
| `shows` | 10 | *change*, *add*: below this gain, a newly drawn object does not show the edit |
| `stay` | 0.75 | keep the picture in place if it has this share of the moved picture's gain |
| `same` | 100 | weight of "still the same object" next to `likely` |
| `unlock` | 0.18 | copy 1 scale instead of 2 in drafts |
| `seeds` | 6 | drafts for a new pose; 3 seeds with 2 and with 1 copied scales for *change* and *add* |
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
| picking the draft by the likelihood of scale 5 alone, the first scale of the body that is drawn from noise | excellent on the first drafts (90 % of all pairs in the right order), chance on new drafts (49 %) |
| picking the draft that agrees most with the other drafts | chance on both sets |
| drafts without noise at scale 5 | 1.27 to 1.13 points in a blind comparison (15 drafts each): too small to count |
| more seeds with the same number of copied scales, edits in place | nearly the same picture every time |
| twice as many drafts for poses that do not show | the same pose every time: the copied scales decide the pose, not the noise |
| drafts with 1 copied scale for poses that do not show, body still copied up to scale 4 | no better on 4 cases |
| moving a new object down instead of stretching it | a bowl moved away from the apples it holds |
| finding torn pictures by comparing the rough layout with the source | a good egg scores as low as two torn dogs |
| "same object" score for pictures drawn in place | always 1: every place matches itself |
| counting doubled parts to find a second head | two similar legs count as well |
| no rim at all outside the mask | a thin line of the old object stays |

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
| held-out | 58 | prompts were fixed before any result was seen (`8a89266`) |

**How clean are the held-out numbers?** Not perfectly. For version 1 nobody had seen the results before. Version 2 was built after that:

* Its rules and limits were chosen on the 39 development cases.
* The empty scene for new objects was added after ghosts were seen in held-out pictures too. Two details of it (stretch instead of move, "a ghost is weaker than the object") were
  decided because cases 39 and 88 became worse without them.
* No setting was fitted to the held-out cases, but the numbers may be slightly too good. The images are also not new: all 24 held-out images appear in the development set with another edit.

**Judgement by eye**, by one reader (Claude), against prompt, source and ChatGPT image. This is not a user study.

* *good*: the edit is there, the object is right, no obvious flaw
* *partly*: the edit is there, but with a clear flaw
* *failed*: no edit, or a broken picture

### Result by eye

| kind | held-out: good / partly / failed | development: good / partly / failed | all: good / partly / failed |
|---|---|---|---|
| replace | 8 / 7 / 2 | 7 / 3 / 1 | 15 / 10 / 3 |
| add | 3 / 2 / 1 | 4 / 2 / 0 | 7 / 4 / 1 |
| background | 1 / 1 / 1 | 2 / 1 / 0 | 3 / 2 / 1 |
| change | 2 / 2 / 4 | 1 / 2 / 2 | 3 / 4 / 6 |
| move | 4 / 9 / 11 | 4 / 6 / 4 | 8 / 15 / 15 |
| **total** | **18 / 21 / 19** | **18 / 14 / 7** | **36 / 35 / 26** |
| *version 1* | *14 / 24 / 20* | *14 / 14 / 11* | *28 / 38 / 31* |

* **Clearly better: *replace*, *add* and *change*.** On the held-out cases, 6 became better (10, 23, 53, 54, 64, 83) and 4 worse (25, 58, 59, 94).
* **Not better: *move* on held-out cases.** The result is about the same as before (4 / 10 / 10 in version 1). Broken poses are still the main problem.
* *Replace* rarely fails (3 of 28).

Every picture with its verdict and reason, next to version 1: `all.html` (all 104 cases), `test.html` (held-out) and `dev.html` (development).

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
| CPAM-SDXL | 104 | 29.77 | | | 0.118 | **0.044** | 18.90 |
| AREdit (Infinity-2B) | 97 | | 24.30 | 29.63 | 0.095 | 0.054 | 21.30 |
| **ours, version 2** | 97 | | 25.27 | 30.79 | **0.045** | 0.079 | **15.39** |
| ours, only the 58 held-out | 58 | | 25.05 | 30.63 | 0.046 | 0.082 | 15.05 |
| *ours, version 1* | 97 | | 25.57 | 30.75 | 0.087 | 0.103 | 21.88 |
| *ChatGPT images* | 97 | | 26.39 | 31.07 | 0.179 | 0.106 | 23.34 |
| *no edit* | 97 | | 21.42 | 27.35 | 0.047 | 0.005 | 8.83 |

The rows with 104 cases are copied from Table II of the CPAM paper.

**What it says**

* **LPIPS: the best** (0.045). The gap to AREdit is now sure (95 % interval of the difference: -0.064 to -0.035).
* **RMSE: the best** (15.4). The gap to AREdit is sure too (-9.8 to -2.2).
* **Why so low?** Version 2 keeps the original pixels wherever nothing is edited, so our picture is even closer to the source than the encoder copy ("no edit"). Any method could add such a step.
  It explains a part of the gain, not all: with pasted pixels alone, version 1 had LPIPS 0.066 and RMSE 20.9. The rest comes from the tight border and from editing only the needed part.
* **DreamSim: 7th of 13** (0.079). This is the weak number. When an object leaves its old outline, it covers background, and this counts as error. The ChatGPT images
  have the same problem (0.106). Without the 38 *move* cases ours has 0.053 and AREdit 0.081.
* **CLIPScore: our columns must not be compared with the paper column.** The paper does not name its CLIP model. With ViT-L/14 even the ChatGPT images reach only 26.4, less than every
  method in the paper, so the paper probably used another model. ViT-B/16 gives values in the same range, but this is a guess until the authors' script is checked.
* **With the same CLIP model, ours is higher than AREdit**: 1.0 point with ViT-L/14 (95 % interval 0.4 to 1.5), 1.2 with ViT-B/16.
* **Against version 1**, CLIP is about the same: 0.3 lower with ViT-L/14 (interval -0.6 to 0.02), equal with ViT-B/16. Keeping more of the source and refusing bad poses costs a little CLIP.

| kind | cases | CLIP ViT-L/14: ours / AREdit | LPIPS | DreamSim | RMSE |
|---|---|---|---|---|---|
| replace | 28 | 25.5 / 25.1 | 0.030 / 0.118 | 0.031 / 0.071 | 10.8 / 25.7 |
| add | 12 | 26.8 / 25.8 | 0.026 / 0.141 | 0.031 / 0.106 | 12.4 / 29.2 |
| background | 6 | 26.5 / 25.3 | 0.017 / 0.112 | 0.016 / 0.137 | 9.8 / 43.3 |
| change | 13 | 24.3 / 24.0 | 0.074 / 0.096 | 0.140 / 0.055 | 21.0 / 25.8 |
| move | 38 | 24.8 / 23.2 | 0.058 / 0.060 | 0.119 / 0.012 | 18.7 / 10.5 |

* Ours is better in all four numbers for *replace*, *add* and *background*.
* For *move*, AREdit mostly stays inside the old outline. On the six cases of its first sheet (0 to 4 and 8), two poses changed clearly, with a damaged head, and four changed little.
* For *change*, DreamSim became worse than in version 1 (0.057 to 0.140), because edits that do not show in place are now drawn anew.

**PIE-Bench style metrics** (the edit region is black in both pictures; structure distance uses the whole picture)

| 97 cases | PSNR (higher is better) | SSIM (higher) | MSE x1000 (lower) | structure distance x1000 (lower) |
|---|---|---|---|---|
| **ours, version 2** | **28.2** | **0.966** | **3.7** | **26.9** |
| *ours, version 1* | 23.8 | 0.884 | 6.1 | 29.3 |
| *ChatGPT images* | 23.1 | 0.811 | 7.2 | 27.3 |
| *no edit* | 32.3 | 0.886 | 1.3 | 1.1 |

**Limits of the comparison**

* **A low error does not mean a good edit.** A picture without any edit has nearly the best numbers. Our failed cases have an RMSE of 11.9, our partly good ones 19.3. No metric here counts legs or tails.
* Our rows leave out 7 cases with real people. For AREdit these are easy cases (RMSE 20.6 with them, 21.3 without), so leaving them out does not help our numbers.
* 39 of the 97 cases were used to choose the settings. The held-out row is nearly the same.
* We drew with longer prompts than the dataset gives. The other methods probably used other prompts, so this is not yet a fair test of the methods. The scores use the short dataset prompt for every method.
* Most methods of the paper work at 512 pixels, ours at 1024. For version 1 this changed little (LPIPS 0.081 and RMSE 21.1 at 512 pixels).
* AREdit's CLIP with ViT-B/16 is measured on 300-pixel crops of its sheets. With ViT-L/14 the crops give 24.08 and the full pictures 24.01.
* **Check of the setup:** on the "no edit" pictures it gives the same numbers as the earlier AREdit evaluation (CLIP 21.42, LPIPS 0.047, DreamSim 0.005, RMSE 8.83).

### Does the model know when it failed?

Partly. The table uses the `gain` of the final picture on the 58 held-out cases.

| verdict | median gain |
|---|---|
| good | 65 |
| partly | 68 |
| failed | 30 |

* **Edits that do not show are found.** 12 held-out cases end below a gain of 24. Of these, 9 failed, 2 are partly good and 1 is good (64). So a low gain is a useful warning.
* **Broken pictures are not found.** The other 10 failed cases have a gain of 30 to 122. The score sees that the edit is there, not that the body is wrong.

### Cost

| | time per image (RTX 5090) | highest GPU memory |
|---|---|---|
| edit in place | 10 to 19 s | 10.8 GB, or 16.4 GB when the real coat is carried |
| drawn anew, 6 drafts | 55 to 70 s | 16.4 GB |
| drawn anew, second round needed | 135 to 150 s | 16.6 GB |

The mean over all 97 cases is 50 s. Of the 24 held-out *move* cases, 16 used the moved picture and 8 the picture in place. The second round ran in 7 of them and was used in 2.

## 13. Why cases fail

The 19 failed held-out cases fall into two groups, and many "partly" cases share a third problem.

**1. Wrong or broken picture (10 cases).** Mostly large pose changes, or a large new object. The coarse scales of the draft are already wrong, and nothing later can repair them. The score does not
notice, because it adds up places and does not count legs or tails: the broken jumping cat (42) has a gain of 122, higher than most good cases.

![Broken cases](twin_edit/broken.jpg)

*Broken pictures: source, ours, ChatGPT.*

**2. The edit does not show (9 cases).** The model has no good idea of the pose or the detail, with any number of copied scales: a bird that cleans itself, a half eaten pizza, an elephant on two legs. The object
then stays as it is. The edit is missing, but the picture is intact. For relations such as "the goat to the *right* of the cat" the score is weak: in case 79 the second round drew it correctly, but its
gain was only 18, so it was refused.

![Edits that do not show](twin_edit/ignored.jpg)

*Edits that do not show: source, ours, ChatGPT.*

**3. Too much changed (some "partly" cases).** Step 5 keeps the jug in cases 21 and 23. But when the drawing changes the vase itself in a visible way (green water becomes a green vase), the score counts this as part
of the edit.

![Too much changed](twin_edit/changed.jpg)

*Too much changed: source, ours, ChatGPT.*

## 14. Limits

* The method is **not reliable yet**: about one of three held-out edits fails. Large new poses are the weakest part.
* All thresholds come from 39 cases on few images. Some rest on one or two examples: only the bird that opens its wings needs the rule "copy 1 scale", and the second round solved one development case.
* `retain_object` = true keeps fur and colour well, but faces can change, and the head often turns.
* Parts that the source does not show (inner wings, new leg shapes) are invented.
* The mask is given. A coarse mask gives coarse edges.
* The judgement by eye has one reader who also built the method. A paper needs several independent readers.

## 15. For the paper

**What looks new and is supported by the results**

* The number of copied scales as the single control of an edit, chosen per image by the model's own likelihood under both prompts.
* The same likelihood as a map of *where* the edit is, so that only this part leaves the source.
* Recolouring the source before copying its scales, to separate colour from shape.
* The source-prompt twin as a way to measure the model's own mistakes, because its right answer is known.
* Carrying identity through *bits* along attention matches, protected where the two prompts disagree.

**What the numbers support**

* "The best background preservation in Table II of CPAM" for LPIPS and RMSE, on 97 of the 104 cases. The rows of the paper are copied, not measured by us.
* "Better than AREdit, which uses the same model" for CLIP, LPIPS and RMSE. Not for DreamSim.

**What is not supported yet**

* "Robust": 19 of 58 held-out cases fail.
* "Better edits than other methods": no other method was judged by eye or run with the same prompts.
* "Each part is needed": the parts were tested one by one on few cases, not switched off one at a time on the whole set.

Related work must be checked carefully before claiming novelty. Copying or keeping source tokens of early scales is already used by VAR editing methods such as AREdit.

## 16. Next steps

1. **Broken poses.** A check that sees a wrong body (number of legs and tails, one head) is the largest open gain: 10 of 19 failures. On average a perfect pick would score 1.7 to 2.0 points
   per case instead of about 1.2. Every new rule must be tested on fresh drafts, because rules that looked excellent on the first labels failed there.
2. **Weak edits.** Compare the score of a draft with its own twin instead of a fixed limit. The twin shows no edit by construction, so it could tell what "no edit" scores for this prompt.
3. **A stronger base model.** Infinity-8B may know poses that the 2B model cannot draw. The method itself would not change.
4. **Proof.** Ablations on the whole set, two or three other methods with the same prompts, independent readers, and new images for the final test.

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
