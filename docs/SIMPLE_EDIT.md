# Sketch, cut out, paint: image editing with a next-scale model

Code: `infinity/models/simple_edit.py`. Nothing is trained. The only model is Infinity-2B. GrabCut (OpenCV) finds exact edges.

**Input:** image, mask of the object, source prompt, target prompt, `retain_object`. **Output:** the edited image.

## 1. The idea

The model draws a picture in 13 scales. The rough scales hold the place, the pose and the main colour. The fine scales hold
fur, face and texture. Every edit is made in the same three steps:

1. **Sketch.** The target prompt draws a rough picture (scales 1 to 10). Only the first 1 to 3 scales are copied from the source.
2. **Cut out.** The object is cut out of the sketch and put into the source picture. An old object that disappears is taken
   away first.
3. **Paint.** The first 4 scales of this picture are copied, and the prompt draws all the others: light, edges, texture.

The three kinds of edit differ only in **what comes from the sketch and what comes from the source**:

| kind of edit | from the sketch | from the source |
|---|---|---|
| **new object** (tennis ball → tomato) | colours and texture | shape and light |
| **new part** (cat → cat with a hat) | the new part | all the rest |
| **new pose** (dog → sitting dog) | the pose | place, size, colours and look of every body part |

`retain_object = True` is a new pose. For `retain_object = False` the model's own word reading of the source decides. Some words of
the object are missing in the target prompt ("tennis ball"), others stay ("round"). If the missing words are read more strongly in
the mask than the staying ones, the old object disappears: new object. Else: new part. A mask that covers most of the rim of the picture is
the background; there, too, something new is drawn.

## 2. The one drawing step

`draw(canvas, area, prompt, copied)` is used for every sketch and every painting. $r_k$ are the bits of scale $k$, $e(\cdot)$ is
their code, $\uparrow$ enlarges to the finest grid, $\downarrow$ shrinks to the grid of scale $k$, and $c$ is the number of copied
scales. The picture after scale $k$ is

$$F_k = F_{k-1} + \uparrow e(r_k)$$

$$r_k = \begin{cases} r_k^{\text{canvas}} & k \le c \\ \text{sampled from } p(r_k \mid F_{k-1}, \text{prompt}) & k > c, \text{ inside the area} \\
\text{sign}\big(\downarrow(F^{\text{canvas}} - F_{k-1})\big) & k > c, \text{ outside the area} \end{cases}$$

So the prompt draws only inside the area, and outside every scale goes back to the canvas. The original pixels are put back at the
end.

## 3. The cut-out

Cross-attention tells where every cell reads the words of the object. The sum over the object words (scales 8 to 10, blocks 4 to
16) is a rough map. A threshold (Otsu) gives a rough mask, and GrabCut finds the exact edge with the colours of the picture. No
other network is used.

## 4. New object

The sketch $S$ copies 2 scales, so the new object stands where the old one stood. Let $B$ be a blur inside the object (radius 6 %
of the picture). What the blur removes is texture, what stays is shape and light:

$$\text{canvas} = \underbrace{B(\text{recoloured source})}_{\text{shape and light}} + \underbrace{S - B(S)}_{\text{texture}}$$

"Recoloured" means that the source object gets the mean and the spread of the sketched colours. Then the canvas is painted.
Without this step the first scales carry the old texture along: the tomato gets the fuzz of the tennis ball, and the horse keeps
the stripes of the zebra.

If only a part of the object disappears (the flowers, not the vase), the change is limited to the places that read the missing
words more than the staying ones.

## 5. New part

The new part is cut out of the sketch by its own words and put on the source. Then it is painted, with a small rim. If the new
part covers more than half of the old object (a tree in autumn), the object itself was drawn anew. Then it is cut out as a
whole, and the old one is taken away first, so that no green leaves stay behind it.

## 6. New pose

**Sketch.** The source is shown from a step back (70 % of its size), so that there is room for the new pose. The model makes 8 free
sketches: 4 random seeds, each with 2 and with 1 copied scales.

**Match.** Features of block 8 at scale 10 (32 x 32 cells) are compared. For a sketch cell $i$ and a source cell $j$:

$$m(i) = \arg\max_j \; \cos\big(\bar f_i, \bar g_j\big)$$

$\bar f_i$ and $\bar g_j$ hold the features of a cell together with its 8 neighbours. A match is **sure** if the search from the
source back to the sketch ends at most 1.5 cells away from $i$. An eye finds the eye, a leg finds the leg. If the matches are
mirrored, the sketch is flipped.

**Choose.** Among the sketches that show the edit (at least one third as clearly as the clearest one), the one with the largest share
of sure matches is used. It is the sketch that looks most like the source object.

**Place.** The object gets the area of the source object, stands on the same ground line, and the middle of its sure matches lies
on the middle of their source parts. Every part takes the mean colour of its source part.

**Paint.** The source runs along as one more row in the same pass. From scale 5 on, a sure cell takes 85 % of its self-attention
**value** from its matched source part:

$$v_i \leftarrow (1-\lambda)\, v_i + \lambda\, v^{\text{source}}_{m(i)}, \qquad \lambda = 0.85$$

Queries and keys stay as they are. They decide *where* to look, so the new pose is kept. The values decide *what* is seen there, so
the look comes from the source. The tenth of the object that shows the edit most clearly does not read the source (closed eyes
must not read open eyes).

**Look closer.** The object is painted once more in windows of half the picture, two times enlarged. This gives a sharp face and
sharp fur.

**Only a part in the mask.** If less than half of the object lies in the mask (only the head), the prompt simply draws inside the
mask, with 3, 2 or 1 copied scales.

## 7. Does the edit show?

The model scores the result itself: how much better does it fit the target prompt than the source prompt, compared with the source
picture? $\ell(x \mid t)$ is the mean log-probability of the bits of a cell of picture $x$ under prompt $t$:

$$d(x) = \ell(x \mid \text{target}) - \ell(x \mid \text{source}), \qquad
s = 1000 \cdot \operatorname{mean}_{\text{top 5 \% of the cells}} \big( d(\text{result}) - d(\text{source picture}) \big)$$

A new part is tried with 3, 2 and 1 copied scales, and, if most of the object lies in the mask, also as a free drawing (section 6).
Fewer copied scales make the edit stronger but cost identity. So **the most careful attempt that reaches three quarters of the
best score** is used. A new object and a new pose need only one attempt.

## 8. Fixed numbers, the same for every image

| number | value | meaning |
|---|---|---|
| `PAINT` | 4 | copied scales in the painting |
| `NEW_OBJECT`, `NEW_PART`, `FREE` | 2; 3, 2, 1; 2, 1 | copied scales in the sketches |
| `SKETCH` | 10 | last scale of the sketch |
| `HOLD` | 6 | the pasted object itself is kept until this scale |
| `SMOOTH` | 6 % | size below which a detail is texture |
| `STEP` | 70 % | size of the picture after the step back |
| `SKETCHES`, `SHOWS` | 4, 1/3 | sketches per number of copied scales; how clearly a sketch must show the edit |
| `PART_BLOCK`, `PART_SCALE` | 8, 10 | where the features tell the parts of an object |
| `LOOK_FROM`, `LOOK` | 5, 0.85 | from which scale on, and how much of the values comes from the source |
| `CLOSER` | 6 | copied scales when the enlarged object is painted |
| `VISIBLE`, `CLEAR` | 24, 3/4 | smallest score of a visible edit; share of the best score that is clear enough |
| `HALF` | 1/2 | every "most of" in the text |

## 9. Results on IMBA

97 of the 104 cases, all with the same settings and one random seed. The 7 cases with real people were not run. "Version 2" is our
older and much longer method (`docs/TWIN_EDIT.md`). The ChatGPT pictures are only a reference; the method never sees them.

- **CLIP:** does the picture fit the target prompt?
- **LPIPS, DreamSim, RMSE:** how much changed outside the mask? An object that grows or moves out of the mask costs points.
- **Identity:** are the parts of the source object found again in the result? (DINO ViT-B/8, best match of every patch)

| cases | method | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|---|
| all (97) | version 2 | 25.27 | **30.79** | **.045** | **.079** | **15.39** | .647 |
| | **this method** | **25.42** | 30.76 | .062 | .096 | 18.79 | **.652** |
| | ChatGPT | 26.39 | 31.07 | .179 | .106 | 23.34 | .671 |
| new pose (38) | version 2 | 24.78 | **30.44** | **.058** | **.119** | **18.67** | **.671** |
| | **this method** | **24.84** | 30.35 | .114 | .188 | 30.39 | .649 |
| | ChatGPT | 25.72 | 30.77 | .199 | .154 | 26.31 | .693 |
| new object or part (59) | version 2 | 25.58 | 31.02 | .037 | .053 | 13.28 | .632 |
| | **this method** | **25.80** | **31.03** | **.028** | **.036** | **11.32** | **.654** |
| | ChatGPT | 26.83 | 31.27 | .166 | .075 | 21.42 | .658 |

(Bold: the better one of our two methods.)

**What this says.** For new objects and parts this method is better than version 2 in every column (CLIP B/16 is equal). For new poses CLIP is about equal,
but the background scores are worse and identity is a little lower. Two reasons: the object is drawn freely, so it leaves the
mask, and the ground behind it is painted again; and version 2 sometimes changes almost nothing (the horse in case 93 still
eats), which gives a high identity and a clean background.

**By eye.** The AI assistant that built the method looked at all 97 results, the better ones enlarged to the object. "Good" means: the
edit is there and no defect is visible at this size. This is one opinion, not a user study.

| | good | partly good | failed |
|---|---|---|---|
| new pose (38) | 14 | 16: 0, 2, 8, 17, 36, 42, 44, 57, 58, 61, 79, 80, 81, 82, 93, 99 | 8: 11, 12, 35, 37, 47, 56, 77, 87 |
| new object or part (59) | 30 | 21: 13, 14, 15, 16, 18, 25, 39, 48, 49, 50, 52, 60, 64, 66, 67, 76, 83, 89, 90, 96, 97 | 8: 27, 45, 46, 65, 70, 73, 74, 103 |

So 44 of 97 are good, 37 partly good and 16 failed. Typical defects of a new pose are in the face: a third ear (0), a second muzzle (37),
lost eyes (58), two birds with one beak (99). The sketch is still clean in the cases we opened; the damage comes when the source is read.
The identity score does not see this: a second face even counts as "found again".

**Not a blind test.** All 97 cases were looked at while the method was built. The numbers `SMOOTH`, `SHOWS` and `CLEAR` and the step
"take the old object away" were chosen by looking at some of them.

**Another random seed.** 39 cases (14 poses, 25 new objects or parts) were made again with a second seed. The scores stay close, single
pictures do not: 5, 28, 45, 60, 74 and 79 are worse with the second seed, 12, 56 and 61 are better.

| 39 cases | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|
| first seed | 25.58 | 30.80 | .064 | .095 | 19.11 | .647 |
| second seed | 25.70 | 30.80 | .067 | .100 | 20.35 | .638 |
| version 2 | 25.59 | 31.03 | .045 | .074 | 15.90 | .645 |

## 10. What does each step give?

| new pose (14 development cases) | CLIP L/14 ↑ | LPIPS ↓ | Identity ↑ |
|---|---|---|---|
| full method | 24.39 | .126 | .653 |
| without reading the source parts ($\lambda = 0$) | 25.40 | .127 | .507 |
| one sketch, not the best of 8 | 24.52 | .120 | .642 |

| new pose (all 38 cases) | CLIP L/14 ↑ | LPIPS ↓ | Identity ↑ |
|---|---|---|---|
| full method (reads the source from scale 5 on) | 24.84 | .114 | .649 |
| reads the source from scale 9 on | 25.42 | .113 | .621 |

| replaced object (14 cases) | CLIP L/14 ↑ | LPIPS ↓ | Identity ↑ |
|---|---|---|---|
| full method | 27.27 | .024 | .539 |
| texture of the source, not of the sketch | 26.87 | .024 | .635 |

| whole object drawn anew (14 cases) | CLIP L/14 ↑ | LPIPS ↓ | Identity ↑ |
|---|---|---|---|
| full method | 24.43 | .034 | .597 |
| the old object is not taken away first | 24.16 | .031 | .640 |

- **Reading the matched source parts** gives most of the identity.
- **When the reading starts (`LOOK_FROM`)** is a trade. At scale 5 (8x8 cells) the source can still draw shapes, and a wrong match can
  become a second face. From scale 9 (24x24 cells) on, mostly fur and colour come over: 16 poses are good and 6 fail instead of 14 and 8
  (by eye), but the coat is less exact (pale patches in 40, 41, 44). We keep scale 5 because it preserves the identity better.
- **Best of 8 sketches:** the gain in the scores (.653 against .642) is not larger than the noise of the random seed. By eye the bodies
  are more often complete.
- **Texture of the sketch:** the tomato is no longer hairy and the horse has no stripes. For a replaced object a high identity is
  no goal: it means that the old object still shows. ChatGPT has .571 on these cases.
- **Taking the old object away:** no old leaves or old wheels next to the new object. The scores hardly see it, the eye does.

## 11. Test on other pictures (PIE-Bench)

24 edits, chosen by a fixed rule before any result: all 10 animal poses and the first 14 object changes without people. Judged by
eye by the AI assistant that built the method.

- **New object:** 7 of 14 are good, 5 partly (920 deformed sharks, 925 loose tail, 926 and 927 old whiskers left, 930 pears that
  float). Failed: a tiger below the face of the cat (921) and a frog in a bowl (933).
- **New pose:** 1 of 10 is good (909), 5 partly (900 and 902 have a damaged face, 905, 907, 908). Failed: a greyhound with a second face
  on its chest (906), a pixel robot whose mask is the whole picture (901), and two cases in which only a wing or the legs lie in the
  mask: the picture stays clean, but nothing changes (903, 904).
- After a first look at these results two rules were made more general: "background" is now decided by the rim of the picture
  instead of the size of the mask, and an object that lies only partly in the mask is drawn in place. So this is no longer an
  untouched test.

## 12. Cost

About 5 s for a replaced object, 10 to 50 s for a new part (3 or 4 attempts) and 30 s for a new pose (8 sketches) on one RTX 5090;
11 GB of GPU memory.

## 13. Known limits

- Some states are almost never drawn by the model itself: a sitting flamingo, a half eaten pizza, a cracked egg, a closed book, a chair
  that lies on its side. More sketches do not help then.
- Sometimes a body part appears twice: an ear (0), the muzzle (37), the tail (42, 61), the neck (47).
- A replaced object or a new part stays inside the given mask. If the mask follows the old outline exactly, a wider new object is
  cut (the dogs in 74, the arm of the chair in 45).
- Where the new object is smaller than the old one, a soft mark can stay (behind the neck of the zebra in 96).
- The position of two animals cannot be swapped (79).
- A new pose changes more of the background than version 2.
