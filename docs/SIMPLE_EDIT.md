# Sketch, cut out, paint: image editing with a next-scale model

Code: `infinity/models/simple_edit.py`. Nothing is trained. The only model is Infinity-2B. GrabCut (OpenCV) finds exact edges.

**Input:** image, mask of the object, source prompt, target prompt, `retain_object`. **Output:** the edited image.

## 1. The idea

The model draws a picture in 13 scales. The rough scales hold the place, the pose and the main colour. The fine scales hold
fur, face and texture. Every edit is made in the same three steps:

1. **Sketch.** The target prompt draws a rough picture (scales 1 to 10). Only the first 1 to 3 scales are copied from the source.
2. **Cut out.** The object is cut out of the sketch and put into the source picture. This picture is the **canvas**. An old object
   that disappears is taken away first.
3. **Paint.** The rough scales of the canvas are copied, and the prompt draws all the others: light, edges, texture. First the whole
   picture is painted, then the object once more, close up.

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

**The push.** A model that reads "a sitting flamingo" likes to draw a standing one, because flamingos mostly stand. So a sketch does
not only move towards the target prompt, it also moves away from the source prompt ("a standing flamingo"):

$$\text{logits} = u + g\,(t - u) + p\,(t - s)$$

$t$, $s$ and $u$ are the logits with the target prompt, the source prompt and no prompt; $g = 4$. What both prompts have in common
cancels out in $t - s$, only the edit stays. $p = 4$ for a new pose and $p = 2$ for a new part. A new object needs no push.

## 3. The cut-out

Cross-attention tells where every cell reads the words of the object. The sum over the object words (scales 8 to 10, blocks 4 to
16) is a rough map. A threshold (Otsu) gives a rough mask, and GrabCut finds the exact edge with the colours of the picture. No
other network is used.

For a new pose the source object is known, so there is a second map: does a cell of the sketch look more like the source object or
more like the source background (features of block 8)? The two maps are added. The words alone sometimes lose a leg, the features alone
sometimes lose a pale wing; together both are found.

## 4. New object

Four sketches $S$ copy 2 scales, so the new object stands where the old one stood. Of those that show the edit, the one whose object
covers the old one best is used. Let $B$ be a blur inside the object (radius 6 % of the picture). What the blur removes is texture, what
stays is shape and light:

$$\text{canvas} = \underbrace{B(\text{recoloured source})}_{\text{shape and light}} + \underbrace{S - B(S)}_{\text{texture}}$$

"Recoloured" means that the source object gets the mean and the spread of the sketched colours. Then the canvas is painted.
Without this step the first scales carry the old texture along: the tomato gets the fuzz of the tennis ball, and the horse keeps
the stripes of the zebra.

If only a part of the object disappears (the flowers, not the vase), the change is limited to the places that read the missing
words more than the staying ones.

## 5. New part

The new part is cut out of the clearest of four sketches by its own words and put on the source. Three cases:

- It is small (a hat): only the part and a small rim are painted.
- It covers more than half of the old object (a tree in autumn): the object itself was drawn anew. It is cut out as a whole, and the old
  one is taken away first, so that no green leaves stay behind it.
- It covers more than a third of a background (a meadow instead of snow): the whole scene is drawn anew behind the source object.

The sketch already shows the finished part, so 6 scales of the canvas are copied here, not 4.

## 6. New pose

**Sketch.** The source is shown from a step back (70 % of its size), so that there is room for the new pose. The model makes 8 free
sketches: 4 random seeds, each with 2 and with 1 copied scales.

**Match.** Features of block 8 at scale 10 (32 x 32 cells) are compared. For a sketch cell $i$ and a source cell $j$:

$$m(i) = \arg\max_j \; \big[ \cos(f_i, g_j) + \cos(\bar f_i, \bar g_j) \big]$$

$f_i$ is the feature of the cell alone (an eye finds an eye), $\bar f_i$ holds the cell together with its 8 neighbours (the left eye finds
the left eye). A match is **sure** if the search from the source back to the sketch ends at most 1.5 cells away from $i$. If the matches are
mirrored, the sketch is flipped.

**Choose.** One sketch is chosen by three questions, one after the other:

1. Does it show the edit? (at least two thirds as clearly as the clearest one)
2. Is the object complete? (many parts of the source object are found in it, it is in one piece and not cut by the rim of the picture)
3. Of those left: which one is most alike to the source object? (the largest share of sure matches)

**Place.** The object gets the area of the source object, stands on the same ground line, and the middle of its sure matches lies
on the middle of their source parts. Every part takes the mean colour of its source part.

**Paint.** The source runs along as one more row in the same pass. A drawn cell takes a share $\lambda_i$ of its self-attention
**value** from its matched source part:

$$v_i \leftarrow (1-\lambda_i)\, v_i + \lambda_i\, v^{\text{source}}_{m(i)}, \qquad
\lambda_i = \begin{cases} 0.85 & \text{sure match} \\ 0.43 & \text{unsure match} \end{cases} \qquad \text{in scales 9 to 11}$$

Queries and keys stay as they are. They decide *where* to look, so the new pose is kept. The values decide *what* is seen there, so
the look comes from the source. Four rules keep the face whole:

- **No reading before scale 9.** On a rough grid one cell is as large as a head. If the reading starts at scale 5, the wing of a bird or the
  paw of a cat can turn into a second head.
- **No reading after scale 11.** The last two scales draw the finest detail. A small source face has none to give, only blur.
- **Unsure parts read only half.** An open mouth has no partner in a closed one. If it reads fully, it reads the nose, and the bear gets two
  noses.
- **A match moves by one small cell at most.** The matches come from a 32 x 32 grid. On a finer grid a cell looks at its matched source cell
  and the 8 cells around it and takes the one with the most similar key. A wider search finds a second eye.

The drawn shape of the object is kept until scale 7. After that only the match with the source decides how the fur looks.

The tenth of the object that shows the edit most clearly does not read the source at all (closed eyes must not read open eyes).

**Look closer.** A face is only a few cells large. So the object is painted once more in windows of half the picture, two times enlarged,
with the same reading. At the end every part takes the mean colour of its source part again, and the edge around the object is painted.

**Only a part in the mask.** If less than half of the object lies in the mask (only the head), the prompt simply draws inside the
mask, with 3, 2 or 1 copied scales.

## 7. Does the edit show?

The model scores the canvas itself: how much better does it fit the target prompt than the source prompt, compared with the source
picture? $\ell(x \mid t)$ is the mean log-probability of the bits of a cell of picture $x$ under prompt $t$:

$$d(x) = \ell(x \mid \text{target}) - \ell(x \mid \text{source}), \qquad
s = 1000 \cdot \operatorname{mean}_{\text{top 5 \% of the cells}} \big( d(\text{canvas}) - d(\text{source picture}) \big)$$

A new part is tried with 3, 2 and 1 copied scales, and, if most of the object lies in the mask, also as a free drawing (section 6).
Fewer copied scales make the edit stronger but cost identity. So **the most careful canvas that reaches three quarters of the
best score** is used, and only this one is painted.

## 8. Fixed numbers, the same for every image

| number | value | meaning |
|---|---|---|
| `NEW_OBJECT`, `NEW_PART`, `FREE` | 2; 3, 2, 1; 2, 1 | copied scales in the sketches |
| `SKETCH`, `SKETCHES` | 10, 4 | last scale of a sketch; sketches per number of copied scales |
| `GUIDE`, `PUSH` | 4; 4 and 2 | $g$ and $p$ of section 2 (pose, part) |
| `SHOWS`, `COMPLETE` | 2/3, 0.9 | how clear and how complete a chosen sketch must be, compared with the best one |
| `STEP` | 70 % | size of the picture after the step back |
| `SMOOTH` | 6 % | size below which a detail is texture |
| `PAINT`, `NEARLY` | 4, 6 | copied scales of the painting; of a picture that is nearly right (close-up, new part) |
| `HOLD` | 7 | an object that stays the same keeps its drawn shape until this scale |
| `PART_BLOCK`, `PART_SCALE` | 8, 10 | where the features tell the parts of an object |
| `LOOK_FROM`, `LOOK_TO` | 9, 11 | the scales that read the source |
| `LOOK` | 0.85 | how much of the values comes from the source (half of it if a match is unsure) |
| `VISIBLE`, `CLEAR` | 24, 3/4 | smallest score of a visible edit; share of the best score that is clear enough |
| `UNSURE` | 0.1 | how much the colour of an unsure match counts |
| `HALF`, `SCENE` | 1/2, 1/3 | every "most of" and "half" in the text; so much of a background is a new scene |

## 9. Results on IMBA

97 of the 104 cases, all with the same settings and one random seed. The 7 cases with real people were not run. "Version 2" is our
older and much longer method (`docs/TWIN_EDIT.md`). "Before" is this method on the morning of 1 January 2027. The ChatGPT pictures
are only a reference; the method never sees them.

- **CLIP:** does the picture fit the target prompt?
- **LPIPS, DreamSim, RMSE:** how much changed outside the mask? An object that grows or moves out of the mask costs points.
- **Identity:** are the parts of the source object found again in the result? (DINO ViT-B/8, best match of every patch)

| cases | method | CLIP L/14 ↑ | CLIP B/16 ↑ | LPIPS ↓ | DreamSim ↓ | RMSE ↓ | Identity ↑ |
|---|---|---|---|---|---|---|---|
| all (97) | version 2 | 25.27 | 30.79 | **.045** | **.079** | **15.39** | .647 |
|  | before | 25.42 | 30.76 | .062 | .096 | 18.79 | **.652** |
|  | **this method** | **26.11** | **31.30** | .069 | .103 | 19.46 | .589 |
|  | ChatGPT | 26.39 | 31.07 | .179 | .106 | 23.34 | .671 |
| new pose (38) | version 2 | 24.78 | 30.44 | **.058** | **.119** | **18.67** | **.671** |
|  | before | 24.84 | 30.35 | .114 | .188 | 30.39 | .649 |
|  | **this method** | **26.09** | **31.15** | .125 | .201 | 32.06 | .558 |
|  | ChatGPT | 25.72 | 30.77 | .199 | .154 | 26.31 | .693 |
| new object or part (59) | version 2 | 25.58 | 31.02 | .037 | .053 | 13.28 | .632 |
|  | before | 25.80 | 31.03 | **.028** | **.036** | **11.32** | **.654** |
|  | **this method** | **26.13** | **31.39** | .033 | .040 | 11.35 | .610 |
|  | ChatGPT | 26.83 | 31.27 | .166 | .075 | 21.42 | .658 |

(Bold: the best of our three methods.)

What the numbers say:

- **Better: the edit itself.** CLIP is the best of our three methods in both groups. For new poses it is at the level of ChatGPT
  (26.09 and 25.72).
- **Worse: the identity number, above all for poses** (.558; before .649, version 2 .671, ChatGPT .693). There are two reasons, and we did
  not measure how much each one weighs. The older methods copied more of the source, also where it did not belong: a second face counts as
  "found again". But ChatGPT has clean faces and a high number, so a part of the loss is real: the exact pattern of the coat is not kept
  as well as it could be.
- **Worse: the background of poses** (LPIPS .125, version 2 .058). The new body often leaves the mask, and the old place has to be filled.
- **New objects and parts:** the background is as good as before (RMSE 11.35 and 11.32; LPIPS and DreamSim are slightly worse) and better
  than in version 2.

**By eye.** The AI assistant that built the method looked at all 97 results. "Good" means: the edit is there and no clear defect is visible
at this size. This is one opinion, not a user study.

| | good | partly good | failed |
|---|---|---|---|
| new pose (38) | 20 | 12: 2, 9, 12, 42, 56, 57, 58, 59, 79, 80, 81, 99 | 6: 8, 11, 35, 47, 77, 87 |
| new object or part (59) | 34 | 19: 15, 16, 39, 45, 48, 49, 51, 63, 66, 67, 68, 70, 71, 76, 83, 89, 90, 95, 96 | 6: 25, 46, 50, 65, 74, 103 |

So 54 of 97 are good, 31 partly good and 12 failed. Before it was 44, 37 and 16 (poses: 14, 16 and 8). The big change is in the faces of the
poses: no second muzzle (37), no lost eyes (58), no third ear (0). Some cases that were good before are only partly good now: 9 and 59 (poses),
51, 63, 68, 71 and 95 (new parts). The same AI assistant judged both versions and knew which one was which.

**Not a blind test.** All 97 cases were looked at while the method was built, and some rules were chosen because of some of them. Only one
random seed was run with the final version; with another seed single pictures will be different.

## 10. What does each step give?

These small tests were made while the method was built, on the same canvases, with one setting changed at a time. Judged by eye by the AI
assistant; the numbers are the identity score.

| question | cases | answer |
|---|---|---|
| The object is painted only close up, or first in the whole picture and then close up? | 0, 40, 43, 57, 58 | twice is clearly closer to the source (the big muzzle of the teddy bear, the coat of the shepherd) |
| Unsure parts read fully, half, or nothing? | 0, 3, 41, 43, 57, 58, 85 | fully: two noses (58), a smeared face (85). Nothing: the coat gets lost. Half: clean |
| The reading starts at scale 5 or 9? | 11, 42, 58, 0, 57 | at 5 a wing (11) and a paw (42) become a second head; at 9 they do not. Identity of 6 poses: .512 and .507, so nothing is lost |
| The reading ends at scale 13 or 11? | 0, 40, 43, 57, 58 | at 11 the eyes and whiskers are sharper; identity .539 and .539 |
| The drawn shape is kept until scale 7, 8, 9 or 10? | 11, 42 | no difference in the shape; the longer it is kept, the more stripes of the sketch stay in the coat |
| The cut-out of a pose uses the words, the features, or both? | 11, 41, 43, 56, 57, 58 | words alone lose legs, features alone lose pale parts, both together are complete |

Measured with the version before, on all 59 or 14 cases: the texture of the sketch instead of the source makes a replaced object fit the
prompt better (CLIP 27.27 against 26.87), and a whole object that is drawn anew is better when the old one is taken away first (24.43
against 24.16).

## 11. Cost

On one RTX 5090: about 10 s for a replaced object, 20 to 50 s for a new part (12 to 20 sketches, one painting) and 20 to 40 s for a new
pose (8 sketches, one painting). 14 GB of GPU memory.

## 12. Known limits

- **The exact coat.** The colours and the kind of fur stay, the exact pattern of stripes and spots often does not (the giraffe in 36, the
  bear in 59). The identity number shows it.
- **The asked pose is sometimes not drawn,** and the result is a clean picture of the wrong pose: a bird that looks back (8) or cleans its
  feathers (11), a giraffe with a very short neck (35), a sitting flamingo (47), an elephant on two legs (87).
- **Other edits the model does not draw:** a half eaten pizza (77 is only cut into slices), a chair sawed in half (46), a peeled banana (50), a
  pet door (65), the number 17
  on a door (25), a table lamp in the place of a glass (103). More sketches do not help.
- **Extra or misplaced body parts** still happen in difficult poses: a tail too many (2), a tail at the neck (81), a loose piece at the
  head (47).
- **Two animals mix:** the legs of the goat get the colours of the cat (79).
- **Parts of the sketch that do not belong to the object come along:** fog between the dogs (74), fur around the apron (16), a piece of
  another sky behind the rider (95), a second horse (70).
- **The old object shines through:** its wheels below the new car (90), an empty wheel arch (89), a soft mark behind the neck (96).
- **A new pose changes more of the background** than version 2.
