# Simple editing with a next-scale model

Code: `infinity/models/simple_edit.py`. Nothing is trained. Inputs: image, mask, source prompt, target prompt,
`retain_object`.

## The idea

The model draws a picture in 13 scales. The rough scales hold the place, the pose and the main colour. The fine scales
hold fur, face and texture. So an edit is a choice of **what comes from the source and what comes from the prompt**:

| | shape | look |
|---|---|---|
| `retain_object = False` (new object, same place) | source | prompt |
| `retain_object = True` (same object, new pose) | prompt | source |

One rule serves both cases: **keep as much of the source as possible, and let go step by step until the edit shows.**

## The one drawing step

`draw(canvas, area, prompt, copied)`

1. Copy the first `copied` scales from the canvas.
2. Draw the other scales from the target prompt, only inside `area`.
3. Outside `area`, every scale returns to the canvas. The original pixels are put back at the end.
4. An optional `fixed` part inside the area is never redrawn. It is used for the real head.

## `retain_object = False`

Draw inside the mask, with 3 rough scales copied from the source. If the edit does not show, copy only 2.

## `retain_object = True`

1. **Find the head.** Cross-attention shows where the model reads the object word in the source picture. The strongest
   20 % of these places is the part by which the model recognises the object. For animals this is the head.
2. **Sketch the pose.** Copy 2 rough scales, keep the real head, and let the prompt draw a new body for it.
3. **Put it on the real scene.** Cut the object out (the outline also comes from cross-attention), give the body the
   colours of the real body, and place it on the source background with the old object removed.
4. **Paint.** One more drawing step on this picture, with 4 scales copied and the head still fixed. It joins the head,
   the body and the ground.

If the edit does not show, let go of one more thing:

| step | what stays from the source | what is let go |
|---|---|---|
| 1 | 2 rough scales, real head, real colours | the body |
| 2 | 2 rough scales, real colours | the head may change too |
| 3 | 1 rough scale, real colours | one scale less |

## "Does the edit show?"

The model scores the finished picture itself: how much better does it fit the target prompt than the source prompt,
compared with the source picture? A step is accepted from a score of 32 on. If the head was kept, the object word must
also still be read mainly at the real head. Otherwise the model has drawn a second head, and the step is refused. If no
step is accepted, the one with the best score is used.

## Fixed numbers (the same for every image)

| number | value | meaning |
|---|---|---|
| `VISIBLE` | 32 | score from which the edit shows |
| `ONE_HEAD` | 0.7 | share of the source's own head signal that must stay at the head |
| head share | 20 % | strongest object-word places that count as the head |
| room | 6 % | how far a new pose may reach outside the mask |
| rim | 1.5 % | how far a new object may reach outside the mask |
| colour stretch | 0.6 to 1.4 | how much the colour match may shrink or stretch a colour difference |

## Why not more steps?

All sketches of five steps were labelled by eye for the 38 `retain_object = True` cases (does the edit show, is it still
the same animal). Five steps were not better than these three. Other forms of the score (single scales, larger or
smaller parts of the picture) were not clearly better either. The check for a second head does help: it refused step 1 in
six cases, and none of these six pictures was good.
