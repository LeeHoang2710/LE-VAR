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
   colours of the real body (same mean and spread, no difference stretched more than 1.4 times), and place it on the source background with the old object removed.
4. **Paint.** One more drawing step on this picture with 4 scales copied and the head still fixed. It joins the head,
   the body and the ground.

If the edit does not show, let go a little more:

| step | head | copied scales in the sketch | what may change |
|---|---|---|---|
| 1 | real head kept | 2 | the body |
| 2 | may change | 4 | only details: a yawn, closed eyes |
| 3 | real head kept | 1 | the body, more freely |
| 4 | may move | 2 | the whole pose |
| 5 | may move | 1 | the whole pose, more freely |

Only the sketch is scored, so a refused step is cheap. The last step (paint) runs once, for the chosen sketch.

## "Does the edit show?"

The model scores the sketch on the real scene itself: how much better does it fit the target prompt than the source prompt,
compared with the source picture? The step is accepted from a score of 32 on. If the head was kept, the object word must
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
| painted scales | 4 copied | last drawing step |
