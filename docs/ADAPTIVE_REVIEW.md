# Advisory evidence review

This optional research command asks one question per item. Should a reviewer look at this field, region or proposed patch label? An ACCEPT is a recommendation to retain the current proposal. A REVIEW requests human inspection. Neither action removes a field, approves a region, changes a mask, clears a queue or releases a measurement. Existing launchers and the workbench keep their original behaviour.

## Run locally

From the repository root, with the analysis requirements installed, create a local JSON Lines manifest alongside the images. Use a fresh output filename for each run. Run A without any model.

```sh
python -m flakepipeline.review_cases inputs/cases.jsonl review-A.jsonl
```

For vision review, run a trusted OpenAI-compatible vision server on IPv4 loopback with PNG input and strict JSON Schema support. For example, start llama-server with the Qwen3-VL-4B-Instruct Q4_K_M model and its matching Q8_0 projector. Supply both local file paths. No weights or server are bundled.

```sh
llama-server -m Qwen3VL-4B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf --host 127.0.0.1 --port 19387 -c 8192 -np 1 --no-webui
python -m flakepipeline.review_cases inputs/cases.jsonl review-D.jsonl --arms D
python -m flakepipeline.review_cases inputs/cases.jsonl matched.jsonl --arms ABCD
```

The client sends images and whitelisted facts only to 127.0.0.1. It sends no API credentials and follows no redirects. The optional `--port` controls the local port. The client requests temperature 0, seed 17 and a maximum of 96 output tokens. Record the server build, model and projector file hashes separately. A model identifier alone cannot authenticate a server or ensure bitwise reproducibility.

## Inputs

Supply trusted, pre-matched RGB images under the manifest directory. Use opaque IDs. Put one object on each line. These synthetic examples specify the expected fields.

```jsonl
{"id":"F1","kind":"field","image":"field.png","focus":8.0,"focus_ref":20.0,"contrast":14.1}
{"id":"R1","kind":"region","image":"crop.png","mask":"prediction.png","solidity":0.92,"bbox_fill":0.31,"pct_of_all_crystal":0.44}
```

- For fields use the matching acquisition's focus score, reference and contrast from [focus_metrics.py](../flakepipeline/focus_metrics.py). Use consistent acquisition and sampling scales. The fixed rule refers textured images with focus below the larger of 4 and 0.4 times the reference, or at least five weak textured blocks in a three-by-three grid. Low texture alone does not count as blur.
- For regions use the paired optical and predicted RGB crops from [region_agents.py](../flakepipeline/region_agents.py) with the candidate's geometry. The fixed check supplies predicted shape and mask. The rule flags solidity below 0.85 or bounding-box fill at least 0.5. All arms flag candidates at or above 1 percent of the predicted crystal area. This area proxy is hidden from the model. These development thresholds need calibration before use elsewhere.
- Both tasks can offer a larger central view or the corner with highest grayscale contrast when the stored image is large enough. A gray border pads very narrow views. These views come from one stored photo. They cannot establish agreement between independent acquisitions. No native overlap or replacement view is assumed.
- Include `image_sha256` and `mask_sha256` for digest checks. The provider must verify the coordinate match, acquisition identity, coverage, mask origin and scale before constructing the manifest. Equal dimensions and matching digests alone cannot establish co-registration. Only use predicted masks. Keep annotations, acquisition names, prior votes and expected results separate.

A patch record uses a 384 × 384 native crop with a yellow outline around an unobscured 13 × 13 target, a proposed majority class and previously measured tool outputs. The fixed check uses an external calibration of the probability of a proposal passing the majority test. Fit calibration parameters on separate fields. The context check uses predicted class shares in a 49 × 49 neighbourhood. The contrast check compares median RGB with separate historical colour anchors. Supply a valid record for every available tool as in this synthetic example.

```jsonl
{"id":"P1","kind":"patch","image":"marked.png","proposal":"2L","tools":{"confidence":{"proposed_mean_probability":0.51,"rival":"1L","rival_mean_probability":0.49,"predicted_share":0.61,"calibrated_accept_probability":0.48,"accept_threshold":0.5},"context":{"window_px":49,"dominant":"2L","proposal_share":0.7,"class_shares":{"BG":0,"1L":0.3,"2L":0.7,"TL":0}},"contrast":{"median_rgb":[101,100,100],"nearest_anchor":"2L","distances_rgb":{"BG":89,"1L":20,"2L":11,"TL":60}}}}
```

## Interpretation

| Arm | First judgement | Extra observation | Final action |
| --- | --- | --- | --- |
| A | No vision model | Fixed check | Rule plus guard |
| B | Single visual pass | None | First proposal plus guard |
| C | Same first pass | Fixed check | Reassess, then apply guard |
| D | Same first pass | Model-selected check | Reassess, then apply guard |

The controller dispatches a named, read-only tool. It never executes model-generated code. A second call receives the original view, earlier action and feature, and the actual check result. The second call cannot request another check. Missing or invalid observations, transport errors and malformed replies lead to REVIEW. Invalid primary inputs stop the command. A partial output after an interrupted run must be reconciled against all input IDs before analysis.

In matched mode each distinct observation and each identical model request within a case runs once. Logical call counts by arm therefore differ from the physical request count in `calls`. The output records the initial proposal, chosen check, input hashes, evidence, final action, guard, actual call times and token counts. Keep traces private. Equal observation caps do not guarantee equal compute time. The standalone command does not log active human time.

Compare D with C for evidence selection and D with a calibrated A for practical utility. Evaluate the same cases against separately held references. Count misses, unnecessary referrals and corrections in both directions. Report a matched human budget, including the tie rule. The number of changed actions cannot establish improvement. A fixed check matching the most frequently chosen tool is a useful additional control.

## Optional patch controller with evidence checks

Use this Python API for development on pre-bound patches. The original CLI and its A–D policies are unchanged. Keep a fixed colour check and a deterministic score as controls. The new policy can miss more reviewable cases even when total referrals decrease. It is experimental and has no authority over the workbench.

Install the analysis profile and scikit-learn in your research environment to fit the score. The supplied synthetic calibration test also needs scikit-learn. Segmentation still uses the original checkpoint at native resolution. No calibration set or fitted weights are distributed.

```python
from flakepipeline.local_vision import LocalVision
from flakepipeline.patch_review import patch_case
from flakepipeline.reliable_review import ORDER, probe, review
from flakepipeline.review_calibration import fit

# Build one numeric example for each annotated calibration patch.
def example(field_id, rank, crops, proposal, matching_pixels, anchors):
    obs = probe(**crops, proposal=proposal, anchors=anchors)
    return dict(id=field_id, rank=rank, features=obs.features,
                accept=int(matching_pixels >= 85))

# calibration_rows contains trusted examples from other fields.
score, cutoff, audit = fit(calibration_rows)
case = patch_case(dict(id=key, proposal=proposal, tools={}), marked_png)
result = review(case, LocalVision(), score, cutoff, anchors=anchors, **crops)
# A separate deterministic control uses the same features and frozen cutoff.
obs = probe(**crops, proposal=proposal, anchors=anchors)
control = "ACCEPT" if not case.guard and score(obs.features) >= cutoff else "REVIEW"
```

Bind the PNG, class, full-resolution field and centre before calling the API. The caller must verify image identity and alignment. The centre 13 × 13 pixels must correspond to the marked patch in the PNG. The candidate must win at least 102 of those 169 predicted labels and have the largest mean posterior. Supply four distinct reference RGB triplets in checkpoint order (`BG, 2L, 1L, TL`), fitted on separate fields. Supply these three arrays in `crops`.

| Key | Shape | Meaning |
| --- | --- | --- |
| `rgb` | 49 × 49 × 3 | Unsigned 8-bit RGB centred on the candidate |
| `native` | 4 × 49 × 49 | Float probabilities from the full native field in checkpoint order |
| `reflected` | 4 × 49 × 49 | Run the same predictor on the horizontally reflected full field, restore the original orientation and crop at the same coordinates |

1. Keep the 13 × 13 target fixed. Consider successive rings to widths 17, 25, 33 and 49. Stop when median RGB shifts by more than 12 units, the proposal loses the lead in the ring, or its predicted share differs from the centre by over 0.25. Only admitted surroundings enter the ring summary. A width of 13 means the score has no ring data.
2. Compute the diagnostic features for every patch. The first request retains the original patch menu for paired comparisons. Its choice is provisional. The revised controller checks the requested evidence before sending a single result to the second call. Colour needs a close anchor, separation from its rival and at least 65% pixel agreement with that anchor. Context needs an admitted ring and stable predictions. Stability requires at most 25% changed labels and mean total variation at most 0.15. If the requested check fails, try colour, then stability, then eligible context. If none pass, show the model the disagreement. Reflection measures sensitivity to orientation and gives no independent ground truth.
3. Fit on separate fields with exactly one rank-zero target per field. Additional patches from that field stay in its fold. The fitted score combines an extremely randomized tree ensemble (75%) and regularized logistic regression (25%). On held-out rank-zero examples choose the threshold that minimizes the larger of the false referral rate divided by 0.30 and the miss rate divided by 0.45. Report this as development calibration. Validate separately by growth or specimen.
4. The calibrated rule uses all probe features. A second visual judgement decides only within the open interval of ±0.035 around the cutoff. The deterministic control uses no visual judgement. Input failures, invalid answers and existing review guards trigger referral. Inspect the trace fields `windows`, `reason`, `tool`, `deterministic`, `used_second` and `action` to distinguish a changed check from a changed decision.

Count the additional segmentation pass and feature extraction when comparing compute cost. Always report missed and unnecessary referrals separately and compare the model's changes against the same score without a model. Do not equate archive agreement with physical layer accuracy.
