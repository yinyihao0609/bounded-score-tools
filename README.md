# Bounded score reranking

This partial research code release implements one postprocessing step for a fixed list of 3D detections. It takes the detector outputs and eight verifier logits per selected candidate as inputs. It contains no detector, trained weights, image processing, training pipeline, evaluation data or patient records. It cannot reproduce end-to-end results on its own.

## Run the synthetic tests

Use Python 3.9 or later with NumPy.

```sh
python -m pip install numpy
python -m unittest -v
```

## Example

```python
from bounded_score import rerank

candidates = [
    {"candidate_id": "a", "raw_logit": 0.0, "score": 0.5},
    {"candidate_id": "b", "raw_logit": 0.0, "score": 0.5},
]
views = {"a": [-1.0] * 8, "b": [1.0] * 8}
result = rerank(candidates, views)
assert [r["candidate_id"] for r in result] == ["b", "a"]
```

Call the function once per scan with at most 300 boxes after non-maximum suppression. Ties are resolved by the string form of the candidate ID. The top 48 candidates, or all candidates in a shorter list, receive a correction based on the mean of the eight logits. The views represent four quarter-turns in each of two axial orientations.

The updated logit is `raw_logit + 1.5 * tanh(mean_logit / 2)`. The sigmoid converts it to a probability. Other candidates keep their original scores and can change rank. Coordinates pass through unchanged. The function returns new dictionaries with the original rank, original logit, mean verifier logit and updated score. The implementation is adapted from the research pipeline for standalone use. All examples are synthetic.
