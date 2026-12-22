"""Bounded reranking of fixed candidates from eight precomputed verifier logits."""

from math import exp, isfinite, tanh

import numpy as np


def _rank(row):
    return -float(row["score"]), str(row["candidate_id"])


def rerank(candidates, views_by_id):
    """Return new rows in score order. Inputs represent one scan, after NMS.

    Each row needs candidate_id, raw_logit and score. Extra fields pass through.
    Supply one vector of eight logits per selected ID, using original ID types.
    """
    rows = sorted(candidates, key=_rank)
    if len(rows) > 300:
        raise ValueError("Expected at most 300 post-NMS candidates")
    if len({str(c["candidate_id"]) for c in rows}) != len(rows):
        raise ValueError("Candidate IDs must be unique within a scan")

    result = []
    for rank, box in enumerate(rows, start=1):
        z1 = float(box["raw_logit"])
        prob = float(box["score"])
        if not isfinite(z1) or not 0 <= prob <= 1:
            raise ValueError("Expected a finite logit and a probability in [0, 1]")
        z, z3 = z1, None
        if rank <= 48:
            views = np.asarray(views_by_id[box["candidate_id"]], dtype=np.float64)
            if views.shape != (8,) or not np.isfinite(views).all():
                raise ValueError("Expected exactly eight finite verifier logits")
            z3 = float(views.mean())
            z = z1 + 1.5 * tanh(z3 / 2)
            prob = 1 / (1 + exp(-z)) if z >= -700 else exp(z) / (1 + exp(z))
        result.append(dict(box, raw_logit=z, score=prob, stage1_rank=rank,
                           refined=z3 is not None, z_stage1=z1, z_3d=z3, z_final=z))
    return sorted(result, key=_rank)
