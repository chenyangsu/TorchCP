# Copyright (c) 2023-present, SUSTech-ML.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch

from torchcp.classification.predictor import SplitPredictor
from torchcp.classification.score import SAPS


def test_saps_deterministic_single_matches_all_label():
    saps = SAPS(weight=0.2, score_type="identity", randomized=False)
    probs = torch.tensor(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.3, 0.5],
        ],
        dtype=torch.float32,
    )
    all_scores = saps(probs)

    for cls in range(probs.shape[1]):
        labels = torch.full((probs.shape[0],), cls, dtype=torch.long)
        single_scores = saps(probs, labels)
        assert torch.allclose(single_scores, all_scores[:, cls])


def test_saps_deterministic_split_predictor_coverage():
    n = 200
    probs = torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32).repeat(n, 1)
    labels = torch.zeros(n, dtype=torch.long)
    labels[:10] = 1

    predictor = SplitPredictor(
        score_function=SAPS(weight=0.2, score_type="identity", randomized=False),
        alpha=0.1,
    )
    predictor.calculate_threshold(probs, labels, alpha=0.1)
    pred_sets = predictor.predict_with_logits(probs)

    coverage = pred_sets[torch.arange(n), labels].sum().item() / n
    assert coverage >= 0.90
    assert pred_sets.sum(dim=1).float().mean().item() >= 1.0
