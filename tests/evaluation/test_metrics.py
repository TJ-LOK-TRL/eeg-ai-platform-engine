# tests/evaluation/test_metrics.py
"""Tests for src/evaluation/metrics.py: the paradigm selects the extra metrics."""
from typing import Union

import numpy as np
import pytest

from src.datasets.core.paradigm import Paradigm
from src.evaluation.metrics import EEGMetrics

Y_TRUE = np.array([0, 1, 2, 3, 0, 1, 2, 3])
Y_PRED = np.array([0, 1, 2, 0, 0, 1, 3, 3])
Y_PROB = np.eye(4)[Y_PRED] * 0.7 + 0.075


class TestParadigm:
    @pytest.mark.parametrize('paradigm', [Paradigm.IS, 'ImaginedSpeech', 'imagined_speech', 'IS'])
    def test_imagined_speech_adds_top_k(self, paradigm: Union[Paradigm, str]) -> None:
        # A dataset's paradigm (Paradigm.IS) and the old names select the same metrics.
        assert 'top_k_accuracy' in EEGMetrics(paradigm=paradigm).compute(Y_TRUE, Y_PRED, Y_PROB)

    def test_motor_imagery_has_no_extras(self) -> None:
        assert 'top_k_accuracy' not in EEGMetrics(paradigm=Paradigm.MI).compute(Y_TRUE, Y_PRED, Y_PROB)
        assert 'top_k_accuracy' not in EEGMetrics().compute(Y_TRUE, Y_PRED, Y_PROB)

    def test_unknown_paradigm_raises(self) -> None:
        with pytest.raises(KeyError):
            EEGMetrics(paradigm='p300')
