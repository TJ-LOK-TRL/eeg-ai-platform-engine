# src/evaluation/metrics.py
from typing import Dict, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, matthews_corrcoef, roc_auc_score,
    average_precision_score, balanced_accuracy_score,
    top_k_accuracy_score, brier_score_loss,
)
from sklearn.preprocessing import label_binarize
from typing import Union

from src.datasets.core.paradigm import Paradigm


class EEGMetrics:
    """
    Classification metrics for EEG paradigms.

    Usage:
        metrics = EEGMetrics(paradigm='imagined_speech')
        result  = metrics.compute(y_true, y_pred, y_prob)
        row     = metrics.to_row(result, subject_id=1, model_name='EEGNet')
    """

    def __init__(
        self,
        paradigm: Union[Paradigm, str] = Paradigm.MI,   # a Paradigm, its value or a member name
        top_k:    int = 3,
        n_bins:   int = 10,
    ):
        self.paradigm = Paradigm.parse(paradigm)
        self.top_k    = top_k
        self.n_bins   = n_bins

    def compute(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Compute metrics for the configured paradigm.

        Args:
            y_true: true labels (n_trials,)
            y_pred: predicted labels (n_trials,)
            y_prob: predicted probabilities (n_trials, n_classes) — required for ROC/PR/ECE
        """
        classes:   np.ndarray = np.unique(y_true)
        n_classes: int        = len(classes)

        metrics: Dict = {
            'accuracy':          float(accuracy_score(y_true, y_pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
            'f1_macro':          float(f1_score(y_true, y_pred, average='macro',    zero_division=0)),
            'f1_weighted':       float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
            'f1_per_class':      {
                str(c): float(s)
                for c, s in zip(
                    classes,
                    f1_score(y_true, y_pred, average=None, zero_division=0, labels=classes),
                )
            },
            'kappa':             float(cohen_kappa_score(y_true, y_pred)),
            'mcc':               float(matthews_corrcoef(y_true, y_pred)),
            'confusion_matrix':  confusion_matrix(y_true, y_pred, labels=classes).tolist(),
            'classes':           classes.tolist(),
        }

        if self.paradigm is Paradigm.IS:
            metrics.update(self._imagined_speech_metrics(y_true, y_prob, classes, n_classes))

        if self.paradigm is Paradigm.CLINICAL:
            metrics.update(self._clinical_metrics(y_true, y_prob, classes, n_classes))

        return metrics

    def to_row(
        self,
        metrics:      Dict,
        subject_id:   Optional[int] = None,
        model_name:   Optional[str] = None,
        dataset_name: Optional[str] = None,
    ) -> Dict:
        """
        Flatten metrics dict to a single CSV row.
        Excludes confusion_matrix, f1_per_class, classes.
        """
        row: Dict = {}
        if dataset_name:      row['dataset']    = dataset_name
        if model_name:        row['model']      = model_name
        if subject_id is not None: row['subject_id'] = subject_id

        skip = {'confusion_matrix', 'f1_per_class', 'classes'}
        for k, v in metrics.items():
            if k not in skip:
                row[k] = round(v, 4) if isinstance(v, float) else v
        return row

    # ------------------------------------------------------------------
    # paradigm-specific helpers
    # ------------------------------------------------------------------

    def _imagined_speech_metrics(
        self,
        y_true:    np.ndarray,
        y_prob:    Optional[np.ndarray],
        classes:   np.ndarray,
        n_classes: int,
    ) -> Dict:
        extras: Dict = {}
        if y_prob is not None and n_classes >= self.top_k:
            extras['top_k_accuracy'] = float(
                top_k_accuracy_score(y_true, y_prob, k=self.top_k, labels=classes)
            )
        return extras

    def _clinical_metrics(
        self,
        y_true:    np.ndarray,
        y_prob:    Optional[np.ndarray],
        classes:   np.ndarray,
        n_classes: int,
    ) -> Dict:
        if y_prob is None:
            return {}

        extras: Dict = {}
        if n_classes == 2:
            y_prob_pos:  np.ndarray = y_prob[:, 1]
            y_true_bin:  np.ndarray = (y_true == classes[1]).astype(int)
            extras['roc_auc'] = float(roc_auc_score(y_true_bin, y_prob_pos))
            extras['pr_auc']  = float(average_precision_score(y_true_bin, y_prob_pos))
            extras['brier']   = float(brier_score_loss(y_true_bin, y_prob_pos))
            extras['ece']     = self._ece_binary(y_true_bin, y_prob_pos)
        else:
            y_true_bin: np.ndarray = label_binarize(y_true, classes=classes)
            extras['roc_auc'] = float(roc_auc_score(y_true_bin, y_prob, multi_class='ovr', average='macro'))
            extras['pr_auc']  = float(average_precision_score(y_true_bin, y_prob, average='macro'))
            extras['brier']   = self._brier_multiclass(y_true_bin, y_prob)
            extras['ece']     = self._ece_multiclass(y_true, y_prob, classes)
        return extras

    def _ece_binary(
        self,
        y_true_bin: np.ndarray,
        y_prob:     np.ndarray,
    ) -> float:
        bins: np.ndarray = np.linspace(0, 1, self.n_bins + 1)
        ece:  float      = 0.0
        for i in range(self.n_bins):
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
            if mask.sum() == 0:
                continue
            acc  = float(np.mean(y_true_bin[mask] == 1))
            conf = float(np.mean(y_prob[mask]))
            ece += (mask.sum() / len(y_true_bin)) * abs(acc - conf)
        return ece

    def _ece_multiclass(
        self,
        y_true:   np.ndarray,
        y_prob:   np.ndarray,
        classes:  np.ndarray,
    ) -> float:
        confidences: np.ndarray = y_prob.max(axis=1)
        predictions: np.ndarray = classes[y_prob.argmax(axis=1)]
        correct:     np.ndarray = (predictions == y_true).astype(float)
        bins:        np.ndarray = np.linspace(0, 1, self.n_bins + 1)
        ece:         float      = 0.0
        for i in range(self.n_bins):
            mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
            if mask.sum() == 0:
                continue
            acc  = float(np.mean(correct[mask]))
            conf = float(np.mean(confidences[mask]))
            ece += (mask.sum() / len(y_true)) * abs(acc - conf)
        return ece

    def _brier_multiclass(
        self,
        y_true_bin: np.ndarray,
        y_prob:     np.ndarray,
    ) -> float:
        return float(np.mean(np.sum((y_prob - y_true_bin) ** 2, axis=1)))
    

# legacy functions
def compute_metrics(y_true, y_pred, y_prob=None, paradigm='motor_imagery', top_k=3) -> Dict:
    return EEGMetrics(paradigm=paradigm, top_k=top_k).compute(y_true, y_pred, y_prob)

def metrics_to_row(metrics, subject_id=None, model_name=None, dataset_name=None) -> Dict:
    return EEGMetrics().to_row(metrics, subject_id, model_name, dataset_name)