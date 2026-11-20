# src/models/nn/architectures/bilstm_gasparini_architecture.py
"""
BiLSTM - Gasparini, Cazzaniga & Saibene (AIxHMI 2022), "Inner speech
recognition through electroencephalographic signals"
(papers/thinkoutloud/inner_speech/Inner_speech_recognition_through_
electroencephalographic_signals.txt). Best model (Table 1/2, 36.1% mean
accuracy on Thinking Out Loud, 4-class Inner Speech, raw all-channel input):
"a BiLSTM layer followed by two dense layers (with ReLU activation
function) and a dense output layer (with softmax activation function).
Two dropout layers were used to reduce overfitting." Their raw EEG signal
was preprocessed by the dataset's own authors (bandpass 0.5-100Hz, notch
50Hz, downsampled ~254Hz) - the same official derivative this repo's
InnerSpeech dataset loads (confirmed: epo.fif info reports highpass=0.5Hz,
lowpass=100.0Hz), unlike NetTraST which used its own unfiltered/no-ICA
version. So no raw-data mismatch concern here - this one should be directly
comparable with this repo's existing data pipeline.

Deviations (the paper never specifies these - "architecture and parameter
choice was performed iteratively by a trial and error process"):
  - hidden_size, num_layers, dense_size, dropout rate: not reported at all.
    Picked to keep total params in the same ballpark as this repo's other
    per-subject NN experiments (~130-190 train trials/fold) rather than the
    NetTraST-sized model that was shown to overfit badly on data this size.
  - SGD is named as the optimizer (matching the paper) but momentum and LR
    are not given - added momentum=0.9 as a standard default.

Input: (batch, times, channels) - via LSTMAdapter.
"""

import torch
import torch.nn as nn

from src.models.nn.blocks.rnn_blocks import RNNBlock


class BiLSTMGaspariniArchitecture(nn.Module):
    def __init__(
        self,
        n_channels:    int,
        n_classes:     int,
        hidden_size:   int   = 128,
        num_layers:    int   = 2,
        rnn_dropout:   float = 0.3,
        dense_size:    int   = 64,
        head_dropout:  float = 0.3,
        bidirectional: bool  = True,
    ):
        super().__init__()
        self.backbone = RNNBlock(
            input_size=n_channels, hidden_size=hidden_size, num_layers=num_layers,
            dropout=rnn_dropout, bidirectional=bidirectional, rnn_type='lstm',
        )
        self.head = nn.Sequential(
            nn.Linear(self.backbone.output_size, dense_size),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(dense_size, dense_size),
            nn.ReLU(),
            nn.Dropout(head_dropout),
        )
        self.classifier = nn.Linear(dense_size, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
