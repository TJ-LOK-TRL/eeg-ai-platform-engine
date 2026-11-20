# tests/datasets/test_inner_speech_derivatives.py
"""InnerSpeech: each stored derivative is read from its own folder at its own sampling rate."""
import pytest

from src.datasets.imagined_speech.inner_speech import InnerSpeech


@pytest.mark.parametrize('derivative, suffix, sfreq', [
    ('official', '', 256.0), ('unfiltered', '_raw', 256.0), ('unfiltered_1024', '_raw_1024', 1024.0), ('ica', '_ica', 256.0),
])
def test_each_derivative_has_its_folder_and_rate(derivative, suffix, sfreq):
    official = InnerSpeech(subjects=[1])
    ds = InnerSpeech(subjects=[1], derivative=derivative)
    assert ds.data_path.name == official.data_path.name + suffix and ds.data_path.parent == official.data_path.parent
    assert ds.specs.sfreq == ds.recording_specs.sfreq == sfreq
    assert ds.specs.n_times == round((ds.tmax - ds.tmin) * sfreq) + 1
    assert InnerSpeech.NATIVE_SFREQ == 256.0


def test_a_given_data_path_is_the_derivative_folder_and_an_unknown_derivative_is_rejected(tmp_path):
    ds = InnerSpeech(subjects=[1], data_path=str(tmp_path), derivative='unfiltered_1024')
    assert ds.data_path == tmp_path and ds.specs.sfreq == 1024.0
    with pytest.raises(ValueError, match='derivative'):
        InnerSpeech(subjects=[1], derivative='filtered')
