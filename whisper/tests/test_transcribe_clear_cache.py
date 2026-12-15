import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
transcribe_mod = importlib.import_module("mlx_whisper.transcribe")


class _DummyTokenizer:
    eot = 999
    no_speech = 998
    sot = 997
    transcribe = 996
    timestamp_begin = 1000
    language = "en"
    all_language_tokens = [995]
    all_language_codes = ["en"]

    def decode(self, tokens):
        return " ".join(str(t) for t in tokens)


class _DummyModel:
    is_multilingual = True
    num_languages = 1
    dims = SimpleNamespace(n_text_ctx=448, n_audio_ctx=1500, n_audio_state=384, n_mels=80)

    def decode(self, mel_segment, options):
        return SimpleNamespace(
            tokens=[10, _DummyTokenizer.eot],
            temperature=0.0,
            avg_logprob=-0.1,
            compression_ratio=1.0,
            no_speech_prob=0.0,
        )


class TestTranscribeClearCache(unittest.TestCase):
    def test_clear_cache_called_after_each_window(self):
        audio = np.zeros(3000 * 160 * 2, dtype=np.float32)
        with patch.object(transcribe_mod.ModelHolder, "get_model", return_value=_DummyModel()), \
             patch.object(transcribe_mod, "get_tokenizer", return_value=_DummyTokenizer()), \
             patch.object(transcribe_mod, "log_mel_spectrogram", return_value=mx.zeros((9000, 80))), \
             patch.object(transcribe_mod.mx, "clear_cache") as mock_clear:
            transcribe_mod.transcribe(audio, temperature=0.0, language="en", verbose=None)
        self.assertGreaterEqual(mock_clear.call_count, 2)


if __name__ == "__main__":
    unittest.main()
