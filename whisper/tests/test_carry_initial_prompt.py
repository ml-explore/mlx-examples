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

    def encode(self, text):
        return [101, 102]

    def decode(self, tokens):
        return " ".join(str(t) for t in tokens)

    def split_to_word_tokens(self, tokens):
        return [], []


class _DummyModel:
    is_multilingual = True
    num_languages = 1
    dims = SimpleNamespace(n_text_ctx=448, n_audio_ctx=1500, n_audio_state=384, n_mels=80)

    def __init__(self, seen_prompts):
        self._seen_prompts = seen_prompts

    def embed_audio(self, mel):
        return mel

    def decode(self, mel_segment, options):
        self._seen_prompts.append(list(options.prompt or []))
        return SimpleNamespace(
            tokens=[10, 20, _DummyTokenizer.eot],
            temperature=0.0,
            avg_logprob=-0.1,
            compression_ratio=1.0,
            no_speech_prob=0.0,
        )


class TestCarryInitialPrompt(unittest.TestCase):
    def test_carry_initial_prompt_preserved_after_reset(self):
        seen_prompts = []

        # 2 windows of audio (2 * 3000 mel frames -> 2 * 3000 * 160 = 960000 samples)
        audio = np.zeros(3000 * 160 * 2, dtype=np.float32)

        with patch.object(transcribe_mod.ModelHolder, "get_model", return_value=_DummyModel(seen_prompts)), \
             patch.object(transcribe_mod, "get_tokenizer", return_value=_DummyTokenizer()), \
             patch.object(transcribe_mod, "log_mel_spectrogram", return_value=mx.zeros((9000, 80))):
            transcribe_mod.transcribe(
                audio,
                initial_prompt="custom term",
                carry_initial_prompt=True,
                condition_on_previous_text=False,
                temperature=0.0,
                language="en",
                verbose=None,
            )

        self.assertGreaterEqual(len(seen_prompts), 2)
        for p in seen_prompts:
            self.assertEqual(p[:2], [101, 102])


if __name__ == "__main__":
    unittest.main()
