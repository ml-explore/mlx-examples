import sys
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlx_whisper.decoding import DecodingOptions, DecodingTask


class _FakeTokenizer:
    eot = 999
    no_speech = None
    sot_sequence = [997]
    sot_index = 0
    no_timestamps = 996
    timestamp_begin = 1000
    language = "en"
    non_speech_tokens = ()


class TestDecodeCancelEvent(unittest.TestCase):
    def test_main_loop_aborts_immediately_when_cancel_event_is_set(self):
        event = threading.Event()
        event.set()

        task = DecodingTask.__new__(DecodingTask)
        task.options = DecodingOptions(sample_len=16, cancel_event=event)
        task.sample_len = 16
        task.n_ctx = 64
        task.n_group = 1
        task.sot_index = 0
        task.tokenizer = _FakeTokenizer()
        task.logit_filters = []
        task.decoder = SimpleNamespace(update=lambda t, l, s: (t, mx.array(False), s))
        task.inference = SimpleNamespace(logits=lambda tokens, audio: mx.zeros((1, 1, 1024)))

        with self.assertRaises(TimeoutError):
            task._main_loop(mx.zeros((1, 4, 16)), mx.array([[997]]))


if __name__ == "__main__":
    unittest.main()
