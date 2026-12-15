import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlx_whisper import cli


class TestCliMultiFileOutputName(unittest.TestCase):
    def test_multiple_audio_files_keep_distinct_output_stems(self):
        written_names = []

        def _fake_writer(result, name, **kwargs):
            written_names.append(name)

        with patch.object(sys, "argv", ["mlx_whisper", "a.wav", "b.wav", "-o", "/tmp"]), \
             patch.object(cli, "get_writer", return_value=_fake_writer), \
             patch.object(cli, "transcribe", return_value={"text": "ok", "segments": []}):
            cli.main()

        self.assertEqual(written_names, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
