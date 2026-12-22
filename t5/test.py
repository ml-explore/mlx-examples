import unittest

from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from t5 import Tokenizer, stream_decode


def _make_byte_level_bpe_tokenizer() -> Tokenizer:
    vocab = {
        "<pad>": 0,
        "</s>": 1,
        "<extra_id_0>": 2,
        "Ċ": 3,
        "Ġ": 4,
        "print": 5,
        '"': 6,
        "Hello": 7,
        "World": 8,
        "caf": 9,
        "Ã": 10,
        "©": 11,
    }
    backend = HFTokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="</s>",
        additional_special_tokens=["<extra_id_0>"],
    )
    tok = object.__new__(Tokenizer)
    tok._decoder_start_id = 0
    tok._tokenizer = fast_tok
    return tok


def _make_metaspace_tokenizer() -> Tokenizer:
    vocab = {
        "<pad>": 0,
        "</s>": 1,
        "▁Ein": 2,
        "▁lecker": 3,
        "er": 4,
        "▁Apfel": 5,
    }
    backend = HFTokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    backend.decoder = decoders.Metaspace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="</s>",
    )
    tok = object.__new__(Tokenizer)
    tok._decoder_start_id = 0
    tok._tokenizer = fast_tok
    return tok


class TestT5TokenizerDecoding(unittest.TestCase):
    def test_byte_level_bpe_stream_decode(self):
        tok = _make_byte_level_bpe_tokenizer()
        # Mirrors CodeT5+ output for: def print_hello_world():<extra_id_0>
        token_ids = [2, 3, 4, 4, 4, 4, 5, 4, 6, 7, 4, 8, 6, 3, 3]
        expected = '\n    print "Hello World"\n\n'

        self.assertEqual(tok.decode(token_ids), expected)
        self.assertEqual("".join(stream_decode(token_ids, tok)), expected)

    def test_multibyte_utf8_stream_decode(self):
        tok = _make_byte_level_bpe_tokenizer()
        # "café" where "é" (UTF-8 0xC3 0xA9) spans two BPE tokens ("Ã", "©")
        token_ids = [2, 9, 10, 11]
        chunks = list(stream_decode(token_ids, tok))

        self.assertEqual(chunks, ["caf", "é"])
        self.assertEqual("".join(chunks), "café")

    def test_incomplete_utf8_flushed_at_eof(self):
        tok = _make_byte_level_bpe_tokenizer()
        chunks = list(stream_decode([9, 10], tok))

        self.assertEqual(chunks, ["caf", "\ufffd"])

    def test_sentencepiece_stream_decode(self):
        tok = _make_metaspace_tokenizer()
        token_ids = [2, 3, 4, 5]
        expected = "Ein leckerer Apfel"

        self.assertEqual(tok.decode(token_ids), expected)
        self.assertEqual("".join(stream_decode(token_ids, tok)), expected)


if __name__ == "__main__":
    unittest.main()
