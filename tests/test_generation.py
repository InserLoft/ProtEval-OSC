from proteval.generate import _decode_char_tokens


def test_char_decoder_preserves_invalid_tokens_and_strips_terminal_eos():
    mapping = {1: "A", 2: "C"}
    assert _decode_char_tokens([1, 99, 2, 7, 8], mapping, {7, 8}) == "A?C"
    assert _decode_char_tokens([1, 99, 2], mapping, {7, 8}) == "A?C"
