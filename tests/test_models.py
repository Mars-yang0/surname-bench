import unittest

import torch

from name_classification.models import CharacterClassifier, ModelShape, collate, encode, make_vocabulary


class CharacterClassifierTests(unittest.TestCase):
    def test_right_padding_does_not_change_a_prediction(self):
        torch.manual_seed(1)
        vocabulary = make_vocabulary(["al", "alexandra"])
        short = (encode("al", vocabulary), 0)
        long = (encode("alexandra", vocabulary), 1)
        for kind in ("rnn", "gru"):
            model = CharacterClassifier(kind, len(vocabulary) + 2, 2, ModelShape())
            model.eval()
            single, lengths, _ = collate([short])
            batch, batch_lengths, _ = collate([short, long])
            with torch.inference_mode():
                torch.testing.assert_close(model(single, lengths)[0], model(batch, batch_lengths)[0])


if __name__ == "__main__":
    unittest.main()
