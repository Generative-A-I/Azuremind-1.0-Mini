import unittest

import torch
import torch.nn.functional as F

from model.gpt import GPTConfig, GPTModel


class GPTLossTest(unittest.TestCase):
    def test_loss_matches_full_sequence_cross_entropy(self) -> None:
        torch.manual_seed(0)
        config = GPTConfig(vocab_size=32, context_length=8, embed_dim=16, num_heads=4, num_layers=2, dropout=0.0)
        model = GPTModel(config)

        input_ids = torch.randint(0, config.vocab_size, (2, 6))
        targets = torch.randint(0, config.vocab_size, (2, 6))

        with torch.no_grad():
            logits = model(input_ids)[0]

        expected_loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), targets.reshape(-1))
        _, loss = model(input_ids, targets)

        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(loss.item(), expected_loss.item(), places=6)


if __name__ == "__main__":
    unittest.main()
