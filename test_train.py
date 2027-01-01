import unittest
import torch
from train import Encoder, adapt, Adapter


class Tests(unittest.TestCase):
    def test_identity_at_init(self):
        base = torch.nn.Linear(48, 48)
        x = torch.randn(2, 48)
        torch.testing.assert_close(base(x), Adapter(base)(x))

    def test_parameter_budget(self):
        enc = Encoder(100)
        model = adapt(enc, "lora")
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 1160)
        self.assertFalse(model[0].q.base.weight.requires_grad)

    def test_padding(self):
        enc = Encoder(100)
        torch.testing.assert_close(enc(torch.tensor([[1, 2]])), enc(torch.tensor([[1, 2, 0]])))

    def test_gradient(self):
        model = adapt(Encoder(100), "lora")
        model(torch.tensor([[1, 2, 3]])).sum().backward()
        self.assertIsNone(model[0].embed.weight.grad)
        self.assertGreater(model[0].v.up.weight.grad.abs().sum().item(), 0)
