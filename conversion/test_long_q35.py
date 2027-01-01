"""Compare the long-context backward pass with a full vocabulary loss."""
import unittest
try:
    import torch
except ModuleNotFoundError:
    torch = None


def check_head():
    from chunk_loss import head_backward
    torch.manual_seed(97)
    head = torch.nn.Linear(16, 73).requires_grad_(False)
    x = torch.randn(1, 297, 16, requires_grad=True)
    targets = torch.randint(73, (297,))
    loss = torch.nn.functional.cross_entropy(head(x[0, 23:-1]), targets[24:])
    (loss / 4).backward()
    ref = x.grad.clone()
    x.grad = None
    actual = head_backward(head, x[0, 23:-1], targets[24:], 4)
    torch.testing.assert_close(torch.tensor(actual), loss.detach())
    torch.testing.assert_close(x.grad, ref, atol=1e-8, rtol=1e-5)
    print('max gradient error', (x.grad-ref).abs().max().item())


class LossTest(unittest.TestCase):
    @unittest.skipIf(torch is None,'Needs PyTorch')
    def test_head(self):
        check_head()


if __name__ == '__main__':
    unittest.main()
