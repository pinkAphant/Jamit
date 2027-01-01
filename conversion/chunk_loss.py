"""Bound vocabulary-projection memory for a frozen, tied language head."""
import torch


def head_backward(head, states, targets, divisor, chunk=128):
    # The frozen vocabulary projection is too large to retain every logit.
    # Accumulate gradients on a leaf, then backprop through the backbone once.
    if any(p.requires_grad for p in head.parameters()):
        raise ValueError('Output head must be frozen')
    leaf = states.detach().requires_grad_()
    total = states.new_zeros((), dtype=torch.float32)
    for i in range(0, len(targets), chunk):
        logits = head(leaf[i:i+chunk])
        loss = torch.nn.functional.cross_entropy(logits.float(), targets[i:i+chunk], reduction='sum')
        total += loss.detach()
        (loss / (len(targets) * divisor)).backward()
        del logits, loss
    if not total.isfinite():
        raise ValueError('Nonfinite loss')
    states.backward(leaf.grad)
    return total.item() / len(targets)
