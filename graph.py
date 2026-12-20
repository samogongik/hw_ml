"""Assignment 2.1, variant 4. Manual reverse-mode differentiation."""
import torch
from torch import nn


class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([0.950, 0.288], dtype=torch.float32))

    def forward(self, x1, x2, x3):
        w0, w1 = self.w[0], self.w[1]
        r1 = 3 * w0 + x3 * w1 + 1
        r2 = x2 ** 3 * w1 / w0
        r3 = w0 * (x3 + w1 ** 2)
        return (r1 - r3) * x3 * r2 / r1

    @torch.no_grad()
    def your_forward_backward(self, x1, x2, x3, grad_output=None):
        """Set w.grad to the VJP (sum of outputs by default), without autograd.

        x1 is unused. x2 and x3 are data, so no input gradients are computed.
        Gradients overwrite w.grad, matching the homework's interface.
        """
        w0, w1 = self.w[0], self.w[1]
        cube = x2 ** 3
        square = w1 ** 2
        r1 = 3 * w0 + x3 * w1 + 1
        r2 = cube * w1 / w0
        r3 = w0 * (x3 + square)
        difference = r1 - r3
        del r3
        product = difference * x3
        del difference
        numerator = product * r2
        root = numerator / r1
        del numerator

        # Reverse the quotient, product and difference nodes.
        upstream = torch.ones_like(root) if grad_output is None else grad_output
        dnumerator = upstream / r1
        dr1 = -upstream * root / r1
        del upstream, r1
        dr2 = dnumerator * product
        del product
        ddifference = dnumerator * r2 * x3
        del dnumerator
        dr1 = dr1 + ddifference
        dr3 = -ddifference
        del ddifference

        # r3 = w0 * (x3 + w1**2)
        dw0 = (dr3 * (x3 + square)).sum()
        dw1 = (dr3 * w0 * (2 * w1)).sum()
        del dr3, square
        # r2 = cube * w1 / w0
        dw0 = dw0 - (dr2 * r2 / w0).sum()
        dw1 = dw1 + (dr2 * cube / w0).sum()
        del dr2, r2, cube
        # r1 = 3*w0 + x3*w1 + 1
        dw0 = dw0 + (3 * dr1).sum()
        dw1 = dw1 + (x3 * dr1).sum()
        del dr1
        self.w.grad = torch.stack([dw0, dw1])
        return root

    # The assignment uses both names; support both.
    my_forward_backward = your_forward_backward
