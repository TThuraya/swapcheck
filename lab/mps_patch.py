"""Work around a PyTorch 2.9 MPS backward failure in transformers' SegformerDWConv, which calls .view on a
transposed (non-contiguous) tensor. Same computation with .reshape; forward results are unchanged."""
from transformers.models.segformer import modeling_segformer as ms


def _dwconv_forward(self, hidden_states, height, width):
    batch_size, seq_len, num_channels = hidden_states.shape
    hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, num_channels, height, width)
    hidden_states = self.dwconv(hidden_states)
    return hidden_states.flatten(2).transpose(1, 2)


ms.SegformerDWConv.forward = _dwconv_forward


# PyTorch 2.9 MPS: NativeBatchNormBackward fails on non-contiguous gradients (seen in the SegFormer decode head).
import torch
import torch.nn as nn


class _ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.contiguous()


_bn_forward = nn.BatchNorm2d.forward


def _bn_forward_contiguous(self, x):
    return _ContiguousGrad.apply(_bn_forward(self, x.contiguous()))


nn.BatchNorm2d.forward = _bn_forward_contiguous
