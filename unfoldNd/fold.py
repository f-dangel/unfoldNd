"""Generalization of fold operation."""

import torch

from unfoldNd.utils import _get_kernel_size_numel, _get_numel_from_shape, _tuple


class FoldNd(torch.nn.Module):
    """Combines an array of sliding local blocks into a large containing tensor.

    Also known as col2im.

    PyTorch module that accepts 3d, 4d, and 5d tensors. Acts like ``torch.nn.Fold``
    for a 4d input. Scatters sliding blocks to their positions in the result.

    See docs at https://pytorch.org/docs/stable/generated/torch.nn.Fold.html.
    """

    def __init__(self, output_size, kernel_size, dilation=1, padding=0, stride=1):
        super().__init__()

        self._output_size = output_size
        self._kernel_size = kernel_size
        self._dilation = dilation
        self._padding = padding
        self._stride = stride

    def forward(self, input):
        return foldNd(
            input,
            self._output_size,
            self._kernel_size,
            dilation=self._dilation,
            padding=self._padding,
            stride=self._stride,
        )


def foldNd(input, output_size, kernel_size, dilation=1, padding=0, stride=1):
    """Combines an array of sliding local blocks into a large containing tensor.

    Also known as col2im.

    Pytorch functional that accepts 3d, 4d, and 5d tensors. Acts like
    ``torch.nn.functional.fold`` for a 4d input.

    See docs at https://pytorch.org/docs/stable/nn.functional.html#fold.

    Raises:
        ValueError: If ``output_size`` is not specified as ``tuple``. Otherwise
            the fold dimension ``N`` cannot be inferred.
    """
    device = input.device

    if not isinstance(output_size, tuple):
        raise ValueError(f"'output_size' must be tuple. Got {type(output_size)}.")

    N = len(output_size)
    kernel_size = _tuple(kernel_size, N)
    kernel_size_numel = _get_kernel_size_numel(kernel_size)

    batch_size = input.shape[0]
    in_channels_kernel_size_numel = input.shape[1]
    in_channels = in_channels_kernel_size_numel // kernel_size_numel

    # Set up an array containing the locations on the padded image
    padding = _tuple(padding, N)
    padded_output_size = tuple(o + 2 * p for o, p in zip(output_size, padding))
    padded_output_size_numel = _get_numel_from_shape(padded_output_size)
    idx = _fold_indices(
        padded_output_size, kernel_size, _tuple(dilation, N), _tuple(stride, N), device
    )

    # Replicate indices over batch and channels, then scatter the patch values
    # back to the padded image
    input = input.reshape(batch_size, in_channels, -1)
    idx = idx.reshape(1, 1, -1).expand(batch_size, in_channels, -1)

    output = torch.zeros(
        batch_size,
        in_channels,
        padded_output_size_numel,
        device=device,
        dtype=input.dtype,
    )
    output.scatter_add_(2, idx, input)
    output = output.reshape(batch_size, in_channels, *padded_output_size)

    # Remove the pixels that correspond to padding
    for n, (out_n, padding_n) in enumerate(zip(output_size, padding), start=2):
        output = output.narrow(n, padding_n, out_n)

    return output


def _fold_indices(shape, kernel_size, dilation, stride, device):
    """Build flat output indices in kernel-major, then block-major order."""
    if not len(shape) == len(kernel_size) == len(dilation) == len(stride):
        raise ValueError("Expected one kernel size, dilation and stride per dimension.")
    offsets = origins = torch.zeros(1, dtype=torch.long, device=device)
    for size, kernel, dil, step in zip(shape, kernel_size, dilation, stride):
        last_origin = size - 1 - (kernel - 1) * dil
        if min(kernel, dil, step) < 1 or last_origin < 0:
            raise ValueError(
                "Expected positive kernel, dilation and stride and at least one block."
            )
        local = torch.arange(kernel, device=device) * dil
        starts = torch.arange(0, last_origin + 1, step, device=device)
        old, new = _all_pairs(offsets, local)
        offsets = (old * size + new).flatten()
        old, new = _all_pairs(origins, starts)
        origins = (old * size + new).flatten()
    offsets, origins = _all_pairs(offsets, origins)
    return offsets + origins


def _all_pairs(a, b):
    """Pair every entry of the vector ``a`` with every entry of the vector ``b``.

    Returns two tensors of shape ``(len(a), len(b))``: ``a`` repeated along the
    columns and ``b`` repeated along the rows.
    """
    shape = (len(a), len(b))
    return a.unsqueeze(1).expand(shape), b.unsqueeze(0).expand(shape)
