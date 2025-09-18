import numpy as np
from .Base import BaseLayer


class Pooling(BaseLayer):

    def __init__(self, stride_shape, pooling_shape):
        super().__init__()
        self.trainable = False

        self.stride_shape = self._to_pair(stride_shape)
        self.pooling_shape = self._to_pair(pooling_shape)

        self.input_tensor = None  
        self._max_indices = None  

    @staticmethod
    def _to_pair(value):
        if isinstance(value, int):
            return (value, value)
        if len(value) == 1:
            return (value[0], value[0])
        return tuple(value)


    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        b, c, in_y, in_x = input_tensor.shape
        pool_y, pool_x = self.pooling_shape
        stride_y, stride_x = self.stride_shape

        out_y = (in_y - pool_y) // stride_y + 1
        out_x = (in_x - pool_x) // stride_x + 1

        output = np.empty((b, c, out_y, out_x), dtype=input_tensor.dtype)
        self._max_indices = np.empty((b, c, out_y, out_x, 2), dtype=np.int32)

        for y_out in range(out_y):
            y_start = y_out * stride_y
            y_end = y_start + pool_y
            for x_out in range(out_x):
                x_start = x_out * stride_x
                x_end = x_start + pool_x
                window = input_tensor[:, :, y_start:y_end, x_start:x_end]
                flat_window = window.reshape(b, c, -1)
                max_flat_idx = np.argmax(flat_window, axis=-1)  # (b, c)
                max_vals = np.take_along_axis(flat_window, max_flat_idx[..., None], axis=-1)
                output[:, :, y_out, x_out] = max_vals.squeeze(-1)
                rel_y = max_flat_idx // pool_x
                rel_x = max_flat_idx % pool_x
                self._max_indices[:, :, y_out, x_out, 0] = y_start + rel_y
                self._max_indices[:, :, y_out, x_out, 1] = x_start + rel_x

        return output

    def backward(self, error_tensor):
        b, c, in_y, in_x = self.input_tensor.shape
        grad_input = np.zeros_like(self.input_tensor)

        out_y, out_x = error_tensor.shape[2:]
        for y_out in range(out_y):
            for x_out in range(out_x):
                idx_y = self._max_indices[:, :, y_out, x_out, 0]
                idx_x = self._max_indices[:, :, y_out, x_out, 1]
                grad_input[np.arange(b)[:, None], np.arange(c)[None, :], idx_y, idx_x] += error_tensor[:, :, y_out, x_out]

        return grad_input
