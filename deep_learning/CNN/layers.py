import numpy as np


class Conv2D:
    def __init__(self, filters, kernel_size, stride=1, padding="valid"):
        """Minimal 2D convolution layer.

        This implementation is intentionally simple and written to satisfy unit tests.
        input_shape for initialize should be (height, width, channels).
        """
        self.filters = filters
        self.kernel_size = (
            kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        )
        self.stride = stride
        self.padding = padding
        self.weights = None  # shape (filters, in_channels, kH, kW)
        self.bias = None  # shape (filters,)
        self.input_shape = None
        self.output_shape = None  # (out_h, out_w, filters)
        self.grads = {}

    def initialize(self, input_shape):
        # expect input_shape = (h, w, c)
        self.input_shape = input_shape
        in_channels = input_shape[2]
        fan_in = self.kernel_size[0] * self.kernel_size[1] * in_channels
        # He initialization
        self.weights = np.random.randn(
            self.filters, in_channels, self.kernel_size[0], self.kernel_size[1]
        ) * np.sqrt(2.0 / max(1, fan_in))
        self.bias = np.zeros((self.filters, 1))

        h_in, w_in = input_shape[0], input_shape[1]
        if self.padding == "same":
            h_out, w_out = h_in, w_in
        else:
            h_out = (h_in - self.kernel_size[0]) // self.stride + 1
            w_out = (w_in - self.kernel_size[1]) // self.stride + 1

        self.output_shape = (h_out, w_out, self.filters)

    def forward(self, x):
        # x shape: (batch, h, w, c)
        batch_size, h_in, w_in, c_in = x.shape
        h_out, w_out, _ = self.output_shape

        # apply padding
        if self.padding == "same":
            pad_h = (self.kernel_size[0] - 1) // 2
            pad_w = (self.kernel_size[1] - 1) // 2
            x_padded = np.pad(x, ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)), "constant")
        else:
            x_padded = x

        self.x_shape, self.x_padded = x.shape, x_padded  # needed by backward
        output = np.zeros((batch_size, h_out, w_out, self.filters))

        for i in range(h_out):
            for j in range(w_out):
                h_start = i * self.stride
                w_start = j * self.stride
                h_end = h_start + self.kernel_size[0]
                w_end = w_start + self.kernel_size[1]

                x_slice = x_padded[:, h_start:h_end, w_start:w_end, :]  # (batch, kH, kW, in_ch)

                for f in range(self.filters):
                    # weights[f] -> (in_ch, kH, kW) -> transpose to (kH, kW, in_ch)
                    w_f = self.weights[f].transpose(1, 2, 0)
                    # multiply and sum over kH,kW,in_ch
                    output[:, i, j, f] = np.sum(x_slice * w_f, axis=(1, 2, 3)) + self.bias[f]

        return output

    def backward(self, grad):
        # grad has the shape of the output: (batch, out_h, out_w, filters)
        k_h, k_w = self.kernel_size
        w = self.weights.transpose(0, 2, 3, 1)  # (filters, kH, kW, in_ch)
        dw = np.zeros_like(w)
        dx = np.zeros(self.x_padded.shape)

        for i in range(grad.shape[1]):
            for j in range(grad.shape[2]):
                h, v = i * self.stride, j * self.stride
                window = (slice(None), slice(h, h + k_h), slice(v, v + k_w))
                dw += np.einsum("bf,bhwc->fhwc", grad[:, i, j, :], self.x_padded[window])
                dx[window] += np.einsum("bf,fhwc->bhwc", grad[:, i, j, :], w)

        self.grads = {
            "weights": dw.transpose(0, 3, 1, 2),
            "bias": grad.sum(axis=(0, 1, 2))[:, np.newaxis],
        }

        # drop the gradient of the zeros added by padding
        _, h_in, w_in, _ = self.x_shape
        pad_h = (self.x_padded.shape[1] - h_in) // 2
        pad_w = (self.x_padded.shape[2] - w_in) // 2
        return dx[:, pad_h : pad_h + h_in, pad_w : pad_w + w_in, :]


class MaxPooling2D:
    def __init__(self, pool_size=(2, 2), stride=None):
        self.pool_size = pool_size if isinstance(pool_size, tuple) else (pool_size, pool_size)
        self.stride = stride if stride is not None else self.pool_size[0]
        self.input_shape = None  # (h,w,c)
        self.output_shape = None  # (out_h, out_w, c)

    def initialize(self, input_shape):
        # input_shape: (h,w,c)
        self.input_shape = input_shape
        h_in, w_in, c_in = input_shape
        # ensure at least 1 output spatial dimension to avoid empty outputs
        h_out = max(1, (h_in - self.pool_size[0]) // self.stride + 1)
        w_out = max(1, (w_in - self.pool_size[1]) // self.stride + 1)
        self.output_shape = (h_out, w_out, c_in)

    def forward(self, x):
        # x: (batch, h, w, c)
        batch_size, h_in, w_in, c_in = x.shape
        h_out, w_out, _ = self.output_shape
        self.x = x  # needed by backward
        out = np.zeros((batch_size, h_out, w_out, c_in))

        for i in range(h_out):
            for j in range(w_out):
                h_start = i * self.stride
                w_start = j * self.stride
                h_end = h_start + self.pool_size[0]
                w_end = w_start + self.pool_size[1]

                x_slice = x[:, h_start:h_end, w_start:w_end, :]
                out[:, i, j, :] = np.max(x_slice, axis=(1, 2))

        return out

    def backward(self, grad):
        # Only the largest value of each window affected the output, so it gets the gradient
        p_h, p_w = self.pool_size
        dx = np.zeros(self.x.shape)

        for i in range(grad.shape[1]):
            for j in range(grad.shape[2]):
                h, v = i * self.stride, j * self.stride
                window = (slice(None), slice(h, h + p_h), slice(v, v + p_w))
                values = self.x[window]
                flat = values.reshape(values.shape[0], -1, values.shape[3])
                mask = np.zeros(flat.shape)
                np.put_along_axis(mask, flat.argmax(axis=1)[:, np.newaxis, :], 1.0, axis=1)
                dx[window] += mask.reshape(values.shape) * grad[:, i : i + 1, j : j + 1, :]

        return dx


class Flatten:
    def __init__(self):
        self.input_shape = None  # (h,w,c)
        self.output_shape = None  # (units,)

    def initialize(self, input_shape):
        # input_shape: (h,w,c)
        self.input_shape = input_shape
        h, w, c = input_shape
        units = int(h * w * c)
        self.output_shape = (units,)

    def forward(self, x):
        # x: (batch, h, w, c)
        batch_size = x.shape[0]
        self.x_shape = x.shape  # needed by backward
        return x.reshape(batch_size, -1)

    def backward(self, grad):
        return grad.reshape(self.x_shape)
