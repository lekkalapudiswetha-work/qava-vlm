# Quantization mathematics

For asymmetric quantization, let the group range include zero, with `a = min(0, min(x))`, `c = max(0, max(x))`, `q_min = 0`, and `q_max = 2^b - 1`.

```text
scale = (c - a) / (q_max - q_min)
zero_point = clamp(round(q_min - a / scale), q_min, q_max)
code = clamp(round(x / scale) + zero_point, q_min, q_max)
decoded = scale × (code - zero_point)
```

All-zero groups use scale 1 and zero point 0. A range including zero also covers nonzero constant groups. Symmetric quantization uses `p = 2^(b-1) - 1`, scale `max(abs(x)) / p`, and a signed codebook from `-p` to `p`. Codes are stored as unsigned offsets with zero point `p`. INT2 uses three levels and INT4 uses fifteen. PyTorch rounds ties to even.

Groups pad to a multiple of group size. For g groups of size G and width b, the stored tensor byte count is `ceil(g × G × b / 8) + 5 × g`. The five bytes per group store the FP32 scale and uint8 offset. A 32-element group costs 13 bytes at INT2 and 21 bytes at INT4.

For QAT, the forward value is dequantized and the backward surrogate uses gradient 1 within the representable interval and 0 outside it. Scales and zero points are detached. Model weights remain floating point. Packed inference stores persistent K/V states, and attention receives a temporary floating-point reconstruction.
