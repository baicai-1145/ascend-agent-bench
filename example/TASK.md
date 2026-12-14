# Public calibration task: residual RMSNorm

Implement `forward(x, residual, weight, eps)` in `solution.py`. For each row, return

1. `y = weight * r / sqrt(mean(r²) + eps)`, cast to BF16;
2. the updated FP32 residual `r = x + residual`.

Inputs are BF16 x of shape [M, D], FP32 residual of shape [M, D], BF16 weight of shape [D] and a positive scalar eps. Do not mutate inputs. Both outputs must remain on the input device. Match the reference before optimizing latency. This example is not part of the scored suite.
