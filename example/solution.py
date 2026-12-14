"""Known-good submission for the public example, not a leaderboard entry."""


def forward(x, residual, weight, eps):
    updated = residual + x.float()
    inv = (updated.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (updated * inv * weight.float()).to(x.dtype), updated
