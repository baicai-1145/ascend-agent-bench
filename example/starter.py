"""Starting implementation for the public example."""


def forward(x, residual, weight, eps):
    updated = (residual + x.float()).to(x.dtype)
    inv = (updated.float().square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (updated * inv * weight).to(x.dtype), updated.float()
