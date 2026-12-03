import math

import torch
from torch.nn.functional import pad, scaled_dot_product_attention


def surrogate_attention_kl(q_s, k_s, q_t, k_t, attend):
    """Forward KL surrogate with gradients through the student values and queries."""
    os_ks = attend(q_s.detach(), k_s.detach(), k_s)
    ot_ks = attend(q_t.detach(), k_t.detach(), k_s)
    return (q_s * (os_ks - ot_ks)).sum() / math.sqrt(q_s.size(-1))


def surrogate_reverse_attention_kl(q_s, k_s, q_t, k_t, attend):
    """Reverse KL surrogate with gradients through the student attention weights."""
    v = torch.cat([k_s / math.sqrt(k_s.size(-1)), -k_t / math.sqrt(k_t.size(-1))], dim=-1).detach()
    u = torch.cat([q_s, q_t], dim=-1).detach()
    return (u * attend(q_s, k_s, v)).sum()


def explicit_attention_kl(q_s, k_s, q_t, k_t, *, reverse=False):
    """Vanilla KL summed over causal query rows."""
    n = q_s.size(0)
    visible = torch.ones(n, n, device=q_s.device, dtype=torch.bool).tril()

    def log_probs(q, k):
        scores = q.double() @ k.double().T / math.sqrt(q.size(-1))
        return scores.masked_fill(~visible, -torch.inf).log_softmax(-1)[visible]

    log_s = log_probs(q_s, k_s)
    log_t = log_probs(q_t.detach(), k_t.detach())
    log_p, log_q = (log_s, log_t) if reverse else (log_t, log_s)
    return (log_p.exp() * (log_p - log_q)).sum()


def test_attention_kl_gradients():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        from flash_attn import flash_attn_func

        device, dtype = "cuda", torch.float16
        atol, rtol = 1e-3, 3e-3

        def attend(q, k, v):
            # FA2 uses a shared head width. Preserve the original logit scale.
            scale = 1 / math.sqrt(q.size(-1))
            if v.size(-1) > q.size(-1):
                extra = v.size(-1) - q.size(-1)
                q, k = pad(q, (0, extra)), pad(k, (0, extra))
            # Add the singleton batch and head axes expected by FlashAttention.
            out = flash_attn_func(q[None, :, None], k[None, :, None],
                                  v[None, :, None], causal=True, softmax_scale=scale)
            return out[0, :, 0]
    else:
        device, dtype = "cpu", torch.float64
        atol, rtol = 1e-12, 1e-12

        def attend(q, k, v):
            return scaled_dot_product_attention(q, k, v, is_causal=True)

    q_s, k_s = torch.randn(2, 8, 16, device=device, dtype=dtype).unbind()
    for surrogate, reverse, teacher_width in (
        (surrogate_attention_kl, False, 16),
        (surrogate_reverse_attention_kl, True, 8),
    ):
        q_t, k_t = torch.randn(2, 8, teacher_width, device=device, dtype=dtype).unbind()
        inputs = (q_s, k_s, q_t, k_t)
        for tensor in inputs:
            tensor.requires_grad_()
        ours = surrogate(*inputs, attend)
        reference = explicit_attention_kl(*inputs, reverse=reverse)
        dq, dk, dq_t, dk_t = torch.autograd.grad(ours, inputs, allow_unused=True)
        dq_ref, dk_ref = torch.autograd.grad(reference, (q_s, k_s))

        torch.testing.assert_close(dq, dq_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(dk, dk_ref, atol=atol, rtol=rtol)
        assert dq_t is None and dk_t is None


if __name__ == "__main__":
    test_attention_kl_gradients()
    print("Student query and key gradients match dense causal KL in both directions.")
