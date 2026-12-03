import math

import torch
from torch.nn.functional import scaled_dot_product_attention


def surrogate_attention_kl(q_s, k_s, q_t, k_t, attend):
    """Our surrogate."""
    os_ks = attend(q_s.detach(), k_s.detach(), k_s)
    ot_ks = attend(q_t.detach(), k_t.detach(), k_s)
    return (q_s * (os_ks - ot_ks)).sum() / math.sqrt(q_s.size(-1))


def explicit_attention_kl(q_s, k_s, q_t, k_t):
    """Traditional KL(teacher || student), summed over causal query rows."""
    n = q_s.size(0)
    visible = torch.ones(n, n, device=q_s.device, dtype=torch.bool).tril()

    def log_probs(q, k):
        scores = q.double() @ k.double().T / math.sqrt(q.size(-1))
        return scores.masked_fill(~visible, -torch.inf).log_softmax(-1)[visible]

    log_s = log_probs(q_s, k_s)
    log_t = log_probs(q_t.detach(), k_t.detach())
    return (log_t.exp() * (log_t - log_s)).sum()


def test_attention_kl_gradients():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        from flash_attn import flash_attn_func

        device, dtype = "cuda", torch.float16
        atol, rtol = 1e-3, 3e-3

        def attend(q, k, v):
            # Add the singleton batch and head axes expected by FlashAttention.
            out = flash_attn_func(q[None, :, None], k[None, :, None],
                                  v[None, :, None], causal=True)
            return out[0, :, 0]
    else:
        device, dtype = "cpu", torch.float64
        atol, rtol = 1e-12, 1e-12

        def attend(q, k, v):
            return scaled_dot_product_attention(q, k, v, is_causal=True)

    q_s, k_s, q_t, k_t = torch.randn(4, 8, 16, device=device, dtype=dtype).unbind()
    q_s.requires_grad_()
    k_s.requires_grad_()

    ours = surrogate_attention_kl(q_s, k_s, q_t, k_t, attend)
    reference = explicit_attention_kl(q_s, k_s, q_t, k_t)
    dq, dk = torch.autograd.grad(ours, (q_s, k_s))
    dq_ref, dk_ref = torch.autograd.grad(reference, (q_s, k_s))

    torch.testing.assert_close(dq, dq_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(dk, dk_ref, atol=atol, rtol=rtol)


if __name__ == "__main__":
    test_attention_kl_gradients()
    print("Both student gradients match the explicit causal KL.")
