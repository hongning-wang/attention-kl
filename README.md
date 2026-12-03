# About
This is an implementation of https://web.mit.edu/hongning/www/blog/2026/flashattention-attention-distillation/, a derivation of 3-line Attention Distillation built on existing attention kernels.


# Attention KL gradient check

Quick verification of Forward and Reverse KL implementation with FlashAttention against the naive implementation.

## CPU setup

From the repository root, create a virtual environment and run the check.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_attention_kl.py
```



## CUDA setup

The script uses FlashAttention-2 whenever PyTorch detects CUDA.

```sh
python -m pip install setuptools wheel packaging psutil ninja
python -m pip install --no-build-isolation 'flash-attn>=2,<3'
python test_attention_kl.py
```

The code was generated together with GPT 6.2 Astra. I take responsibility for all code.
