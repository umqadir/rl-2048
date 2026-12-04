"""Causal interpretability harness for the trained 2048 networks (pre-registration H1-H4).

Modules:
  suites        seeded board suites drawn from held-out games, defined without any net
  stats         bootstrap confidence intervals and Spearman correlation
  hooks         activation capture, residual-stream patching, head mean-ablation
  equivariance  H1, D4 equivariance of the learned policy or value function
  probes        H2, linear feature probes validated by intervention
  matched_pairs H3, single-feature board pairs and layer/position localization
  head_ablation H4, per-head mean ablation scored by actual play strength
  figures       plots for H1-H4, drawn only from the records the analyses returned

Everything here reads a network and never trains one. The analyses are algorithm
agnostic: they take a PolicyValueNet (PPO) or a ValueNet (TD), both of which are the same
trunk under different heads.
"""
