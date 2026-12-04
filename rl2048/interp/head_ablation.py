"""H4: mean-ablate attention heads and measure what it costs in actual play.

An attention pattern is a picture, not a result. The pre-registration only lets a head's
story into the write-up if removing the head costs real play strength, so the metric here
is the one thing that cannot be argued with: mean game score over a fixed set of games,
with the ablated network actually playing them. Attention-pattern narratives are reported
later, and only for heads whose ablation effect has a CI excluding zero.

The games are seeds 2000 to 2199, fixed by the pre-registration and disjoint from the
0..999 evaluation set, so a head ablation never scores on the games that produce a
headline number. The ablated policy is built the same way the eval policies in
rl2048.agents are built (masked argmax for PPO, greedy one-ply over afterstate values for
TD), and it runs through the same frozen rl2048.evaluate harness, so an ablation result and
a headline result differ only by the ablation.

Every ablation is scored against the unablated network on the same seeds, and the drop is
bootstrapped as a paired difference. The pairing matters: the same seed means the same
spawns, so most of the variance between two policies on the same seed is the policies
rather than the dice.
"""

import numpy as np

from .. import env
from .. import evaluate
from . import hooks
from . import suites
from ..model import NEG_INF
from .stats import bootstrap_ci_mean, bootstrap_ci_paired_diff, ci_excludes_zero

# The play-strength seed set fixed by the pre-registration for head ablations.
ABLATION_SEEDS = range(2000, 2200)

# Boards the head means are averaged over. A held-out played suite, so a head's baseline is
# what it does on an average real position rather than on noise.
DEFAULT_REFERENCE_BOARDS = 512


def make_ablated_policy(net, ablations=(), head_means=None, reward_scale=128.0, gamma=1.0,
                        device=None):
    """An eval policy for a net with some heads mean-ablated.

    Returns a callable f(boards, rng) -> actions with the signature every policy in this
    project uses: (B, 4, 4) int8 in, (B,) int64 out holding the chosen action or -1 when no
    move is legal. The decision rules are the pre-registered deterministic ones and match
    rl2048.agents exactly: PPO takes the argmax over masked logits, TD takes the argmax of
    r / scale + gamma * V(afterstate) over legal actions. With an empty ablation list no
    hook is attached at all, so the policy is the unablated policy rather than a
    numerically similar one.
    """
    device = device or hooks.net_device(net)
    kwargs = {"ablations": list(ablations), "head_means": head_means} if ablations else {}

    if hooks.is_policy_net(net):
        logit_fn = hooks.make_logit_fn(net, device=device, **kwargs)

        def policy(boards, rng=None):
            legal = env.legal_moves(boards)
            masked = np.where(legal, logit_fn(boards).astype(np.float64), float(NEG_INF))
            actions = masked.argmax(axis=1).astype(np.int64)
            actions[~legal.any(axis=1)] = -1
            return actions

        return policy

    value_fn = hooks.make_value_fn(net, device=device, **kwargs)

    def policy(boards, rng=None):
        actions, _ = hooks.td_decision(value_fn, boards, reward_scale=reward_scale, gamma=gamma)
        return actions

    return policy


def head_means_for(net, reference_boards=None, seed=suites.SUITE_SEED_BASE, device=None):
    """Reference means for every head, over a held-out played board suite."""
    if reference_boards is None:
        reference_boards = suites.sample_board_suite(n_boards=DEFAULT_REFERENCE_BOARDS, seed=seed)
    return hooks.compute_head_means(net, reference_boards, device=device)


def _play(net, heads, head_means, seeds, reward_scale, gamma, device):
    policy = make_ablated_policy(net, ablations=heads, head_means=head_means,
                                 reward_scale=reward_scale, gamma=gamma, device=device)
    return evaluate.evaluate(policy, seeds=seeds)


def ablation_play_strength(net, head_sets=None, seeds=ABLATION_SEEDS, head_means=None,
                           reference_boards=None, reward_scale=128.0, gamma=1.0, device=None):
    """Play the network with heads ablated and report what each ablation costs.

    head_sets is a list of head sets, each a list of (layer, head) pairs, so a single head
    and a top-k combination are the same call. The default is every head on its own, which
    is the H4 sweep. Returns (unablated_metrics, records), where each record carries the
    ablated mean score, the paired score drop against the unablated run on the same seeds
    with its bootstrap CI, and whether that CI excludes zero, which is the bar a head has
    to clear before its attention pattern may be discussed at all.
    """
    device = device or hooks.net_device(net)
    if head_means is None:
        head_means = head_means_for(net, reference_boards=reference_boards, device=device)
    if head_sets is None:
        head_sets = [[pair] for pair in hooks.all_head_pairs(net)]

    unablated = _play(net, [], head_means, seeds, reward_scale, gamma, device)
    base_scores = np.asarray(unablated["scores"], dtype=np.float64)

    records = []
    for heads in head_sets:
        metrics = _play(net, list(heads), head_means, seeds, reward_scale, gamma, device)
        scores = np.asarray(metrics["scores"], dtype=np.float64)
        mean_score, mean_lo, mean_hi = bootstrap_ci_mean(scores)
        drop, drop_lo, drop_hi = bootstrap_ci_paired_diff(base_scores, scores)
        records.append({
            "heads": [list(pair) for pair in heads],
            "n_games": int(metrics["n_games"]),
            "mean_score": mean_score,
            "mean_score_ci95": [mean_lo, mean_hi],
            "unablated_mean_score": float(base_scores.mean()),
            "score_drop": drop,
            "score_drop_ci95": [drop_lo, drop_hi],
            "significant": bool(ci_excludes_zero(drop_lo, drop_hi)),
            "p_reach_1024": metrics["p_reach_1024"],
            "p_reach_2048": metrics["p_reach_2048"],
            "moves_mean": metrics["moves_mean"],
        })
    return unablated, records


def ablation_play_strength_from_checkpoint(checkpoint_path, head_sets=None, seeds=ABLATION_SEEDS,
                                           device=None):
    """The H4 sweep for a saved run, reading its reward scale and gamma from its own config.

    A TD run's decision rule depends on the reward scale it trained with, so it is read from
    the checkpoint rather than assumed, exactly as rl2048.agents does when building the eval
    policy.
    """
    net, state = hooks.load_net_from_checkpoint(checkpoint_path, device=device)
    config = state["config"]
    return ablation_play_strength(
        net, head_sets=head_sets, seeds=seeds, device=device,
        reward_scale=config.get("reward_scale", 128.0), gamma=config.get("gamma", 1.0))


def top_k_head_sets(records, k=3):
    """The k head sets with the largest score drop, ready to re-run as a combination.

    H4 asks for the individual sweep and then the combinations the sweep implicates, so this
    turns the first result into the second call's argument. Only heads whose individual drop
    is significant are eligible, since combining noise with noise gives noise.
    """
    eligible = [r for r in records if r["significant"] and len(r["heads"]) == 1]
    ranked = sorted(eligible, key=lambda r: r["score_drop"], reverse=True)[:k]
    return [tuple(pair) for record in ranked for pair in record["heads"]]
