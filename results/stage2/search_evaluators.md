# Stage 2: the learned value function inside expectimax

Post-registration. Nothing in the registered stage-1 comparison is revised, re-run or
re-tuned by this document, and no artifact the registered comparison depends on is
touched. Evaluation seeds here are 3000 and up, disjoint from the registered 0 to 999,
so the registered seed set stays uncontaminated and stage 2 has a measurement of its own.

## 1. The question

Stage 1 reported a learned afterstate value used greedily at one ply and a handcrafted
board heuristic used inside depth-3 expectimax. Those two agents differ in the evaluator
and in the search at the same time, so neither number measures either component. This
section holds the search fixed and varies only the evaluator: the frozen expectimax of
`rl2048/heuristic.py` at depths 1, 2 and 3, with the trained td_seed1 network as leaf
evaluator against the frozen handcrafted heuristic as leaf evaluator.

## 2. What "the same depth" means

Depth d is d move plies for both evaluators. The leaf sits in a different place in the two
trees, because the two evaluators are defined on different objects. The handcrafted
heuristic scores a full board, so the frozen search evaluates it after the d-th move and
the spawn that follows: d move plies and d chance layers. The network is an afterstate
value function, trained on the board after a move and before the spawn, so it is evaluated
at the d-th afterstate: d move plies and d - 1 chance layers. Feeding the network
post-spawn boards would query it off the distribution it was trained on. At equal d the
handcrafted search therefore expands one more expectation layer, which runs in the
handcrafted arm's favour, and both tree sizes are counted below.

The learned search accumulates merge rewards along the path because that is the quantity
the network's value is defined against; the frozen handcrafted search does not, because
its leaf heuristic is the whole evaluation. That difference is a property of the two
evaluators rather than a setting.

Uncertainty is reported as stage 1 reports it: 95 percent percentile bootstrap over games,
10,000 resamples, the harness's own resample seed. Every comparison carries an interval on
the difference, computed by the stage-1 two-sample estimator
(`rl2048.report.difference_bootstrap_ci`). A paired interval over the shared seeds is
recorded alongside in the JSON as a supplement.


## 3. Every arm

| agent | games | mean score | 95% CI | median | P(&ge;2048) | P(&ge;4096) | P(&ge;8192) | max tile | leaf evals per move | ms per move |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| handcrafted, depth 1 | 1000 | 8,042 | [7,800, 8,284] | 7,348 | 0.006 | 0.000 | 0.000 | 2,048 | 31 | 0.21 |
| learned, depth 1 | 1000 | 38,406 | [37,347, 39,455] | 35,898 | 0.852 | 0.294 | 0.000 | 4,096 | 3 | 0.43 |
| handcrafted, depth 2 | 1000 | 29,859 | [28,965, 30,751] | 29,212 | 0.671 | 0.116 | 0.000 | 4,096 | 1,473 | 0.55 |
| handcrafted, depth 3 | 1000 | 37,063 | [36,030, 38,107] | 35,702 | 0.797 | 0.229 | 0.000 | 4,096 | 82,130 | 3.60 |
| stage-1 greedy (no search) | 1000 | 38,406 | [37,347, 39,455] | 35,898 | 0.852 | 0.294 | 0.000 | 4,096 | n/a | 0.52 |

![Score and search cost by evaluator and depth](../figures/stage2/search_evaluator_depth.png)

## 4. The controlled comparison, at matched depth

| depth | games compared | learned mean | handcrafted mean | difference | 95% CI on the difference |
|---:|---:|---:|---:|---:|---|
| 1 | 1000 | 38,406 | 8,042 | +30,364 | [+29,291, +31,450] |

## 5. What the search adds to each evaluator

| evaluator | depth | minus its own depth 1 | 95% CI on the difference | games compared |
|---|---:|---:|---|---:|
| handcrafted | 2 | +21,817 | [+20,888, +22,725] | 1000 |
| handcrafted | 3 | +29,022 | [+27,962, +30,100] | 1000 |

## 6. The depth-1 check

Depth 1 with the learned evaluator is the stage-1 greedy rule written as a search, so it has to play the stage-1 agent's games. Run against `rl2048.agents.load_td_policy` on the same 1000 fresh seeds, it scores identically in every game (38,405.9 against 38,405.9, difference +0.0), and the final max tile agrees in 1000 of 1000.

A second check covers the seed set itself. Depth-2 expectimax with the handcrafted heuristic is a stage-1 baseline, measured there at 29,855 [28,968, 30,735] on the registered seeds 0 to 999. Re-run here on seeds 3000 to 3999 it scores 29,859 [28,965, 30,751], so the fresh seeds are not an easier or harder draw and the stage-2 harness is the stage-1 harness.

## 7. Limitations

The learned arms are one training run, td_seed1, the run the pre-registration's frozen
rule selects. Stage 1 measured a wide spread across TD seeds (25,286 / 39,551 / 25,243),
so nothing here says what the algorithm does on average; it says what this evaluator does
inside search.

Not measured: learned_d2, learned_d3. No number for these arms appears anywhere above and no claim about them is made. The leaf-evaluation column is what decides which depths are reachable: the tree grows by the product of the branching factor and the spawn expansion at every added ply, and a learned leaf is a forward pass rather than four table lookups.

Wall clock was measured on a laptop that was running many unrelated jobs at the same time,
so the millisecond columns are not a clean measurement of either search and should be read
only as an order of magnitude. Leaf evaluations and node counts are hardware-independent
and are the compute numbers to compare.

The two evaluators are not compute-matched at equal depth and cannot be: a leaf of the
handcrafted search is four table lookups, and a leaf of the learned search is a forward
pass through a 0.8M-parameter transformer, about three orders of magnitude more work. The
matched quantity here is search depth, and the leaf counts are reported so that the reading
of the score comparison is not confused with a reading of the compute comparison.

