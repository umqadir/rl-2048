"""From-scratch 2048 for a reinforcement-learning study.

Subpackages:
  env         vectorized numpy environment (lookup-table move dynamics)
  reference   slow, obviously-correct single-board implementation (tests only)
  heuristic   fixed-weight board heuristic and expectimax search
  baselines   policy callables (random, greedy, expectimax d2/d3)
  evaluate    frozen evaluation harness
"""

from . import env

__all__ = ["env"]
