"""Stage 2: post-registration arms, added after the stage-1 comparison was frozen.

Nothing in this package touches a stage-1 artifact, a stage-1 module, or a stage-1
number. The frozen stage-1 comparison stands exactly as reported.

Two facts hold for every number produced under this package and are repeated wherever a
number appears:

  1. Evaluation uses fresh spawn seeds 3000-3999. The registered evaluation seeds 0-999
     are never used here, and no stage-2 agent sees any evaluation seed during training.
  2. The comparison is budget-limited. Stage-1 ran 50,000,000 environment steps per run;
     stage 2 runs 8,000,000, which is 16 percent of that, applied identically to every
     arm. Stage-1 runs were still improving at 50M, so the absolute tail numbers here do
     not estimate any arm's 50M performance. Only the matched-budget contrasts between
     stage-2 arms are interpretable.
"""

BUDGET_ENV_STEPS = 8_000_000
EVAL_SEEDS = range(3000, 4000)
STAGE1_BUDGET_ENV_STEPS = 50_000_000

POST_REGISTRATION_NOTE = (
    "post-registration stage 2, additive to the frozen stage-1 comparison; evaluated on "
    "fresh spawn seeds 3000-3999, never the registered 0-999; budget-limited at 8,000,000 "
    "environment steps per run, 16 percent of the stage-1 budget, applied identically to "
    "every arm"
)
