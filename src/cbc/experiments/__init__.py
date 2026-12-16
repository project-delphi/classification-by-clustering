"""Experiment definitions. Each experiment exposes

    tasks(cfg) -> list[dict]       # independent, JSON-serialisable work items
    run(task, cfg) -> list[dict]   # result rows for one work item

The runner (``cbc.runner``) executes tasks in parallel, writes one JSON file per
task under ``results/raw/<experiment>/`` and skips tasks whose file exists, so
interrupted runs resume where they stopped.
"""

from . import (
    ablation,
    ablation_wide,
    append,
    balance,
    benchmark,
    budget,
    combine,
    extensions,
    granularity,
    illustrations,
    kernel_bias,
    label_efficiency,
    landmarks,
    multitask,
    noise,
    random_partitions,
    readouts,
    restarts,
    scaling,
    simulation,
    soft_activation,
    soft_random,
    sparsity,
    toy,
    tri_threshold,
)

EXPERIMENTS = {
    "benchmark": benchmark,
    "ablation": ablation,
    "scaling": scaling,
    "label_efficiency": label_efficiency,
    "sparsity": sparsity,
    "toy": toy,
    "combine": combine,
    "random_partitions": random_partitions,
    "illustrations": illustrations,
    "granularity": granularity,
    "extensions": extensions,
    "balance": balance,
    "soft_random": soft_random,
    "multitask": multitask,
    "soft_activation": soft_activation,
    "landmarks": landmarks,
    "noise": noise,
    "append": append,
    "readouts": readouts,
    "simulation": simulation,
    "kernel_bias": kernel_bias,
    "tri_threshold": tri_threshold,
    "restarts": restarts,
    "budget": budget,
    "ablation_wide": ablation_wide,
}
