"""Grid search of the renewal model's R window and damping on the 2023-24 validation sample.

    python -m respiratory.baselines.tune_renewal
"""
from .data import load_meta
from .local_models import renewal
from .validation import Objective, val_sample


def main():
    obj = Objective(val_sample(load_meta()))
    for w in (2, 3, 4):
        for d in (1.0, 0.8, 0.6, 0.4):
            q = renewal(obj.hist, list(obj.info.disease), list(obj.info.source), window=w, damping=d)
            print(f"window={w} damping={d}: relative WIS {obj(q):.3f}", flush=True)


if __name__ == "__main__":
    main()
