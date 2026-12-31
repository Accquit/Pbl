"""Compatibility entrypoint for the reproducible TourAI evaluation workflow."""

try:
    from .evaluate import run_experiment
except ImportError:
    from evaluate import run_experiment


def train():
    """Run the stratified evaluation and save a versioned train-only model."""
    return run_experiment()


if __name__ == "__main__":
    train()
