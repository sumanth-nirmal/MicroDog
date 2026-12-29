"""mjlab's train / play CLIs with the MicroDog tasks registered.

    python -m microdog.cli train MicroDog-Walk --env.scene.num-envs 64 --agent.max-iterations 5
    python -m microdog.cli play  MicroDog-Walk --agent zero --num-envs 4 --viewer native
"""

import os
import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "play"):
        sys.exit(__doc__)
    cmd = sys.argv.pop(1)
    import mjlab.tasks  # noqa: F401  (stock + microduck tasks)

    import microdog.tasks  # noqa: F401  (registers MicroDog-*)

    if os.environ.get("MICRODOG_MULTICRITIC"):
        import microdog.multicritic  # noqa: F401  (optional, see that file)

    if cmd == "train":
        from mjlab.scripts.train import main as run
    else:
        from mjlab.scripts.play import main as run
    run()


if __name__ == "__main__":
    main()
