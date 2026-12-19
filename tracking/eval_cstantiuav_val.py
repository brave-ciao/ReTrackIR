import sys
from eval_cstantiuav import main

if __name__ == "__main__":
    if "--split" not in sys.argv:
        sys.argv.extend(["--split", "val"])
    main()
