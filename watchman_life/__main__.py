"""允许 ``python -m watchman_life`` 直接运行。"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
