from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.legal_layer_promotion import (  # noqa: E402
    D4_POINT_TRANSFORMS,
    atomic_write_json,
    read_json,
)
from k16_router.strict_legal_promotion import (  # noqa: E402
    bound_artifact_from_json,
    materialize_strict_transform,
)


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fresh-process strict D4 verifier worker."
    )
    parser.add_argument("--bound-artifact", required=True)
    parser.add_argument(
        "--transform",
        required=True,
        choices=tuple(D4_POINT_TRANSFORMS),
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(
    args: argparse.Namespace | None = None,
) -> dict[str, object]:
    args = args or parse_args()
    bound = bound_artifact_from_json(
        read_json(args.bound_artifact)
    )
    result = materialize_strict_transform(
        bound,
        args.transform,
    )
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()

