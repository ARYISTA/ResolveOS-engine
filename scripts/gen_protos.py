"""Generate Python protobuf and gRPC stubs from ResolveOS-be/proto."""

from __future__ import annotations

import pathlib
import sys
from grpc_tools import protoc


def main() -> int:
    engine_root = pathlib.Path(__file__).resolve().parent.parent
    proto_root = engine_root.parent / "ResolveOS-be" / "proto"
    out_dir = engine_root / "src" / "resolvos_engine" / "proto"
    out_dir.mkdir(parents=True, exist_ok=True)

    proto_files = sorted(proto_root.rglob("*.proto"))
    if not proto_files:
        print(f"No .proto files found under {proto_root}", file=sys.stderr)
        return 1

    args = [
        "grpc_tools.protoc",
        f"-I{proto_root}",
        f"--python_out={out_dir}",
        f"--grpc_python_out={out_dir}",
        f"--pyi_out={out_dir}",
        *[str(p) for p in proto_files],
    ]
    rc = protoc.main(args)
    if rc != 0:
        return rc

    # Ensure package __init__.py files exist and fix relative imports in generated *_pb2_grpc.py
    for pkg_dir in [out_dir, out_dir / "resolvos", out_dir / "resolvos" / "engine", out_dir / "resolvos" / "engine" / "v1"]:
        pkg_dir.mkdir(parents=True, exist_ok=True)
        init_file = pkg_dir / "__init__.py"
        if not init_file.exists():
            init_file.write_text("", encoding="utf-8")

    v1_dir = out_dir / "resolvos" / "engine" / "v1"
    for py_file in v1_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        updated = text.replace(
            "from resolvos.engine.v1 import ",
            "from resolvos_engine.proto.resolvos.engine.v1 import ",
        )
        if updated != text:
            py_file.write_text(updated, encoding="utf-8")

    print(f"Generated Python stubs in {v1_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
