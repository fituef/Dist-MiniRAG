#!/usr/bin/env python3
"""Compile proto/dist_minirag.proto into src/dist_minirag/proto_gen/."""

import os
import sys


def main() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    proto_dir = os.path.join(repo_root, "proto")
    out_dir = os.path.join(repo_root, "src", "dist_minirag", "proto_gen")
    os.makedirs(out_dir, exist_ok=True)

    from grpc_tools import protoc  # type: ignore
    rc = protoc.main([
        "grpc_tools.protoc",
        f"-I{proto_dir}",
        f"--python_out={out_dir}",
        f"--grpc_python_out={out_dir}",
        os.path.join(proto_dir, "dist_minirag.proto"),
    ])
    if rc != 0:
        sys.exit(rc)

    init_file = os.path.join(out_dir, "__init__.py")
    if not os.path.exists(init_file):
        open(init_file, "w", encoding="utf-8").close()
    print(f"Compiled gRPC stubs successfully into: {out_dir}")


if __name__ == "__main__":
    main()
