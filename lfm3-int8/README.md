# Phoenix Core 1.0 adapter for Bionic

This source adapter maps the exact LFM3 1.7B QAD Q4_0 GGUF to the verified native INT8 companion model. The CPU launches and coordinates work. Model inference runs on AMD XDNA 1. The tested path supports greedy text generation, one slot and a maximum of 1,024 positions. Unsupported checkpoints must fail closed.

The [Core workspace](https://github.com/MirakSalama/phoenix-core) supplies the gateway, Python worker and Flow scheduler. Use the matching developer installation with Phoenix AI and Phoenix Core as siblings. The legacy stage.ps1 describes the earlier 0.7.1 build and is not the 1.0 staging command.

Set PHOENIX_CORE_HOME to the directory containing gateway.py and run stage-core.py with Python 3.12. It needs the existing 0.7.1 developer pack, checks the pinned launcher and vendor libraries, and stages a separate Core pack under dev. The pack points to the local workspace. It excludes the alternative hybrid executable. Keep the original backend and verify all dependencies before selecting a different pack.

The source distribution excludes model weights, AMD programs, vendor binaries and installers. [Desktop service validation](https://github.com/MirakSalama/phoenix-core/blob/main/Phoenix%20Core/qa/consolidation-1.0/RESULTS.md).
