# Phoenix Core 1.0 for Bionic · Ternary Bonsai

The Windows development backend uses the [shared Phoenix Core worker](https://github.com/MirakSalama/phoenix-core) for greedy text generation. It accepts the four registered PTQ1_0 GGUF files listed in [bonsai-models.json](https://github.com/MirakSalama/phoenix-core/blob/main/Phoenix%20Core/bonsai-models.json). The older binary Q1_0 model uses a different layout.

This is adapter source. The development pack requires the same local base libraries as the LFM3 adapter, the verified Bonsai launcher built from launcher.cpp, a matching Phoenix AI portable Python runtime and the local Core device programs. Set PHOENIX_CORE_HOME to the Phoenix Core source directory. With the verified launcher beside this file as llama-server.exe, stage-core.py checks the pinned binaries and creates a separate pack under Core's dev folder. A rebuild can produce a different digest. Review and verify any new binary independently before updating a pin. Staging leaves installed settings unchanged.

Select **Phoenix Core 1.0 · Bonsai NPU** for a registered text checkpoint. One local NPU session at a time. The combined input and output limit is 1,024 positions. Image projectors, tools, embeddings and LoRAs are unsupported. The host handles orchestration, packing and tokenization. The model arithmetic runs on XDNA 1.

[Three-client measurements](https://github.com/MirakSalama/phoenix-core/blob/main/Phoenix%20Core/qa/bonsai226/RESULTS.md) · [Experiment 226](https://github.com/MirakSalama/xdna-first-gen-is-alive#226)
