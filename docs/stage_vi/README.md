# Stage VI protocol

Archived runs are unchanged. The B1 runner uses the same rebuilt Stage V six-file input bundle as R3; hashes are in `artifacts/stage_vi/b1/metadata.json`. Use Linux with NumPy exact (no FAISS installed), grpcio and protobuf, and scikit-learn. Observed Python 3.13.5, NumPy 2.3.5, grpcio 1.80.0. The included runtime protobuf descriptors/stubs were built from the repository schema when grpcio-tools was unavailable. Use a fresh output directory; the original run resumed in a second warmed session for one Broadcast repeat. QPS is hardware-dependent; p95 in summary is the mean of three per-run percentiles, not a pooled percentile. Logs retain this run history.

```sh
python scripts/run_gate_b1.py /path/to/private/frozen outputs/stage_vi_b1
python scripts/verify_stage_vi.py
```

B4: use a separate GPU environment with datasets, sentence-transformers, FAISS CPU, torch, pandas, huggingface_hub, scikit-learn. Upload the extracted repository as a Kaggle input (the notebook also accepts a ZIP named Gate_runner.zip with the repository files at its root), enable Internet and GPU, then run `notebooks/DistMiniRAG_B4_Kaggle.ipynb`. Alternatively:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026 python scripts/run_gate_b4.py --out outputs/stage_vi_b4 --device cuda
```

The archived runner resolves dataset HEAD at execution; it does not enforce the archived revision. For exact snapshot replay use revisions recorded in each `provenance.json`: 2Wiki `fe713bfbd1afbca1a65246741a75890405d56a3a`, MuSiQue `3ac762478df3609852f18dd33652a16820660a5e`. Compare query IDs, counts and fingerprints before comparing results. The runner is preserved as executed. `--counts-only` skips embeddings and retrieval. Sampling is transductive: union of sampled question contexts, not an independent original IV-A replay. No generation evaluation in Stage VI external pools.

The verifier checks saved RPC metrics and retrieval Recall/AS/MRR, not raw passage text or GPU inference. B1 pair-cut recomputation requires the private frozen bundle. Never substitute Stage VI values for original historical measurements under the original labels.
