# Dist-MiniRAG v5.8.0 — research software and numerical artifacts

Research code and numerical artifacts for semantic sharding, selective retrieval and controlled evidence utilization. **Not yet published; not an anonymous release.** The R5.8 submission manuscript is distributed separately. Stage V (R2–R4) is a separately rebuilt, transductive HotpotQA pool, not exact original Stage III reproduction.

## Quick CPU verification
Python 3.11, NumPy, pandas and scikit-learn; see `.github/workflows/tests.yml` for exact CPU test dependencies.
```sh
pip install numpy==2.1.3 pandas==2.2.3 scikit-learn==1.6.1
python -m unittest discover -s tests -v
python scripts/audit_artifacts.py
python scripts/verify_scored.py
python scripts/verify_stage_vi.py
sha256sum -c MANIFEST.sha256
```
Stored text-free scores permit checking aggregates, not recomputing EM/F1 from answer strings. Archived Stage I–IV raw traces are incomplete; the original audit covers specified artifact CSVs, not complete gRPC reproduction.

## Reproduce Stage V from frozen inputs
Acquire the separately distributed six-file frozen bundle only after license/attribution clearance. Exact input hashes are in `artifacts/r2/report.json`. Use the original NumPy retrieval backend (do not install FAISS for exact backend parity), and set single-threaded BLAS for retrieval. The generation environment is recorded under `artifacts/r3` and `artifacts/r4`; install `requirements-r3.txt` and a compatible CUDA PyTorch build. The observed environment was Python 3.13.16, torch 2.11.0+cu130, Tesla T4, Transformers 4.51.3. Versions in CPU CI differ from the Kaggle environment.
```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/run_r2_independent.py --inputs /path/to/frozen --out outputs/r2
python scripts/validate_and_match.py --inputs /path/to/frozen --out outputs/r2
python scripts/run_r3.py --inputs /path/to/frozen --out outputs/r3 --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
python scripts/run_r4.py --inputs /path/to/frozen --out outputs/r4
```
R3/R4 use the archived R2 traces in this repository by default. Use a new output directory for independent inference. R4 graph-only and five-query smoke are available with `--graph-only` or `--limit 5`; smoke outputs are not scientific results. For full prediction-level verification (requires private result archives and frozen data):
```sh
python scripts/verify_r3.py --inputs /path/to/frozen --results /path/to/r3_extracted
python scripts/verify_r4.py --inputs /path/to/frozen --r3 /path/to/R3_results.zip --r4 /path/to/R4_results.zip --out outputs/r4_verified.json
python scripts/r5_statistics.py --r3 /path/to/r3_extracted --r4 /path/to/r4_extracted/full --out outputs/r5
```
The R5 statistical family is the eight previously reported R3/R4 F1 contrasts; 100,000 paired resamples, Bonferroni-adjusted percentile intervals. It is a post-hoc sensitivity analysis, not a new GPU run. `scripts/rebuild_stage_v.py` implements the Kaggle sampling/embedding protocol with pinned upstream revisions; syntax checked but not executed against upstream in R5. It is a candidate rebuild, not a guaranteed byte-identical reproduction. Never silently substitute rebuilt vectors or query IDs into frozen replay.

## Publication gate
See `DATA_LICENSE.md`, `docs/RELEASE_GATE.md` and `docs/R4_PROTOCOL.md`. Raw passage/question/answer text, predictions, model weights and the private annotation sheet are deliberately excluded. Code retains the original MIT license; numeric artifacts and identifiers still require redistribution review. Verify author metadata, attribution and redistribution terms, and run CI on the actual remote repository. The conference submission is single-blind. The repository URL is recorded in CITATION.cff; the intended release tag is v5.8.0.

## Stage VI — rebuilt-pool diagnostics (R5.7)

Stage VI is additional exploratory evidence, not recovery of the original Stage I, III or IV-A inputs. The historical IV-A corpus sizes remain unknown. See [protocol and verification](docs/stage_vi/README.md) and [release notes](docs/RELEASE_NOTES_R5.7.md).

- `artifacts/stage_vi/b1`: pair-cut diagnostics, six gRPC runs and 1,800 timed query records. Broadcast/Fixed-5 mean per-run p95: 444.95/339.47 ms (rebuilt HotpotQA, NumPy exact, single host, injected delay).
- `artifacts/stage_vi/b4`: new 2WikiMultiHopQA and MuSiQue pools (2,126 and 4,518 distinct paragraphs; 300 queries each), 20 aggregate rows and 6,000 retrieval traces with identifiers, not text.
- `scripts/verify_stage_vi.py`: verifies stored RPC summaries and external retrieval metrics from identifiers; no new GPU or RPC run. No independent timing reproduction or original-pool recovery is claimed.

The code and artifacts are intended for public release subject to third-party redistribution review (`DATA_LICENSE.md`). No main manuscript, frozen source text, model weights or raw generated answers are included in this package.

## Companion supplementary material

[Supplementary PDF](docs/supplementary.pdf) contains Tables S1–S26, Algorithm S1 and supporting figures. See [artifact index](docs/ARTIFACT_INDEX.md). The main paper is submitted separately.
