# Contribute driver benchmark results

1. Run the [driver benchmark](../../docs/DRIVER_BENCHMARK.md) on your GPU.
   Add `--llm` to include llama.cpp measurements. Allow roughly 2 GB of
   downloads on the first run and several minutes of extra runtime.
   If you have a stock capture, run both drivers with matching settings and
   startup state. A single nvdriver capture is welcome.
2. Create the local sharing files.

   ```sh
   python3 tools/driver_bench.py report stock.json nvdriver.json --out-dir share
   # Or, for a single driver
   python3 tools/driver_bench.py report nvdriver.json --out-dir share
   ```

3. Review `report.md` and `result.json` before sharing. The report tool removes
   identifying metadata such as GPU UUIDs, serials, PCI addresses, host and
   user names, local paths, MAC/IP addresses and raw diagnostics. It keeps
   the GPU model, PCI vendor/device ID, software versions, settings and
   measurements. The tool never uploads results.
4. Open a [Real-Silicon GPU Bring-up Report issue](../../.github/ISSUE_TEMPLATE/gpu_bringup_report.yml)
   and use its requested **Benchmark** field to paste `report.md` and attach
   `result.json`. If the issue form rejects a JSON attachment, use a ZIP.
   For a [field report PR](../../docs/FIELD_REPORTS.md), add `result.json` at
   `benchmarks/results/<arch>/<gpu-slug>-<YYYYMMDD>.json`, using the path printed
   by the report command. Regenerate the [results summary](SUMMARY.md) from
   the repository root and include it in the PR.

   ```sh
   python3 tools/benchmark_results_table.py
   ```

   Add `--combined` to also write `COMBINED.md` with median measurements,
   stock-to-nvdriver comparisons, and notes for unavailable values.
