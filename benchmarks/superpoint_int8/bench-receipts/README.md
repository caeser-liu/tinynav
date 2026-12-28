# Can a faster graph hide worse turns?

A robot team is comparing FP16 with a mixed INT8 SuperPoint model. The first Jetson run went from 2.235 to 1.888 ms. Yet one desk turn went from 42.19 to 83.73 mm of relative translation error. What would you tell a reviewer who only saw the first number?

This example gives an agent five measured answers, the original frame and timing tables and a local way to check which answer each receipt supports. It builds on the Knolo guides to [sharing a pack](https://github.com/HiveForensics-AI/knolo-core/blob/main/docs/guides/pack-share-mount.md), [portable receipts](https://github.com/HiveForensics-AI/knolo-core/blob/main/docs/guides/receipt-bundle.md) and [verified answers](https://github.com/HiveForensics-AI/knolo-core/blob/main/docs/guides/verified-answer.md). The example is independent of the TinyNav runtime.

## Try a replay

Use Node 20.20 or later and npm. The optional sparse checkout keeps the robot model files off this machine. The initial checkout and dependency installation need a network connection. You can then disconnect. No ROS, model files, GPU, external agent account or local credentials are needed.

~~~sh
git clone --depth 1 --filter=blob:none --sparse --single-branch -b codex/bench-receipts https://github.com/caeser-liu/tinynav.git bench-demo
cd bench-demo
git sparse-checkout set benchmarks/superpoint_int8/bench-receipts benchmarks/superpoint_int8/results benchmarks/superpoint_int8/tum/results benchmarks/superpoint_int8/tum/controls/results/rotation
cd benchmarks/superpoint_int8/bench-receipts
~~~

If you have the offline source archive, start in its **bench-receipts** folder instead. Keep the adjacent **results** and **tum** directories in place.

~~~sh
npm ci --ignore-scripts --no-audit --no-fund
npm start
npm test
npm run report
~~~

Open **report.html**. Pick *Fast turns* and select *desk 190 → 193*. Compare the translation and rotation errors, then pick *Lost* or *Gained* to inspect the other crossings. In the second panel, switch the citation and watch the statement comparison change. The page is an offline illustration of the verified run. It makes no requests and performs no cryptographic checks in the browser.

## Five queries

| MCP query | Scope | Result |
|---|---|---|
| orin graph latency | AGX Orin, batch one, 320 × 424, 64 means of 12 launches per run | The median fell 15.5–17.3% in four runs. This timer excludes copies and the rest of navigation. |
| paired threshold crossings | TUM xyz + desk, three frames apart | 1,369 → 1,366 of 1,380 within both limits. Eight crossed out and five crossed in. |
| rapid turns tail | 86 pairs with reference rotation ≥ 5°, original point order | Translation error p95 rose from 47.83 to 63.29 mm. Desk contributed 85 pairs. |
| largest translation increase | Same lag, sorted by INT8 minus FP16 error | Desk frames 190 → 193 changed by +41.53 mm. |
| rpy cauchy refit | Separate sequence, INT8 features fixed, solver changed | For 483 fast turns, p95 fell from 27.56 to 20.89 mm. Nine pairs improved across the limits, two regressed. |

Each pose needs translation error ≤ 50 mm and rotation error ≤ 2° to pass this local comparison. The limits are descriptive. Nearby frame pairs overlap. The point order affects the fitted pose, so the result does not isolate a causal effect of quantization. No claim about full-route reliability follows from these measurements.

## Inspect one record

~~~sh
node src/replay.mjs verify proof turns
node node_modules/@knolo/cli/bin/knolo.mjs receipt verify proof/turns.receipt.json --pack proof/bench.v5
node node_modules/@knolo/cli/bin/knolo.mjs receipt cite proof/turns.receipt.json --pack proof/bench.v5
~~~

The image has the following [pin](proof/pin.json).

~~~text
sha256     dad2e162f35a7450a945bc859688c67990c3cc1a3e690863c2c57e6e29c45f49
stateRoot  sha256-57f1666308d10272dd21184a0a28f7d7dd14ba5ac139a32b926922ebaed8c823
~~~

[Exact output of verify and cite](verification.json) includes all five bundles. For the turns query, verify returned **ok=true**, **integrity=record-and-replay**, **decision=allow**. Cite returned **knolo-verified-answer-v1** with bundle digest **sha256-dcb4e6c68fa36334cab2e796b83f2b47a2157fb59d6bde69a43b82562efcb5a7**.

### What does the reader check?

1. **Data.** [Seven input digests](observations.json) identify the exact measurements with LF line endings. The [reader](src/measure.mjs) checks the two timing plans per block, sample counts, frame gaps, unique pair IDs, solver status and recorded pass flags. It derives the numeric records again from the CSVs.
2. **Retrieval.** A fresh local home mounts only the pinned image and policy. [The client](src/mcp.mjs) talks to the published MCP server using stdio. It searches, reads the hit at its pinned root, and compares the object and offsets with the portable receipt. Each query must yield a single complete answer.
3. **Citation.** The published CLI verifies the saved record and produces the citation again. [The review](src/proof.mjs) checks it against the cited bundle.
4. **Meaning within this schema.** The receipt covers a query result. It cannot decide whether a sentence is true. [The local comparison](src/cards.mjs) requires an exact match between the retrieved entry, the recomputed record, the scoped statement and its citation. A free-form paraphrase is outside that check. A reviewer still needs to trust the data source, measurement method and review code.

The [tests](test/bench.test.mjs) include a graph claim rewritten as end-to-end navigation latency, a changed number, a citation from a different query, and a valid bundle swapped along with its matching citation. They also exercise the exact pass boundaries, both directions of threshold crossings and independent reconstruction of the image.

### Issue a new set

~~~sh
node src/replay.mjs measure
node src/replay.mjs issue fresh
node src/replay.mjs verify fresh
~~~

Use a new, absent directory for each issue run. A temporary publisher writes only five generated text entries to an isolated skills scope, runs knolo-box init and build, and copies out the image and policy. A separate temporary reader mounts the copy, queries the MCP server, and runs receipt export, verify and cite. Neither home is retained. The image is deterministic in the lockfile environment. Newly issued receipt IDs, timestamps and bundle digests vary.

To adapt this for another benchmark, replace the CSV adapter, the manifest and the five scoped questions together. Keep the typed comparison and both negative tests for mismatched evidence. Use the original measurements alongside this example, or set **BENCH_RECORDS** to a directory containing the same relative CSV paths.

## Provenance and redistribution

The original [timings](https://github.com/caeser-liu/tinynav/tree/323e378dc29e9687518a4a282b10d10515dee498/benchmarks/superpoint_int8), [paired poses](https://github.com/caeser-liu/tinynav/tree/323e378dc29e9687518a4a282b10d10515dee498/benchmarks/superpoint_int8/tum) and [separate solver control](https://github.com/caeser-liu/tinynav/tree/323e378dc29e9687518a4a282b10d10515dee498/benchmarks/superpoint_int8/tum/controls) predate this reader. The graph comparison used [UniflexAI's reference sequence](https://huggingface.co/datasets/UniflexAI/rosbag2_go2_exposure_1k). The package contains no recordings, images, model weights, private conversations or account credentials.

The source code and original pack text here are provided under [Apache-2.0](LICENSE). The TUM-derived frame measurements retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution belongs to J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers, [A Benchmark for the Evaluation of RGB-D SLAM Systems](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), IROS 2012. Changes include resampling, timestamp association, interpolation, paired pose estimation and aggregation.
