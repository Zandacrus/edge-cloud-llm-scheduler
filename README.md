# Edge–Cloud LLM Inference Scheduler

My solution to **Edge–Cloud Collaborative Scheduling**, problem A of the **ICPC 2026 Online Challenge 1 (powered by Huawei)**, a multi-day optimisation contest hosted on Codeforces.

- Contest announcement: https://codeforces.com/blog/entry/155646
- Problem statement: https://codeforces.com/contest/2251/problems

**Result (handle `zark007`):**
- **628th** on the preliminary tests that could be run during the contest (15,973.868 / 22,000).
- **1005th** on the final frozen tests used after the contest.

---

## The problem

To keep user data private, an LLM is split across machines. The first and last layers run on one private **edge** computer, and the heavy middle layers run on up to 8 leased **cloud** computers. One serial FIFO link carries data in each direction (uploads and downloads).

Each request travels edge → cloud → edge once for **prefill** (processing the prompt). It then makes the same trip once for every output token during **decode**:

```
prefill:  P PRE (edge) → upload → P PROC (cloud) → download → P POST (edge)
decode:   D PRE (edge) → upload → D PROC (cloud) → download → D POST (edge)   × L_out
```

- Every machine runs one task at a time. Every task pays a fixed schedule cost **S** on top of its run time, which comes from a piecewise-linear table.
- Decode steps of many requests can be **batched** into one task. Prefill tasks always hold a single request, but the cloud part can be **split into pieces** of layers.
- Each request is assigned to one cloud when it arrives and stays there for its whole life.
- The program is **interactive**. The judge sends a frame of events (arrival, task done, transfer done, finished), and the scheduler replies with the tasks to start on the idle machines. The scheduler cannot see future arrivals or how many tokens a request will produce.
- **Score per test (0–1000):** a weighted mix of throughput and of how far the mean time-to-decode-ready (**TDR**) and mean time-per-output-token (**TPOT**) exceed their targets SLO1 and SLO2. The weights range from pure throughput to pure latency across the 22 tests.

In real systems, this is the scheduling core of disaggregated, split-model LLM serving: batching, chunked prefill, prefill/decode interference and request placement under uncertainty.

## Repository contents

| File | Purpose |
| --- | --- |
| `edge_cloud_scheduler.cpp` | The complete solution: one self-contained C++17 file. |
| `README.md` | This document. |
| `LICENSE` | MIT. |

## Build and run

```bash
g++ -std=c++17 -O2 -o scheduler edge_cloud_scheduler.cpp
./scheduler          # speaks the interactive protocol on stdin/stdout
```

The default build behaves exactly like my final contest submission. Every alternative idea I tried is kept as an option in the `Policy` struct at the top of the file. The flag below switches to the choices of my best Phase 1 submission:

```bash
g++ -std=c++17 -O2 -DPHASE1_PRESET -o scheduler_phase1 edge_cloud_scheduler.cpp
```

## How I approached it

1. **Correctness first.** I modelled each request as a state machine that moves forward only when the judge reports an event. I matched the statement's worked example byte for byte before optimising anything, because any protocol mistake scores 0 on that test.
2. **Recovering the hidden test parameters.** The judge printed `tp`, `dist`, `norm_tp`, `norm_c` and the score for each test. By inverting the scoring formula I recovered each test's weights, `w_tp = (score − norm_c)/(norm_tp − norm_c)`, and its latency baseline, `dist_base = dist / (1 − norm_c)`. This showed which tests rewarded throughput and which rewarded latency.
3. **One change per experiment.** Only two submissions were allowed every 15 minutes. I spent each window on two variants of my best solution, each changing exactly one thing, and compared the results test by test to see which bottleneck each change affected.
4. **Two independent implementations.** Phase 1 was an object-oriented scheduler driven by a `Policy` struct of switchable strategies. In Phase 2 I rebuilt the scheduler from a minimal legal baseline, adding one mechanism at a time to find out which ideas really carried the score. The final submission is Phase 2's tuned core plus Phase 1's strongest idea.

## Bottlenecks and what I did about them

### 1. Which ready task runs next → SLO-normalised urgency
Several kinds of work usually compete for the same machine: four lanes on the edge (D POST, P POST, D PRE, P PRE), and P PROC against D PROC on each cloud. Fixed priorities such as "prefill first" were wrong about half the time. Each lane's oldest member now gets **urgency = waiting time ÷ its SLO**, and the most urgent lane wins. Dividing by the SLO puts prefill work (judged against SLO1) and decode work (judged against SLO2) on one scale. *About +1,100 over fixed priorities.*

### 2. Measuring prefill waits from arrival
TDR is measured from arrival, but I first measured urgency from when a request became ready for its *current* step. A request that had already waited a long time for P PRE then looked fresh again at P PROC. Prefill urgency is now measured **from arrival** at all three prefill steps, with one reference, `min(SLO1, SLO2)`, at every step. *+146 and +120.*

### 3. Shortest Job First
Prefill is never batched, and its cost grows with the input length. Once a prefill lane wins a machine, the shortest input is served first. Enabling this separately on the edge and on the clouds improved almost entirely different tests, which showed they were **separate bottlenecks**. *+672 combined, my largest single gain.*

### 4. Chunking long prefills
Splitting P PROC into pieces lets decode work slip in between them, but every piece pays S again. I measured 4 → 2 → 1 pieces: each step down helped (+238, then +14). Once Shortest Job First stopped long prefills from piling up, the extra S cost outweighed the blocking. The final solution runs each prefill as **one piece**. (`prefillPieces` re-enables chunking.)

### 5. Decode batch size
A batch pays S once and takes only slightly longer than a single request. Capping batches to protect latency turned out worse than **batching everything that is ready**: fewer schedule costs free the machines sooner for everyone, so even latency-weighted tests improved. *+162; forcing smaller batches cost −126.* Phase 1 instead used a DP over the task-time table that finds the cost-minimising split of the ready set (`DP_OPTIMAL_SPLIT`).

### 6. Choosing a cloud for each request
The choice is permanent and made without knowing the output length. Each cloud gets a live load score: `active requests + 2 × queued prefill − queued decode`. Queued decode work *lowers* the score because it will be absorbed into one batch. The lowest score wins, and cumulative busy time only breaks exact ties: as a main signal it never decays, so one early long task kept an idle cloud disfavoured forever (*−607*). Phase 1 used a fixed-seed random order inside each round of K arrivals, which beat round robin by about +350.

### 7. First-token vs continuing decode → admission holdback
TPOT measures the gap between *consecutive* tokens. A request's first decode step has no gap to protect, and its TDR is already recorded. A continuing request, by contrast, has a scored gap growing while it waits. When a D PRE or D PROC batch is formed and any continuing members are ready, **only the continuing members are admitted**. This sets up a batching rhythm:

1. Continuing requests run promptly.
2. Meanwhile, first-token requests pile up for free as prefills finish.
3. When no continuing request is ready, the whole pile launches as one large batch, paying S once.
4. That batch becomes the next large group of continuing requests, and the cycle repeats.

In Phase 1, removing this priority cost about 2,000 points. Bringing it into Phase 2 gave the final score.

### 8. The serial upload queue (Phase 1)
Every P PRE and D PRE ends in an upload through one shared FIFO link. If that link is busy anyway, finishing a PRE early gains nothing, while delaying the POST delays another request's TDR. The `UPLINK_AWARE` rule tracks when the link becomes free (transfer times are deterministic) and runs PRE first only if `max(pre, uplinkWait) ≤ max(post, uplinkWait − pre)`.

### 9. Arbitrating with the real score (Phase 1)
Urgency ratios approximate the score, but the real latency penalty `sqrt(excess_tdr² + excess_tpot²)` is quadratic. A delay costs far more when a target is already badly missed. `SCORE_MARGINAL` tracks the live mean TDR and TPOT. It estimates how much `excess²` would grow if decode waited for prefill, and vice versa, and picks the choice that grows it less. This was part of my best Phase 1 versions.

## Score progression

**Phase 1** (object-oriented, policy-driven): 15,479 → 15,485 → 15,835 (random cloud assignment) → 15,851 (decode priority, DP batch splitting) → **15,877** (score-marginal arbitration).

**Phase 2** (rebuilt from a minimal baseline):

> 12,019 (legal baseline) → 13,398 (batch every ready decode) → 14,488 (urgency arbitration) → 15,071 (prefill urgency from arrival) → 15,743 (Shortest Job First) → 15,918 (no chunking, no batch cap) → 15,926 (load-weight tuning) → **15,973.868** (admission holdback from Phase 1)

## Ideas that failed, and why

- **Anti-starvation override for Shortest Job First (−561, −387, −270).** The first version compared waits against SLO2, so it fired almost constantly and quietly turned SJF back into FIFO. On these tests, SJF's average gain was worth more than protecting the occasional long request.
- **Boosting decode priority on the edge (−21, −3).** Edge time given to decode is taken from prefill, which is what feeds new requests into decode. Starving an earlier pipeline stage eventually starves the stage you meant to help.
- **A change with zero effect (identical score on all 22 tests).** My first first-vs-continuing rule only acted when a batch was too large to admit everyone, which never happened once batches had no cap. Working out why led to admission holdback.

## Map from ideas to code

| Idea | Where in `edge_cloud_scheduler.cpp` |
| --- | --- |
| Urgency lanes | `urgencyReady`, `urgencyArrival`, `chooseEdgeLane`, `dispatchCloud` |
| Shortest Job First | `peekPrefill`, `takePrefill` |
| Chunking | `dispatchCloud` (`Policy::prefillPieces`) |
| Batch sizing and DP split | `chooseBatchSize`, `BatchDP` |
| Admission holdback | `applyFirstDecodePolicy`, `takeDecodeGroup` |
| Cloud selection | `selectCloud` |
| Uplink-aware PRE/POST | `queueUpload`, `preFirst` |
| Score-marginal arbitration | `LiveStats`, `decodeFirst` |

## License

[MIT](LICENSE) © 2026 Arkanil Paul
