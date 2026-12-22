# Hardware feasibility (Sprint 4, task 3)

RTX 5060 Laptop GPU with 8 GB, 16 GB of RAM, Windows 11. Models: Qwen3-VL-2B in bf16 and Qwen3-VL-4B in NF4.

## 1. Answers

- **Both models fit on the GPU together.** They use 7,458 of 8,151 MB, and sharing slowed neither by more than 3%.
- **Break-even is about 45% escalation.** Below that share the cascade is cheaper than the 4B alone. If the models have to be swapped instead, break-even falls to 38% with one swap per 1,000 questions and 4% with one per 100.
- **The saving is small.** One 2B call already costs 55% of a 4B call, so a cascade starts with more than half the 4B's price spent.
- **The cascade makes slow answers slower.** Its 95th-percentile response time is 0.74 s, against 0.49 s for the 4B alone, because an escalated question waits for both models.

## 2. Warm inference, both models loaded

203 questions, every fourth of the 812, in shuffled order. The looks alternated so that both models saw the same conditions. Mains power throughout.

| Call | GPU time: mean | median | 95th percentile | End to end: mean | median | 95th percentile |
|---|---|---|---|---|---|---|
| 2B, 768 px | 0.197 s | 0.215 s | 0.270 s | 0.210 s | 0.233 s | 0.288 s |
| 4B NF4, 768 px | 0.357 s | 0.386 s | 0.473 s | 0.370 s | 0.409 s | 0.491 s |
| 2B, 1024 px | 0.450 s | 0.472 s | 0.499 s | 0.471 s | 0.490 s | 0.520 s |

## 3. Response time when questions arrive one at a time

At the primary budget of 30% escalation:

| End-to-end response time | Mean | Median | 95th percentile |
|---|---|---|---|
| 2B alone | 0.21 s | 0.23 s | 0.29 s |
| Cascade | 0.31 s | 0.27 s | 0.74 s |
| 4B alone | 0.37 s | 0.41 s | 0.49 s |

The median improves and the tail gets worse.

## 4. Cold start and switching

|  | 2B (bf16) | 4B (NF4) |
|---|---|---|
| Import libraries, files cached | 1.7 s | 1.6 s |
| Load in a fresh process, files cached | 8.0 s | 17.1 s |
| First call after loading | 1.29 s | 1.33 s |
| Reload while switching, same process | 4.4 s | 11.8 s |
| Unload | 0.11 s | 0.14 s |

- **First use of the day is far slower.** With no files cached, importing the libraries took 83 s and loading the 2B took 62 s, against about 8 s to load it later.
- **Switching** from the 2B to the 4B adds about 12 s. It was measured with files already cached, so it is a best case.

## 5. Memory

| State | Allocated by the models | GPU memory in use (driver) | Peak RAM of the process |
|---|---|---|---|
| 2B loaded | 4,059 MB | 4,152 MB | 2,113 MB |
| Both loaded | 6,835 MB | 6,998 MB | 2,485 MB |
| Both, after 609 calls | 6,867 MB | 7,458 MB | 2,485 MB |
| 2B alone, peak while answering | 4,229 MB | 4,460 MB | 2,073 MB |
| 4B NF4 alone, peak while answering | 3,038 MB | 3,264 MB | 2,405 MB |

RAM is the tighter limit: about 1–3 GB was free, and each process peaked at 2.1–2.5 GB.

## 6. Batched throughput

64 questions, one model on the GPU at a time:

| Batch size | 2B: GPU s per question | Peak memory | Same answer as one at a time | 4B NF4: GPU s per question | Peak memory | Same answer as one at a time |
|---|---|---|---|---|---|---|
| 1 | 0.204 | 4,228 MB | 100% | 0.364 | 3,038 MB | 100% |
| 4 | 0.190 | 4,631 MB | 98% | 0.329 | 3,508 MB | 97% |
| 8 | 0.189 | 5,168 MB | 98% | 0.325 | 4,196 MB | 100% |
| 16 | 0.190 | 6,116 MB | 98% | 0.337 | 5,432 MB | 100% |

- **Batching saves only 7–11%** and stops helping beyond 8 questions. Images dominate the work, and they are not shared between questions.
- **Batching slightly changes answers.** Padding shifts log-odds by up to 0.9, and up to 3% of answers flipped.

## 7. Break-even escalation

The cascade is cheaper than the 4B alone while the escalated share stays below 1 − (2B cost + switching per question) / 4B cost.

| Mode | Break-even share |
|---|---|
| Streaming, both models loaded | 45% |
| Batched, both models loaded | 42% |
| Batched, one swap per 100 questions | 4% |
| Batched, one swap per 1000 questions | 38% |
| Batched, one swap per 10000 questions | 42% |
| Streaming calls, one swap per 100 questions | 10% |
| Streaming calls, one swap per 1000 questions | 41% |

- **Streaming with both models loaded** is the cascade's best case, and it needs all 8 GB.
- **Whether a cascade saves money also depends on the baseline chosen.** Against the 4B in int8, which is slower and no more accurate, break-even would look like 59%. That compares with a weak baseline, not with the best direct option.

## 8. Power state matters

- **The first benchmark ran without mains power**, with the GPU capped at 40 W. Calls were 2.5–2.8 times slower. Mains power returned partway through, so the timings were redone in full.
- **The cost ratio held up better than the absolute times.** It stayed at 0.55–0.59 while both models alternated in one run. Timings from separate runs gave ratios up to 0.69 (Sprint 3), which would put break-even at 31% instead of 45%.
- Record the power state with every timing, and compare models only within one run.

## 9. Conclusion

The hardware allows the cascade, but the most it can save at a useful setting is about 15% of GPU time. That is the budget on which it lost to the 4B alone.
