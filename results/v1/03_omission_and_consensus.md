> **v1 report** of the first pre-registered tests (14–15 December 2026), kept for the record. Several of its conclusions were revised later; the paper (Appendix A) is authoritative.

# Omission and consensus kill tests: results (2026-12-14)

Pre-registration: prereg/02_omission_and_consensus.md. Data: 3,509 (agent config, task) pairs with 5 runs; 1,074 flaky.

## Test 1: omission vs commission -> KILLED (19.1% < 20%)
Non-crash failed runs with a source patch in flaky pairs (n = 2,245), compared with the regions (enclosing function/class) edited by at least half of the successful siblings:
| Category | Share |
| :-- | --: |
| Same regions as successes, different content | 43.2% |
| Extra regions beyond any success | 27.4% |
| Omission (strict subset of core regions) | 19.1% |
| Disjoint from all successes | 7.3% |
| Other combination within success regions | 3.0% |

## Test 2: consensus (medoid) selection -> passed its rule, but a trivial baseline beats it
Patch similarity (Jaccard of normalized changed lines), flaky pairs: success-success 0.331, fail-fail 0.291, success-fail 0.203. Failures do cluster (attractors exist), but successes cluster more.

Gain over a random pick of the 5 runs (95% bootstrap CI over pairs):
| Selector | Flaky pairs (pass@1 51.7, oracle 100) | All pairs (pass@1 46.5, oracle 61.2) |
| :-- | --: | --: |
| Random among non-crash, non-empty runs | +2.7 [2.0, 3.4] | +0.8 [0.6, 1.1] |
| Smallest patch | -9.1 [-11.8, -6.6] | -2.8 [-3.6, -2.0] |
| **Largest patch** | **+8.3 [5.8, 11.0]** | **+2.6 [1.7, 3.4]** |
| Medoid (pre-registered) | +6.3 [4.0, 8.5] | +1.9 [1.2, 2.6] |
| Medoid among non-crash, non-empty | +7.1 [4.9, 9.4] | +2.2 [1.5, 2.9] |

(The baselines were added after seeing the medoid result; they are diagnostics, not pre-registered.)

## Reading
- Consensus is not the mechanism: picking the largest patch does at least as well, so the medoid mostly picks bigger, more complete patches. Consensus selection is also prior art (Agentless voting; Coherence Collapse 2603.24631 consensus variant, +3.0 pp, p = 0.08).
- Label-free selection recovers at most ~2.6 of the 14.7 pp between pass@1 and pass@5 on all pairs. Most of the headroom needs information from execution (tests), where prior art is dense (CodeT, Trae Agent, TestGRAD, DEI).
- Failures are mostly in the content of the change in the right place (43%) or spread into extra places (27%).
