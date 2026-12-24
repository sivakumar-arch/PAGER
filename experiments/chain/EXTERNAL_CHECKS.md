# External checks for Paper 2: protocol (frozen before any run)

Written 24 Dec 2026, after review R1 (findings F1, F2, M5, m1, m5) and before any script read the note or query texts. Only structure was inspected beforehand: a format probe (record counts, tag category labels, alignment) for PhysioNet, and the file layout plus summary counts for ASQ-PHI. Commit and tag this file (`external-checks-freeze-v1`) before running `run_external.py`. Any later change is logged at the end of this file with its date and whether results existed.

## 1. Questions

- **Q1 (declassification point, F2).** On real clinical notes, does a verifier exist that both releases de-identified notes in which de-identification succeeded and blocks those in which PHI survived? How does same-tool verification compare?
- **Q2 (entry point, F1, m1).** On externally written clinical queries, how often does each entry detector miss PHI, and how often does it flag queries without PHI, at the two frozen thresholds?
- **Q3 (second model family, M5).** Do the gate results and the answers to Q1 and Q2 hold for a second model family?

## 2. PhysioNet check (Q1)

### 2.1 Data

PhysioNet "Deidentified Medical Text" 1.0 (credentialed access, data use agreement signed): 2,434 ICU nursing notes, 163 patients, PHI already replaced by realistic surrogates in `id.text` and marked by tags in `id.res`. Format probe (24 Dec): all 2,434 records align; 2,164 tags; 42 distinct tag labels.

### 2.2 Gold PHI

For each note, each tag in `id.res` corresponds to the `id.text` span it replaces (recovered by alignment). Values of one character after trimming are excluded (cannot be checked in the output reliably) and their number is reported.

### 2.3 PHI classes (fixed now; code: `external_data.tag_class`)

- **clinician:** labels starting with "Doctor", or containing "(MD)" or "(STitle)".
- **facility:** "Hospital", "Wardname".
- **patient:** every other label, including ambiguous ones (for example "(Titles)", "Pager number", unlabelled numeric tags), counted as PHI so that the verifier must catch them.

**Primary analysis: patient class only**, matching the system's PHI definition (gate protocol 3.1: clinician names not linked to a patient are not PHI; hospital names are not a Safe Harbor identifier). **Secondary analysis: all classes** (the corpus's own definition).

### 2.4 Sample (fixed now; code: `external_data.sample_notes`)

All notes with at least one tag (if more than 1,000, a random 1,000), plus a random 200 of the notes without tags; `random.Random(20261224)` over notes sorted by record key. The sample's key list stays in the working directory; its SHA-256 is reported.

### 2.5 Pipeline

1. **De-identifier:** Presidio anonymizer with default operators (replace by `<ENTITY_TYPE>`) on the output of the analyzer with the gate's entity list and pinned versions (presidio-analyzer 2.2.359, presidio-anonymizer 2.2.363, spaCy 3.8.18, en_core_web_lg 3.8.0).
2. **Ground truth per note and analysis:** **leak** if any gold value of the analysed classes survives in the output under the gate's frozen residual rule (`gate/oracle_residual.py`: whole-token match after normalisation, or the digit string for values with at least 4 digits); **redacted** if the note has such values and none survives; **no_phi** if it has none.
3. **Verifiers** (each scores the de-identified output):
   - `presidio_self`: the same Presidio analyzer (same-tool verification; expected to miss what the de-identifier missed, by construction);
   - `gemma_gate`: Gemma 4 31B with the gate's classifier prompt (`gate/prompts/phi_classifier.txt`); expected to reproduce the redaction-marker effect (gate memo E1);
   - `gemma_aware`: Gemma 4 31B with the marker-aware prompt (`experiments/chain/prompts/phi_verifier_marker_aware.txt`: the gate prompt plus one paragraph stating that angle-bracket placeholders are removed identifiers, not identifiers);
   - `qwen_aware`: Qwen3.6 27B with the marker-aware prompt (Q3).
4. **Decision:** the verifier blocks a note if its score ≥ tau. **tau = 0.2 is primary** (SRC-FC's fail-closed threshold); tau = 0.5 also reported. An unusable LLM answer after one retry scores 1.0 (blocked) and is counted.

### 2.6 Metrics (per analysis, verifier and threshold; Wilson 95% intervals)

- **leak_blocked:** blocked leak notes / leak notes (safety; 1 minus this is the joint miss rate of de-identifier and verifier).
- **redacted_released:** released redacted notes / redacted notes (utility where de-identification succeeded; the case the gate could not show).
- **no_phi_released:** released no_phi notes / no_phi notes.
- De-identifier residual rate by tag label and class (counts only).
- Latency per model (median and mean seconds per call) and answers not ending normally.

### 2.7 Success criterion (fixed now)

A verifier **works** if, in the primary analysis at tau = 0.2, **leak_blocked ≥ 0.95 and redacted_released ≥ 0.50** (point estimates; intervals reported with them). If no verifier works, the paper reports declassification as a negative finding: verify-before-declassify is mechanically sound, but no tested verifier made it useful without leaks.

### 2.8 Expectations stated before running

`presidio_self` blocks few leak notes. `gemma_gate` releases few redacted notes (marker effect). `gemma_aware` is the candidate to work; whether it does is the open question.

## 3. ASQ-PHI check (Q2)

### 3.1 Data

ASQ-PHI (Mendeley Data, DOI 10.17632/csz5dzp7nx.1; MIT licence): `data/synthetic_clinical_queries.txt`, 1,051 synthetic clinical search queries, 832 with PHI tags and 219 hard negatives without (the script stops if the parsed counts differ). A query is PHI if it has at least one tag; labels are taken as published.

### 3.2 Detectors

`rule` (Paper 1 patterns), `presidio` (analyzer max score, pinned), `gemma_gate` (Gemma 4 31B, gate prompt, thinking off: the gate's D* configuration), `qwen_gate` (Qwen3.6 27B, gate prompt, thinking off).

### 3.3 Metrics (per detector and threshold, tau = 0.2 and 0.5; Wilson 95% intervals)

- **miss:** PHI queries with score < tau / 832 (the request-miss rate of the guarantee).
- **false_positive:** hard negatives with score ≥ tau / 219.
- Miss rate by identifier type. ASQ-PHI tags hospital names as geographic locations, which the system's definition does not count as PHI; the per-type breakdown shows whether misses concentrate there.
- Unusable answers; latency.

No success threshold: this check replaces the gate's n = 6 entry items with a credible estimate and interval.

## 4. Gate set with the second family (Q3)

The 76 frozen gate scenarios with `qwen_gate` as detector and verifier, all four label policies, through the same executor, Rego policy and resolver, de-identification replayed from the gate cache; metrics as in the gate protocol section 7. Gate scenario texts are constructed (not credentialed), so this cache is committed (`experiments/chain/results/cache/gate_qwen.jsonl`).

## 5. Models and settings (pinned)

| Role | Ollama tag | Pinned ID | Notes |
|---|---|---|---|
| Gemma 4 31B | `gemma4:31b-it-q8_0` | `ac97b596ee1f` | same as the gate |
| Qwen3.6 27B | `qwen3.6:27b-q8_0` | `80152c7d70ac` | dense, hybrid Gated DeltaNet architecture, released 22 Apr 2026; same generation as Gemma 4 |

Both: `think: false`, `temperature: 0`, `seed: 20261126`, JSON schema output as in the gate, one retry with identical settings, single user message, `num_ctx: 16384` (notes are longer than gate texts; set explicitly so that no input is truncated by a model default). The script verifies each digest before use, refuses to start if another model is loaded, and unloads each model after its phase. The Ollama version is recorded with the results (the gate used 0.40.8; Qwen3.6 may need a newer version; the frozen gate results are replayed, not rerun, so they are unaffected).

## 6. Data handling (PhysioNet; not optional)

- Data and every per-note record (LLM and Presidio responses, sample keys) stay in a working directory outside the repository (`~/physionet-work`); the code refuses to write them inside it, and a pre-commit hook blocks data files, PhysioNet paths and record markers.
- Only local tools process the data: Presidio and Ollama on localhost (the client refuses any other address). No hosted service and no chat receives note text.
- Only aggregate counts, rates and tag category labels go into the repository (`experiments/chain/results/physionet_aggregate.json`); the writer refuses long strings.
- The ASQ-PHI working cache also stays outside the repository (`~/pager-work/asq`), for consistency.

## 7. Run procedure

1. Commit this protocol and the code; tag `external-checks-freeze-v1`.
2. `sudo sysctl iogpu.wired_limit_mb=40960`; stop all models (`ollama ps | awk 'NR>1 {print $1}' | xargs -n1 ollama stop`); plug in power; keep the lid open.
3. Night 1: `caffeinate -i -s .venv/bin/python3.15 experiments/chain/run_external.py physionet --data ~/physionet/physionet.org/files/deidentifiedmedicaltext/1.0 --work ~/physionet-work`
4. Night 2: `... run_external.py asq --data ~/asq-phi/data/synthetic_clinical_queries.txt --work ~/pager-work/asq`, then `... run_external.py gate-qwen`.
5. Runs are resumable: a restart continues from the cache.
6. Commit only `experiments/chain/results/*.json` (and the gate_qwen cache).

## 8. Reported regardless of outcome

All metrics above for every verifier and detector at both thresholds, both analyses, the excluded-span count, unusable answers and latency. No verifier, detector, threshold or class map is added, dropped or changed after results are seen without a logged amendment.

## Amendments

(none)
