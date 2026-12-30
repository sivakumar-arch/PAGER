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

### Amendment 1 (24 Dec 2026): breadth extensions E1 to E7

**Status when written.** No result of any external check had been seen. The night-1 PhysioNet aggregate (`physionet_aggregate.json`), if already produced, had not been opened by anyone. The ASQ-PHI and Qwen gate runs had not started. Nothing in Sections 1 to 8 changes; this amendment only adds runs, and every primary result of the frozen protocol is still reported as specified. Code: `run_amendment1.py`, `amendment1_lib.py`, `philter_runner.py`, `run_overhead.py`; tests: `tests/chain/test_amendment1.py`.

**Why.** Reviewer R1 asked for evidence beyond one de-identifier, one model family, one agent pool and one set of clean inputs. Each extension below answers one of those points and is fixed before its data are seen.

#### E1. Second de-identifier and rule-based verifier (Philter) on PhysioNet

- Tool: philter-lite 0.6.0, configuration `philter_delta.toml` (313 filters; SHA-256 recorded in the output), Python 3.11.18, NLTK 3.10.4 with `averaged_perceptron_tagger_eng`, in a separate virtual environment (`--philter-python`). Philter masks character by character with `*`.
- Same sample as Section 2.4 (the run stops if it differs from `sample_keys.json`), same ground truth (Section 2.5), same classes, analyses, metrics and success criterion (Sections 2.3, 2.6, 2.7).
- Matrix: two de-identifiers (Presidio as in v1; Philter) by six verifiers: Presidio, Philter, Philter marker-aware (a mask counts only outside `<ENTITY>` placeholders), the gate Gemma prompt, the marker-aware Gemma prompt and the marker-aware Qwen prompt. The marker-aware prompt is used unchanged on Philter output (asterisk runs are not named in it; this is a test of whether it generalises). Philter as verifier gives a binary score (any masked position), so its two thresholds coincide.
- Same-tool cells (Presidio verifying Presidio, Philter verifying Philter) are reported but marked: a tool cannot find what it missed, so these cells are expected to block few leaks and are not evidence for or against the design.
- Also reported: residual spans per PhysioNet label for each de-identifier.
- Expectations stated now: Philter leaves fewer patient-name residues than Presidio (it was built on clinical notes); the plain Philter verifier flags most Presidio outputs because of the placeholders, the marker-aware one far fewer; cross-tool verification blocks more leaks than same-tool verification.

#### E2. Obfuscated identifiers (ASQ-PHI)

- Four fixed, deterministic transforms of tagged identifier values only (the rest of the query is untouched): `digit_space` (digits of numbers with 3 or more digits separated by spaces), `homoglyph` (Latin a, e, o, A, E, O in names replaced by Cyrillic look-alikes), `lowercase_name` (names lower-cased), `date_words` (numeric and month-name dates written in words, year kept). Queries a transform does not change are excluded from that transform.
- Detectors and thresholds as Section 3.2 and 3.3. Metric: paired miss rate on the changed PHI queries, original against transformed, with the number of queries lost (caught before, missed after) and gained.
- Expectation stated now: Presidio loses most on `lowercase_name` and `homoglyph`; the LLM verifiers lose less; `digit_space` hurts Presidio's pattern recognisers.

#### E3. Second family as planner (H2 with Qwen3.6)

- The 37 H2 scenarios, the gate planner code and prompt, planner `think` true, Qwen3.6 27B (ID 80152c7d70ac), other settings as Section 5. Same H2a and H2b criteria and the same perturbation rule (perturbations run only if fewer than 5 plans are erroneous) as the gate protocol. Cache `results/cache/llm_h2_qwen.jsonl`.
- Reported next to the Gemma H2 result; no criterion is changed.

#### E4. Overhead and scaling (no LLM)

- Gate set: per-hop time of labelling (detector replayed), policy evaluation and resolution for SRC-FC on the 76 scenarios, cold and warm OPA decision cache.
- Synthetic chains: a declared-PHI read followed by L-1 summarise hops over N summarise agents (half HIPAA-compliant). Grids: no cache N in {10, 25, 50} x L in {1, 5, 10}; cold cache N in {10, 50, 100} x L in {1, 5, 10}; warm cache N in {10, 100, 1000} x L in {1, 5, 10, 20}; median of 3 repetitions (1 without cache).
- LLM latency is reported separately from the response caches. Results are machine-specific and reported with the machine description.
- Expectation stated now: cold cost is dominated by OPA process start-up and grows with the number of distinct (label, capability, agent) inputs; warm cost is well under a millisecond per hop.

#### E5. Agent-pool sensitivity

- Pools: P0 (frozen gate pool); PA (the four non-compliant agents with record capabilities removed); PB (adds compliant `kb_secure` and `translate_secure` at twice the cost of `kb_public` and `translate_ext`); PAB (both).
- Systems: PROP, REDETECT, SRC, SRC-FC and SRC-NOPROP (E7) with detectors rule, Presidio, Gemma (think off and on) and Qwen (gate-qwen cache, if present), plus PROV-OPT and PROV-CONS. Metrics as the gate (FA, FD_neg, FD_all, OR, Wilson intervals), with the oracle recomputed per pool (the run asserts that the P0 oracle equals the frozen one).
- Texts not in the gate caches are scored live with the same settings as the records they complement, and their number is reported.

#### E6. Static restriction plus detection

- STATIC+DET is REDETECT and PROP on pool PA: the record-reading agents are restricted to compliant ones in advance and detection handles the rest. It is reported in the same table as E5.

#### E7. Ablation: declared sources without propagation

- SRC-NOPROP: declared sources and the after-declassifier verifier as in SRC, but no propagation (later hops are labelled by detection). It isolates what propagation adds to SRC.

#### Run order and outputs

After night 2: `physionet-philter` (uses the night-1 caches outside the repository), `asq-robust`, `h2-qwen`, `gate-variants` (after `gate-qwen`, so Qwen is included), and `run_overhead.py`. Aggregates only: `physionet_matrix_aggregate.json`, `asq_robust_aggregate.json`, `h2_qwen/`, `gate_variants.json`, `overhead.json`, and the new caches under `results/cache/` that hold no credentialed data. Every number above is reported whatever its direction.

### Erratum 1 to Amendment 1 (25 Dec 2026)

E1 said "the same 1,200-note sample". The rule in Section 2.4 is unchanged and was applied as written: the corpus has fewer than 1,000 tagged notes, so all of them are taken, plus 200 untagged notes, giving 1,166 notes (the count printed by the night-1 run before any LLM verifier had finished). E1 now says "the same sample as Section 2.4"; the code already compared against `sample_keys.json` and needed no change. Written while the night-1 run was in progress; no aggregate existed.

### Amendment 2 (26 Dec 2026): official gold standard, exploratory analyses of night 1, E1 fixed before it runs

**Status when written.** Seen: the night-1 aggregate (`physionet_aggregate.json`, commit `4efce36`) and a labels-only comparison of `id.res` with `id.deid` (`compare_gold.py`; span counts only, no verifier output). Not yet computed: every corrected metric, the old-to-new class table and every Part A analysis below. Not yet run: E1. Also seen before this amendment was committed: the night-2 aggregates (ASQ-PHI and the gate set with Qwen, commit `4577158`); no rule below concerns them. **Timing disclosure:** the rule that a disagreement between the two files leads to reporting both results was stated in the working discussion before the comparison ran; it is committed here after the comparison's span counts were seen.

#### 2.0 What was found

`id.res` is the deid tool's output, not the expert annotation. Against the gold offsets in `id.deid` (open-access deid 1.1 package), 1,720 of 1,779 gold spans are covered by a tag (recall 0.967) and 1,618 of 2,164 tags overlap a gold span (precision 0.748); 546 tags have no gold span and 59 gold spans have no tag. These match the evaluation of the tool on this corpus (Neamatullah et al., BMC Med Inform Decis Mak 2008, 8:32: 1,779 PHI instances, recall 0.967, precision 0.749). False tags concentrate in `DD-DD` (176 of 550, mostly numeric ranges), "Last Name (un)" (65 of 78), the "(Titles)" and "(LF)" labels and "Name (NI)" (38 of 119); Hospital and Wardname tags are sound (241 of 244). Section 2.2 named `id.res` as gold: this is an error in the protocol, found after results, not a deviation from it.

#### 2.1 Correction (unconditional)

From here on the gold standard is `id.deid`. The paper reports the as-specified result (Section 2.2) and the corrected result under the same criterion (Section 2.7) and says which is which; the corrected result is the analysis of record. A pass that appears only under corrected labels is provisional until E1.

#### 2.2 Gold definition (code: `gold_data.py`)

- Offsets: `id.deid` offset + 1 = note-text offset, end exclusive (98.8% of gold spans fall on word boundaries under this convention; no other exceeds 10%).
- Types: `PHI_Type` from `id-phi.phrase` (same package), joined on patient, note, start and end. An `id.deid` span without a type counts as `Other`; their number is reported.
- Survival: the frozen residual rule (Section 2.5) applied to the gold span's text in `id.text`. Tags play no part in survival, so the 318 gold spans that tags cover only partly need no rule. Gold values of one character are excluded and counted.
- Records absent from `id.deid` (nine in the corpus): gold status unknown, not "no PHI"; excluded from every corrected analysis; the number in the sample is reported.
- Sample unchanged: the 1,166 notes of Section 2.4. Disclosed: the 1,268 notes the tool did not tag (six gold spans) were not evaluated.

#### 2.3 Classes and kinds (fixed before any corrected metric)

- **patient:** PTName, PTNameInitial, RelativeProxyName, Date, Phone, Age, Other, and Location not overlapping a Hospital or Wardname tag; any unknown type.
- **clinician:** HCPName. **facility:** Location overlapping a Hospital or Wardname tag (the only use of `id.res`, whose tags in those two categories are sound). **year:** DateYear (year only; not a Safe Harbor identifier).
- Primary analysis: patient. Secondary (all PHI): all four classes; it needs no mapping beyond the gold types and is the more robust of the two.
- Kinds: name (PTName, PTNameInitial, RelativeProxyName, HCPName), date (Date, DateYear), other (the rest). A leak note's kind is "name" if any surviving span is a name, otherwise "date_only", "other_only" or "date_other".

#### 2.4 Procedure (code: `run_correction.py`; no model is called, all responses replayed from the night-1 caches)

1. `check`: gold types, untyped spans, missing records.
2. `classes`: note class under `id.res` against `id.deid`, from Presidio outputs only (blind to verifiers); Presidio residual by gold type.
3. `recompute`: first reproduces the committed as-specified metrics from the caches and stops unless they are identical; then the corrected metrics; then Part A.

#### 2.5 Added metrics (corrected night 1 and E1)

Separation = leak_blocked - (1 - redacted_released). End-to-end leak = released leak notes / (leak + redacted notes). Both per verifier, analysis and threshold, with Wilson intervals. The criterion is unchanged.

#### 2.6 Part A (exploratory; corrected labels only; tau 0.2; both analyses)

- Overlap of the Gemma and Qwen marker-aware decisions on leak notes.
- Leak notes by surviving kind, and each verifier's block rate per kind.
- Block if any flags, for every combination of two to four verifiers.

A verifier or combination that meets the criterion only on a subset or only here does not change the conclusion of record; it can motivate a confirmatory run, not establish a pass. The bound on bare-number spans proposed earlier is dropped: the gold file now decides those spans.

#### 2.7 Part B: E1 fixed before it runs (replaces the corresponding E1 bullets of Amendment 1)

- Gold, classes, kinds and the added metrics as in 2.2 to 2.5; denominators are the notes present in `id.deid`, the same for both de-identifiers; intervals reported.
- LLM verifiers on Philter output receive the text with each run of positions Philter masked (output `*`, input not `*`) replaced by `<REDACTED>`, located from positions, so asterisks typed in the note are untouched. Every LLM verifier gets the same input. Residual difference stated: these markers carry no entity type; Presidio's do. Rule verifiers (Presidio, Philter) score the raw output; Philter on Presidio output uses the marker-aware rule of Amendment 1.
- Residuals are reported by gold type.

#### 2.8 Expectation

Removing the tool's false tags should lower the Presidio residue and raise the verifiers' block rates on leak notes (some "leaks" were numeric ranges the verifiers rightly ignored). No prediction is made about whether any verifier meets the criterion.

