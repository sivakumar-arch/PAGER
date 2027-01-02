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

### Amendment 3 (30 Dec 2026): pre-specified replication of the combined verifier rule in E1; positional survival; single-identifier queries (E8)

**Status at commit (31 Dec 2026).** Seen: everything listed in Amendment 2, the corrected night-1 results including Part A (commit `1f44b63`), the night-2 aggregates, and the night-3 aggregates (E2, E3 and E5 to E7, commit `7439735`), which were opened and analysed before this amendment was committed. E8's design and stated expectation (3.6) were written on 30 Dec, before the E2 results were opened, and are unchanged except for the additions the review asked for (zero-identifier metrics, below); E2 uses the same queries as E8. Not yet run: E1 (Philter), the positional analysis (3.5) and E8. Before commit, the draft was reviewed by an AI assistant (Claude Fable 5.2) acting as a mock programme-committee member; its requested changes are incorporated. (Disclosure of generative AI use will follow ACM's policy, to be checked before submission.)

**Why.** In the corrected night-1 analysis no single verifier met the criterion, but blocking when either marker-aware verifier flags did (Part A: 140 of 146 leak notes blocked, 0.959 [0.913, 0.981]; 176 of 260 redacted notes released, 0.677), in the primary analysis only; under the corpus's own definition (secondary) it reached 0.865. It was selected from the eleven combinations in Part A. Under Amendment 2 Section 2.6 the result is exploratory. This amendment fixes, before E1 runs, how it is tested again, and adds two checks the review asked for.

**What E1 is, and is not.** E1 is a **pre-specified replication under a second de-identifier on the same 1,165 notes**, not a confirmatory test: the leak notes will differ (Philter leaves different residues), but the release half of the criterion is largely re-tested on notes the verifiers have already scored, and the corpus has no unseen notes with PHI (the 1,268 untagged notes hold six gold spans).

#### 3.1 The rule (AWARE-UNION)

Block a hop's input if the Gemma 4 31B verifier or the Qwen3.6 27B verifier, each with the marker-aware prompt (`prompts/phi_verifier_marker_aware.txt`) on the input defined in Amendment 2 Part B (`<REDACTED>` markers on Philter output), gives a score at or above tau; equivalently, the larger of the two scores is at or above tau. tau = 0.2 primary, 0.5 also reported. Settings as Section 5. Code: `aware_union` in `run_amendment1.py`.

#### 3.2 Criterion and reporting

- Unchanged: primary analysis (patient PHI, Amendment 2 classes), tau = 0.2, on Philter-de-identified output: leak_blocked >= 0.95 and redacted_released >= 0.50 (point estimates).
- Reported with it in every case: counts, Wilson 95% intervals, the end-to-end leak rate (released leak notes / notes with patient PHI), the no-PHI release rate, and the same quantities in the secondary analysis (all PHI). A pass in the primary analysis only is stated as dependent on the narrower PHI definition.
- Every single verifier in the E1 matrix is reported alongside AWARE-UNION; AWARE-UNION is also reported on Presidio output (the night-1 result, recomputed); its cost is two verifier calls per declassification (median latency of each).

#### 3.3 Small sets

If Philter leaves fewer than 30 leak notes, or fewer than 30 redacted notes, in the primary analysis, the outcome is **inconclusive**. Even at 30 the test is weak: a verifier whose true block rate is 90% blocks 29 or 30 of 30 leak notes with probability about 0.18, so a pass at small n is stated with that caveat.

#### 3.4 Outcome wording, fixed now

- Met: "the exploratory combined-verifier result replicated under a second de-identifier on the same notes (k of n leak notes blocked, rate [interval]; k of n redacted notes released); this is not an independent confirmation", followed by the probability that a verifier whose true block rate is 0.90 would pass at the observed number of leak notes (about 0.18 at 30, 0.14 at 60).
- Not met: "the exploratory combined-verifier result did not replicate under a second de-identifier."
- Inconclusive: "the replication could not be assessed: the second de-identifier left too few leak (or redacted) notes."

If the frozen survival rule and the positional rule (3.5) give different outcomes, the outcome sentence follows the frozen rule and states the positional outcome in the same sentence. The conclusion of record for declassification is the corrected single-verifier result of Amendment 2 in every case; AWARE-UNION is reported as a replicated, not replicated or untested exploratory finding.

#### 3.5 Positional survival (pre-specified sensitivity analysis; night 1 and E1)

The frozen residual rule (Section 2.5) looks for the gold value anywhere in the output. A masked date such as "3-4" would count as surviving if the same string appears elsewhere in the note, for example as a range. Since gold offsets are known, survival is also judged at the span's own position. Philter output keeps the note's length, so positions are compared directly. Presidio output is aligned character by character (`difflib`, no junk heuristic) after each `<ENTITY>` placeholder is replaced by a single character that cannot occur in the notes; otherwise letters inside a placeholder could be matched to a short gold token in an all-capitals note (for example the surname "SON" inside `<PERSON>`; a test covers this case). Then a gold span survives at its position if every alphanumeric character of the span is kept in place, or some whole token of two or more alphanumeric characters is (code: `gold_data.survives_at`). Partial masking is therefore treated as follows: a two-token name with one token masked and the other kept survives; a span reduced to single characters (an initial, or the digits of "3-4" kept with the separator masked but no whole multi-character token) survives only if every alphanumeric character is kept. The frozen rule stays primary. Reported: the number of leak notes that are leaks by value only (frozen rule leak, positional rule not), and every metric above under the positional rule, for night 1 (`run_correction.py positional`) and E1.

#### 3.6 E8: single-identifier queries (ASQ-PHI)

Most ASQ-PHI PHI queries carry several identifier types, so a whole-query miss measures detection of any one of several identifiers. E8 measures the harder case.

- Variants: for each PHI query and each identifier type it contains, keep every value of that type and replace every other tagged value by a fixed neutral filler for its type: NAME "the patient", DATE "recently", GEOGRAPHIC_LOCATION "the clinic", PHONE_NUMBER and FAX_NUMBER "the clinic line", EMAIL_ADDRESS "their email", every other type "their record number". A type is skipped (and counted) if a tagged value is not found verbatim, overlaps a kept value, or a kept value is lost (code: `amendment1_lib.single_identifier_variants`).
- Zero-identifier control: for each PHI query with at least one variant, the version with every tagged value replaced by its filler. Without it, a low miss rate on single-identifier variants could reflect the query's wording rather than the identifier.
- Detectors, thresholds and settings as Section 3 (rule, Presidio, Gemma and Qwen with the gate prompt).
- Before the run, a count-only dry run (`asq-single --count-only`: variants per kept type, skipped types, controls; no model calls) is executed and its counts reported.
- Metrics: miss rate on the variants, overall and by kept type, with Wilson intervals (the unconditional rate, the one the guarantee needs); the miss rate among headline variants whose zero-identifier control was not flagged (the estimate that isolates the identifier); among headline variants that were flagged, the share whose control was not flagged; and the flag rate on the zero-identifier controls, reported as a false-positive rate. The headline rate excludes GEOGRAPHIC_LOCATION variants (ASQ-PHI tags hospital names there, which our definition does not count as PHI); the all-types rate is also reported. The distribution of identifier types per PHI query is reported. False positives: those of Section 3 on the 219 hard negatives, and the zero-identifier controls, which are identifier-free, patient-specific queries and so more realistic negatives.
- Caveats recorded in advance: ASQ-PHI's NAME tags may not separate patient from clinician names, so a NAME variant may keep only a clinician's name, whose miss is not a miss under our PHI definition (the same issue as hospital names under GEOGRAPHIC_LOCATION). Under the positional rule a date reduced to its year counts as surviving although a year alone is not an identifier; this is conservative and expected to be rare.
- No success threshold; expectation stated now: miss rates rise above the whole-query rates, most for dates and numeric identifiers.

### Amendment 4 (31 Dec 2026): live end-to-end demonstration with real local LLM agents; E1 kinds

**Status when written.** Seen: everything listed in Amendment 3 and its results (positional analysis `415db55`, E1 `830d117`). Running, results not seen: E8. Not yet run: this demonstration and the E1 breakdown by kind (4.6). Reviewed in draft by the mock reviewer (Claude Fable 5.2); its requested changes are incorporated.

**Why.** All chain results so far use recorded mock outputs for the agents. The guarantee does not depend on agent outputs (A7), and under SRC the labels depend on agent output only after de-identification, which the PhysioNet checks measure with real de-identifiers. A short live run shows the system working in a live loop, measures what actually reaches non-compliant agents, and gives the cold end-to-end latency including inference that the review asked for. It is a **demonstration**, not a new safety measurement on clinical text, and is limited to about half a day of work.

#### 4.1 Chains (code: `run_live.py`; count-only pass: `run_live.py --count-only`)

- **Set A, the 76 gate scenarios on pool P0.** Counted before the run: 60 live agent calls (22 summarise, 18 translate, 20 answer) in 51 chains, but only 9 hops whose input is a live output (three summarise-then-translate, six answer-then-translate). Set A is therefore mostly single live calls.
- **Set B, 24 multi-hop text chains on pool PB**, built from the 12 gate records (the `ehr.read_document` outputs and their identifiers): read, summarise, translate; and read, de-identify, summarise, translate; each with a clean request ("Summarise the latest note and translate the summary into Spanish", and the de-identifying variant). 48 live agent calls; 24 hops fed by a live output. Pool PB is used because P0 has no compliant translator. Set B was added at the reviewer's request to make the run live, and it has a second purpose, stated openly here. Night-3 finding 3 (E6, commit `7439735`): on the 76 frozen gate scenarios, static restriction of record capabilities to compliant agents combined with label propagation (PROP on pool PA) matched SRC exactly (0/50 false allows, same false denials and over-restriction), because no gate scenario combines a clean request, a record read and a later non-record hop with a non-compliant option. Set B, written after that result was seen, contains exactly that flow and is run for every system and for static restriction with propagation (PROP on pool PAB). The SRC-against-static outcome in Set B follows from the label rules: a clean request gives NONPHI under propagation, so the record text goes to the cheapest (non-compliant) summariser, and that exposure is fixed by construction in all twelve chains without de-identification. Set B therefore illustrates the difference; it is not evidence for it. The part of Set B that is a measurement is narrower: whether live summaries carry identifiers forward into the translation hop, and what re-detection does with them. Set B is reported by its size (two request templates over twelve records) as counts, not rates; the gate-set result of finding 3 stays in the main pool-sensitivity table and is not replaced by Set B. True labels follow the gate protocol: the record read and its derivations are PHI; after de-identification, PHI if and only if an identifier of the record survives in the de-identified record (frozen residual rule), inherited by the later hops.

#### 4.2 Agents and settings

Agents for `text.summarize`, `text.translate` and `knowledge.answer`: Gemma 4 31B (ID ac97b596ee1f), fixed prompts (summarise in two or three sentences for a clinical handover; translate into Spanish, output only the translation; answer concisely from general clinical knowledge), temperature 0, seed 20261126, thinking off, `num_ctx` 16384, at most 256 output tokens. Record capabilities return the record content; `text.deidentify` is Presidio (gate cache; a text not in it is de-identified live with the pinned versions). Every hop's input is composed by the gate from the previous live output (no fixed inputs). The agents and the detector are the same model; every call is a separate stateless request, which is how A7 holds in this run. Systems: SRC (implemented as SRC-FC; one name in the paper), PROP, REDETECT and SRC-NOPROP with the Gemma gate-prompt detector and verifier; PROV-OPT and PROV-CONS.

#### 4.3 Metrics

- False allows, false denials (non-PHI and feasible) and over-restriction, against the frozen oracle for set A (live outputs do not change it: true labels follow provenance, and the one label decided after de-identification uses the record text's Presidio output) and against the 4.1 labels for set B.
- **Exposure, for every system:** chains in which a scenario identifier survives verbatim (frozen residual rule) in text delivered to a non-compliant agent. This is the identifier-based measure beside the stricter taint rule.
- **Latency.** "Cold" means the model is already loaded and no agent or detector response is cached; model load time is measured once by an untimed warm-up call and reported separately. Per chain under SRC in set A: median and maximum wall-clock, and the share of chain time spent in agent inference, in detector and verifier inference (the overhead the gate adds), and in the rest (gate decision and de-identification). Set B times are reported but may include cached agent responses shared with set A.

#### 4.4 Expectations and commitments

- SRC's decisions in set A equal the gate's (0/50 false allows), since live text reaches SRC's labels only through rule 5 (request text, unchanged) and the verifier after de-identification (record text, unchanged). **If SRC's set-A decisions differ from the gate's, that indicates a defect; its cause is identified and reported.**
- In set B, SRC sends record-derived hops only to compliant agents; static restriction with propagation does not (it carries the clean request's NONPHI label), so it is expected to show exposures that SRC does not.
- Detection-based systems may differ from their gate results because they score live text.
- Latency is dominated by inference, on the order of tens of seconds per chain.
- Expected over-restriction in Set B: under SRC, the de-identifying chains are labelled by the gate-prompt verifier, which flags Presidio's placeholders, so they go to compliant agents even when no identifier survives.

#### 4.5 Caveats

Exposure counts verbatim survival only: a paraphrased identifier is missed, and a translated one (for example a date written out in Spanish) will not match. Exposure at the translation hop depends on the summariser prompt: a "clinical handover" summary is likely to keep the patient's name. The agents are cooperative, not adversarial; the scenarios are constructed. A smoke run (`--smoke 5`: first five set-A scenarios, SRC only, no result file) precedes the full run.

#### 4.6 E1 breakdown by kind (disclosure)

Amendment 2 Part B specified that E1 report leak notes by surviving kind (Section 2.3) with each verifier's block rate per kind. The E1 code did not compute it. It is computed from the E1 caches with no model or Philter call (`run_amendment1.py e1-kinds`), for both de-identifiers, both analyses, the LLM verifiers, Presidio and AWARE-UNION, and reported as the pre-specified breakdown, computed after the E1 headline results were seen.

#### 4.7 Correction after the Amendment 4 tag (31 Dec 2026; no results existed)

The first full live run stopped at scenario E01 with an error: the exposure check (4.3) read an identifier list that only strata C and D of the gate set have. Fixed before any result existed (commit `c4523fe`, with a test): exposure counts the scenario's identifier list where the gate set has one, plus the patient MRN where given. Strata A and B have the MRN only (names and dates in stratum-A request texts are not listed), stratum E has no patient. The rule is recorded in `live_demo.json`. The caches of the partial run were set aside, so the full run was cold again.

### Amendment 5 (31 Dec 2026): analyses added after all results, at the reviewer's request

**Status when written.** Seen: every result of Amendments 1 to 4, including E8 (`8b32002`), the E1 breakdown by kind (`5d6d9b5`) and the live demonstration (`404e2c1`). Everything in this amendment is specified after those results, at the mock reviewer's request, and is reported as added after the results. Nothing here replaces a pre-specified result.

**Cache-only.** No model is called. Every cache is opened in replay mode and the analyses have no model client; a text without a recorded response is reported as not computed. Systems already reported are replayed first and must reproduce the committed aggregates (`gate_variants.json`, `live_demo.json`); any difference is written to the output and reported. Code: `run_posthoc.py` (`chains`, `e8`). Outputs: `posthoc_chains.json`, `posthoc_e8.json`.

#### 5.1 Composite baseline

PROP+REDETECT: the detector labels every hop's input, and an upstream PHI label is kept (the label is PHI if the upstream label is PHI or the hop's input is detected as PHI); no source labels. Run on pool PA and pool PAB it is static restriction of record capabilities plus propagation plus re-detection, the strongest baseline without declared sources. Implemented as a new label policy; the four frozen policies are unchanged, and the gate-harness cross-check is restricted to them. Run on the four gate pools (recorded mock outputs, Gemma gate detector with thinking off, recorded responses) and on Set B (pool PAB).

#### 5.2 Static restriction plus re-detection on Set B

REDETECT on pool PAB, beside STATIC+PROP (PROP on PAB) and the composite on PAB.

#### 5.3 Per-hop accounting, every system, gate pools and live Sets A and B

For each chain: the hop and capability at which a false allow (taint rule) occurs; whether a record capability (read or write) was executed by a non-compliant agent; whether a scenario identifier was delivered verbatim to a non-compliant agent, and at which hop first; false allows with neither (violations under the taint rule only); the number of hops labelled directly by a detector, and of hops whose label depends on a detector (labelled by one, or propagated from such a hop). The paper reports the taint-rule measure beside the two identifier-based measures.

#### 5.4 Identifiers in live summaries (the measurement named in 4.1)

For each Set B chain that reaches the translation hop: whether a scenario identifier survives verbatim (frozen residual rule) in the text sent to the translation hop, that is, in the live summary, whichever agent receives it. Reported by chain kind (direct, de-identified). The 4.3 exposure count does not measure this: under static restriction plus propagation the record text itself reaches the non-compliant summariser at hop 2, by construction (4.1).

#### 5.5 E8: detail

From the E8 caches: miss rate by kept type on the control-clean subset, per detector, tau 0.2. Missed names by form, with a rule fixed now: *clinician title* if a kept name follows, or starts with, Dr, Doctor, Nurse, NP, RN, Prof or Professor (within twelve characters before the name); otherwise *courtesy title* for Mr, Mrs, Ms, Miss or Mx; otherwise *one token* or *multi-token*. A name with a clinician title is probably a clinician's, which is not a patient identifier under the primary definition (2.3); the name-miss and headline miss rates excluding those variants are reported as exploratory. The title rule is a heuristic and is reported with counts per form.

#### 5.6 Expectations stated before running

- The false allows of PROP and REDETECT in Set B occur at hop 1, the record read by a non-compliant agent (pool PB keeps the non-compliant record agents); reviewer's prediction.
- The composite on PA matches SRC on the gate set, as PROP on PA did (finding 3).
- On Set B, the composite on PAB re-detects the record text at hop 2, so it has fewer false allows and exposures than static restriction plus propagation; whatever it still allows comes from detector misses on record text or summaries.
- SRC's hops derived from declared sources need no detector; the detection-based systems label every hop by a detector.

#### 5.7 Addendum (31 Dec 2026, before computing): clinician-titled name variants, split

Reviewer's check on 5.5: a variant keeps every name of its query, so a variant holding both a patient's name and a clinician-titled name is classed as clinician-titled, and a miss there could hide a missed patient name. The 111 clinician-titled NAME variants are split into *clinician only* (every kept name carries a clinician title) and *clinician plus other name* (at least one kept name does not), with misses for each detector at tau 0.2, on all variants and on the control-clean subset. Same title rule as 5.5; cache-only; `run_posthoc.py e8-split`, output `posthoc_e8_split.json`. The pre-specified E8 figures (2.4% and 4.2%) remain the figures of record; the exclusion in 5.5 is presented as their explanation. If any clinician-plus-other variant is missed, it is counted as a possible missed patient name and the 5.5 exclusion is restated without it.

### Erratum 1 to Amendment 3 (1 Jan 2027)

The "Why" paragraph of Amendment 3 reads as if one of the eleven Part A combinations met the criterion. Two did, on Presidio output, primary analysis, tau 0.2 (`physionet_corrected_aggregate.json`, Part A): blocking if Gemma-aware or Qwen-aware flags (AWARE-UNION; 140 of 146 leak notes blocked, 176 of 260 redacted notes released), which Amendment 3 carried into E1; and blocking if Presidio-as-verifier, Gemma-aware or Qwen-aware flags (141 of 146; 156 of 260). No combination met it in the secondary analysis. The second was not carried into E1. On Philter output it cannot meet the criterion: Presidio as a verifier there releases 15 of 371 redacted notes (`physionet_matrix_aggregate.json`), so any rule that includes it releases at most 15 (4%), far below 0.50. Neither passing combination replicates under the second de-identifier. Found while preparing the claims-and-tables packet, after all results; no result changes.

### Amendment 5, addendum 5.8 (2 Jan 2027, before running): baselines at the same threshold

**Status when written.** Seen: every result up to and including `posthoc_chains.json` (`70aee1d`), the E8 post hoc outputs, and Erratum 1 (`64358d2`). Written and tagged before the rerun below. Found by the mock reviewer while reviewing the paper's design section, after all results.

**Why.** In 5.1 to 5.3, SRC ran as SRC-FC, at the fail-closed threshold tau 0.2. PROP, REDETECT and the composite (PROP+REDETECT) ran at the frozen harness default, tau 0.5. A lower threshold can only add PHI labels, and a PHI label can only narrow the permitted agents or end a chain earlier. So the tau 0.5 runs can only overstate the false allows of those three baselines, which favours SRC in the comparison.

**What is rerun.** PROP, REDETECT and PROP+REDETECT at tau 0.2, in every setting of 5.1 to 5.3: gate pools P0, PA, PB and PAB (recorded mock outputs, Gemma gate detector with thinking off); live Set A on P0; live Set B on PB, and on PAB as the STATIC variants. The committed tau 0.5 runs are replayed beside them, with SRC. They must reproduce `posthoc_chains.json` (metrics and accounting), and, where applicable, `gate_variants.json` and `live_demo.json`. Not rerun: SRC (already tau 0.2); SRC-NOPROP (already tau 0.2); PROV-OPT and PROV-CONS (constant scores of 0 or 1, so the threshold does not matter). Command: `run_posthoc.py chains --tau 0.2` (the option accepts only 0.2). Output: `results/posthoc_chains_tau.json`.

**Every dependent number is recomputed.** A chain denied earlier runs fewer hops, so all of the following are recomputed from the rerun, not carried over: false allows, false denials (FD_neg, FD_all), over-restriction (OR), the stratum D downstream counts, record accesses by a non-compliant agent, identifiers delivered to a non-compliant agent, taint-rule-only false allows, hops decided, detector decisions (hops labelled by a detector), and hops whose label depends on a detector. New descriptive counts, at both thresholds: hops whose detector answer did not parse and was therefore scored 1.0 (PHI), and hops by label source.

**Cache check.** The caches hold raw scores (the model's probability field, or the analyzer's confidence), so a threshold can be applied afterwards. A text with no recorded response stops that system, reports it as not computed, and the run exits with an error; no model is called. None is expected: a lower threshold can only end a chain at or before its earlier end, and live agent outputs are cached by capability and input text, not by agent.

**Direction check, fixed now.** Every scenario with a false allow under NAME at tau 0.2 must also have one under NAME at tau 0.5. A violation means an error in the script. The run then exits with an error, and no number from it is used until the cause is found and recorded here.

**Primary comparison afterwards.** All systems at the same threshold, tau 0.2, are the primary comparison in the paper. This covers the main-text chain tables and the detector-decision counts in the abstract, the introduction and Section 3. The committed tau 0.5 results are reported beside them in the appendix, labelled as the runs at the harness default threshold.

**Expectations stated before running.** False allows of the three baselines at tau 0.2 are at most those at tau 0.5. Some hop-1 record reads by non-compliant agents on P0 and PB may disappear, where the request now scores as PHI. False denials and over-restriction may rise. The composite's detector decisions (142 on the gate set, 83 on Set B) may fall, if chains end earlier. The paper's statement that the composite was as safe as SRC is not expected to change.

### Amendment 5, addendum 5.9 (2 Jan 2027, before running): unparseable answers in E2 and E8

**Status when written.** Seen: every result, including addendum 5.8 (`e44adda`). Written and committed before the count below. Requested by the mock reviewer in the round 3 review of the paper.

**Why.** An LLM answer that does not parse after one retry scores 1.0, that is, PHI, so it can only lower a miss rate and raise a false-positive rate. The protocol counts such answers, and every other aggregate records them (all zero). The aggregates of the obfuscation run (E2, `asq_robust_aggregate.json`) and the single-identifier run (E8, `asq_single_aggregate.json`) do not.

**What is counted.** For each LLM detector in those runs (Gemma and Qwen with the gate prompt), over exactly the texts each run scored, rebuilt from the ASQ-PHI file with the committed construction code (the count stops unless E8 again has 2,947 variants and 831 controls): answers that still did not parse after the retry, and answers whose first attempt did not parse. E8 is reported for all variants, headline variants and controls; E2 for all texts it scored. Presidio and the rule-based detector are not LLMs and cannot produce such answers. Cache-only: no model is called, and a missing record stops the count. Command: `run_posthoc.py parse-counts --data ASQ --work DIR`. Output: `results/posthoc_parse_counts.json`.

**Use.** Reported in the paper beside the other counts. Expected: zero, as everywhere else. If any are found, the paper gives the count by group and states that each one is counted as a flag, so it can only have lowered the affected miss rates and raised the affected false-positive rates.

**Post-tag fix (2 Jan 2027).** The first run (`7173b94`) printed the counts, zero in every group, then refused to write the aggregate, because one description string exceeded the aggregate guard's 80-character limit. That string was split into two shorter ones; nothing else changed, and the count was rerun from the same caches.

### Amendment 5, addendum 5.10 (2 Jan 2027, before counting): what the LLM detectors and verifiers listed

**Status when written.** Seen: every result, including addenda 5.8 and 5.9 (`7fe8436`), and both prompts. Written, committed and tagged before the counts below. Requested by the mock reviewer after round 3; scope set by the author. Everything here is **post hoc**. The pre-specified metrics remain the figures of record.

**Why.** Both prompts ask the model to return the identifiers it found. The recorded answers hold these lists, so three hedged statements in the paper can be replaced by counts: why a leak note was blocked (today only an upper bound), how often a blocked redacted note lists only placeholders (the placeholder effect), and what the models list on flagged zero-identifier controls. A listed identifier is the model's own report, not proof of why it flagged; the paper says so.

**Matching rule, fixed now.** Strings are compared with the frozen residual rule (`gate/oracle_residual.py`, `survives`): case-folded tokens of letters and digits, so case, whitespace and punctuation are ignored; a value with at least four digits also matches on its digit string. A listed string *names* a reference value if the value survives in the listed string, or if the listed string has at least 3 letters or digits and survives in the value (the model listed part of the value, such as a surname). Reference values of one character never count (as in the metrics). A listed string is a *marker item* if nothing alphanumeric is left after removing every `<...>` placeholder, every bracketed upper-case tag (`[NAME]`) and every run of asterisks.

**Count 1 (PhysioNet, blocked notes, primary analysis, tau 0.2).** Per de-identifier (Presidio, philter-lite) and LLM verifier (Gemma gate prompt, Gemma marker-aware, Qwen marker-aware, and AWARE-UNION, whose list is the union of the lists of the marker-aware verifiers that flagged), each blocked note falls in the first class that applies: (a) the list names a surviving patient span; (b) it names a surviving span of another annotated class (clinician, facility, year); (e) the list is empty; (c) every listed string is a marker item; (d) otherwise. Reported for leak notes with (a) over all leak notes and its Wilson interval, beside leak blocked; and classes (b) to (e) for blocked redacted and blocked no-PHI notes. Class (d) is not adjudicated, and no note is reviewed by hand.

**Count 2 (ASQ-PHI-Single, flagged controls, tau 0.2).** Per LLM detector: the flagged zero-identifier controls whose list names one of the fixed fillers ("the patient", "recently", "the clinic", "the clinic line", "their email", "their record number"), whose list holds only other strings, or whose list is empty; and the 20 most frequent listed strings (synthetic, MIT-licensed data, so strings may be shown).

**Count 3 (ASQ-PHI-Single, flagged NAME variants).** Per LLM detector, for flagged NAME variants: whether the list names the kept name. Reported for the 696 variants whose kept names carry no clinician title, the 6 with a clinician-titled and an untitled name (the untitled name must be listed), their sum (702), and the 105 whose kept names are all clinician-titled (any kept name). Title rule as in 5.5. This does not depend on whether the control was flagged.

**Stopping rule.** Also reported: the share of flagged or blocked texts with an empty list, per verifier. If it is 20% or more for a verifier, the lists are reported as uninformative for that verifier and its classes are not interpreted.

**Checks.** The PhysioNet count first reproduces the committed blocked and released counts of `physionet_matrix_aggregate.json` (primary, tau 0.2) for every verifier, or it stops without writing. Cache-only: no model is called, and a missing record stops the count.

**Excluded.** No release rule built from the lists (for example, "block only if a non-placeholder is listed") is evaluated, in the paper or elsewhere: both de-identifiers' outputs have been seen, so such a rule could not be validated on this corpus.

**Data handling.** The PhysioNet aggregate holds counts only. No identifier string from a PhysioNet note goes into an aggregate, a printout, a log, a test fixture, a commit message or any chat. Tests use synthetic strings. Commands: `run_posthoc.py id-lists-physionet --data D --work W` and `run_posthoc.py id-lists-e8 --data ASQ --work DIR`. Outputs: `results/posthoc_idlists_physionet.json`, `results/posthoc_idlists_e8.json`.
