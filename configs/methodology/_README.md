# Methodology rules

Rules describing methodological errors that must **not** happen in an experiment.
They are evaluated by `MethodologyValidator` (`src/validation/methodology/`) in two phases:

- **static** rules: from the config, after the schema validation and before the pipeline is built;
- **runtime** rules: from the actual data, right before selected pipeline stages
  (see [Runtime rules](#runtime-rules)).

The results are written as JSON reports next to the experiment outputs
(`methodology_report.json` for static rules, `methodology_report_runtime.json` for runtime rules).

These files are **not** a Hydra config group: they are loaded directly and are not
overridden per experiment. Strictness is chosen per experiment via `protocol.rigor`
(`exploratory | standard | publication`).

Pipeline compatibility rules `PROT-003` through `PROT-007` check the model and final trainer,
the EEGNet split and mode, the artifact saver and mode, the splitter and mode, and the evaluator and mode.
They block the run at every enabled rigor level. `protocol.rigor: none` skips these rules along with the rest of the catalog.

`PROT-006` does not list split backends. Every split config class declares the partitions it produces in
`partition_layout` (`SplitLayout` in `split_config.py`): `train_validation_test` for the training pipeline,
`folds` for the benchmark pipeline. A new splitter declares its layout there and needs no change of the rules;
a test checks that every member of `SplitConfig` declares one. `PROT-007` works the same way for evaluators: every
evaluation config class declares the input it reads in `evaluated_input` (`EvaluationInput` in
`evaluation_config.py`), and the rule compares it with the input the pipeline of the mode passes.

## Folder layout

| File | Content |
|---|---|
| `README.md` | this guide |
| `rules_<section>_<name>.yaml` | rules of one section of the methodology document, top-level key `rules` |
| `rules_runtime.yaml` | runtime rules evaluated from the actual data during the run |

Before methodology rules are evaluated, `RuleValidator` loads all `rules_*.yaml` files
through the Pydantic schemas in `rule_model.py`. The files are read in alphabetical order
and merged into one catalog; rule ids must be unique across all files. A new section = a
new `rules_*.yaml` file, nothing else has to be registered.

## Rule fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique id; prefix = category: `LEAK`, `SEL`, `GRP`, `PROT`, `STAT`, `ONL`, `MET`, `REP`, `EVAL`, `PRE` (preprocessing and its compatibility with the model), `AUG` (augmentation) |
| `title` | yes | Short name of the violation |
| `description` | no | What is wrong when the rule fires (used as the finding text for `when` rules) |
| `phase` | no | `static` (config, before the run; default) or `runtime` (data, during the run; requires `check`), see [Runtime rules](#runtime-rules) |
| `certainty` | yes | `proven` or `suspected`: how reliable the detection is, see [Certainty](#certainty) |
| `pipeline_modes` | no | Pipeline modes the rule is applied to (= experiment `mode`: `training`, `experiment`, `benchmark`); omitted = all modes. A runtime rule is also evaluated only in pipelines that call its checkpoint |
| `when` | one of `when` / `check` | Declarative condition over the config (static rules only), see [Condition DSL](#condition-dsl-when) |
| `check` | one of `when` / `check` | Name of a registered Python check, see [Python checks](#python-checks-check--params) |
| `params` | no | Values passed to the Python check as `ctx.params`; only allowed with `check` |
| `severity` | no | Action per rigor level, see [Severity](#severity) |
| `impact` | no | Possible impact on the reported results |
| `remediation` | no | How to fix the experiment |

Example:

```yaml
rules:
  - id: LEAK-006
    title: Evaluation includes raw augmented data
    description: "raw_augmentation runs before the split, so test data contain synthetic copies that are counted as extra sessions."
    certainty: proven
    pipeline_modes: [ training, benchmark ]
    when:
      path: raw_augmentation.backend
      ne: none
    impact: The score is partly measured on synthetic data; session counts include copies, not only real recordings.
    remediation: Use raw_augmentation=none and augment after the split (augmentation stage, train part only).
```

## Certainty

Says how sure we are that the experiment is really flawed **when the rule fires**.
It is about the reliability of the detection, **not** about how large the impact is
(a proven violation can have a small impact, a suspected one a large impact).

**Decision question:** *Can an experiment that triggers this rule still be methodologically correct?*

- no → `proven`
- yes / it depends → `suspected`

**`proven`**: the violation is necessarily present whenever the rule fires. It follows from
the config and the known behaviour of the pipeline alone; there is no legitimate situation
in which the rule fires and the experiment is fine (no false positives by design).
Typical: a supervised step fitted before the split, a split that does not match the
declared protocol, a shuffled split without a seed.
Examples: `LEAK-002` (raw augmented copies can land in both train and test), `PROT-001`, `REP-001`.

**`suspected`**: the violation is likely, but whether it really happens (or matters)
depends on facts the validator cannot see from the config:

- the actual data (class balance, number of sessions when ids are `null`),
- a recommended threshold rather than a hard limit,
- a step that can be legitimately justified (e.g. label-free cleaning documented in the experiment record).

Examples: `LEAK-003` (unsupervised ICA on all epochs), `STAT-001` (few subjects),
`MET-001` (accuracy only, which is fine if classes are balanced).

Guidelines:

- When unsure, use `suspected`.
- If a check can only prove some cases, report only the provable ones under a `proven`
  rule (as `enough_groups_for_protocol` does for explicit id lists), or split it into
  a proven and a suspected rule.

## Severity

Action taken when the rule fires, per rigor level: `off | info | warn | error`
(`error` = the experiment is blocked, `off` = the rule is not evaluated).
Levels that are not listed default by `certainty`:

| certainty | exploratory | standard | publication |
|---|---|---|---|
| `proven` | warn | error | error |
| `suspected` | info | warn | error |

Override example: `severity: {exploratory: info, standard: warn, publication: error}`.

Rigor `none` disables the methodology validation, so every rule is `off` there. Any other
action for `none` in `severity` is rejected (the catalog fails to load).

## Condition DSL (`when`)

```yaml
{path: a.b.c, <op>: value}     # ops: eq, ne, in, not_in, exists, gt, ge, lt, le, contains
all: [...]                     # all conditions hold
any: [...]                     # at least one holds
not: {...}                     # negation
```

- Paths point into the validated `ExperimentConfig`; integer segments index lists
  (e.g. `paradigm.window.baseline.1`).
- A missing path never satisfies an operator (except `exists: false`).
- Each leaf has exactly one operator; each composite node exactly one of `all` / `any` / `not`.

```yaml
when:
  all:
    - {path: split.backend, eq: general}
    - {path: split.shuffle, eq: true}
```

## Python checks (`check` + `params`)

Use `check` instead of `when` when the logic is too complex for the condition DSL
(branching, counting, combining several config fields).

1. Write a function `(ctx: CheckContext) -> list[Finding]` in a module of
   `src/validation/methodology/checks/` (`static_checks.py`, `preprocessing_checks.py`,
   `training_run_checks.py`, `runtime_checks.py`, `split_runtime_checks.py`, `augmentation_runtime_checks.py`;
   a new module must be imported in `checks/__init__.py`)
   and register it with `@methodology_check("<name>")`
   (runtime checks: `@methodology_check("<name>", checkpoint=RuntimeCheckpoint.<CHECKPOINT>)`).
2. Reference it from a rule with `check: <name>` and optional `params: {...}`.

Experiment-mode checks in `training_run_checks.py` compare the experiment with `<run>/config.json`,
the config snapshot the artifact saver stores next to the loaded model (`<run>/models/<model file>`);
without that snapshot they report nothing.

The function receives:

- `ctx.config`: the validated `ExperimentConfig`,
- `ctx.params`: the rule's `params` (thresholds, mappings, ...), so they can be tuned in YAML without changing code,
- `ctx.data`: input data of the stage at the check's checkpoint (`None` for static checks).

It returns a list of findings, each with its own `detail` and `location`; an empty list
means the rule is satisfied. When the catalog is loaded, every `check` must be registered
and its phase must match the rule's `phase` (a check registered with a `checkpoint` is a runtime check),
otherwise loading fails.

```yaml
  - id: STAT-001
    title: Too few independent subjects for cross-subject statistics
    certainty: suspected
    check: few_subjects_for_cross_subject
    params:
      min_subjects: 5
```

```python
@methodology_check("few_subjects_for_cross_subject")
def few_subjects_for_cross_subject(ctx: CheckContext) -> list[Finding]:
    min_subjects = int(ctx.params.get("min_subjects", 5))
    ...
    return [Finding(detail="Only 3 subject(s) selected ...", location="source.subject_ids")]
```

## Runtime rules

Runtime rules check what the config cannot show: the data actually loaded and actually split
(e.g. `subject_ids: null`, the behaviour of a MOABB splitter, raw augmented copies).
They live in `rules_runtime.yaml`, have `phase: runtime` and always use a Python `check`
(the `when` DSL works on the config only).

### Checkpoints

A **checkpoint** is a point right before a pipeline stage; its checks receive that stage's input data
as `ctx.data`. The data type is fixed per checkpoint, so the checkpoint belongs to the check (set at
registration in `runtime_checks.py`), not to the YAML rule. A comment next to `check:` in the YAML says
which checkpoint it is.

| Checkpoint | Called right before | `ctx.data` | Pipelines |
|---|---|---|---|
| `before_split` | splitting | `EpochPreprocessedDTO` (all epochs) | training, benchmark |
| `before_augmentation` | augmentation | `DatasetSplitDTO` (train / validation / test, or folds) | training, benchmark |
| `after_augmentation` | dataset export and training | `AugmentationOutcome` (the split before and after augmentation) | training, benchmark |
| `before_evaluation` | evaluation | `TrainingEvaluationInputDTO`, `CrossValidationEvaluationInputDTO` or `ExperimentEvaluationInputDTO` | training, benchmark, experiment |

Checkpoints are listed in `RuntimeCheckpoint` (`rule_model.py`). A new checkpoint = a new enum value,
one `methodology_guard.check(...)` line in each pipeline that runs the stage, and a row in this table.
Add a checkpoint only together with a rule that needs it.

`after_augmentation` is the only checkpoint that does not receive the input of the next stage alone: its rules must
compare the data before and after augmentation, so `AugmentationOutcome` (`augmentation_outcome.py`) carries both.

### How it runs

```text
main.py
  static rules  -> methodology_report.json   (blocked -> run does not start)
  RuntimeMethodologyGuard(validator, config) -> passed to the pipeline
pipeline.run()
  ... epoch preprocessing
  guard.check(BEFORE_SPLIT, epochs)          -> split
  guard.check(BEFORE_AUGMENTATION, split)    -> augmentation
  guard.check(AFTER_AUGMENTATION, outcome)   -> export, training
  guard.check(BEFORE_EVALUATION, eval_input) -> evaluation
```

At each checkpoint `RuntimeMethodologyGuard.check` (`runtime_methodology_guard.py`):

1. evaluates only the runtime rules of that checkpoint (`MethodologyValidator.validate_runtime`),
   with the same `pipeline_modes`, rigor and severity handling as static rules;
2. adds the results to one runtime report of the run and saves it to `methodology_report_runtime.json`
   (each violation records its `checkpoint`; `checkpoints` lists the checkpoints reached);
3. raises `MethodologyViolationError` if a violation has the action `error`; `main.py` logs it and the run
   stops before the next stage. The report saved in step 2 contains all findings up to that point.

At rigor `none` the guard is disabled: nothing is evaluated and no runtime report is written.

### Provenance

Runtime checks can use the provenance kept on every `RecordingDTO`: `dataset_name`, `subject_id`,
`session_id`, `run_id`, and the epoch labels (`metadata["labels"]` after the split, otherwise
MNE epoch events). Ids are compared as text. Raw augmented copies (session id
`<session>_<copy>raw_augmented`) count as their original session.
There is **no trial id per epoch**, so trial-level rules (windows of one trial in train and test)
are not possible yet.

### Current runtime rules

| Rule | Checkpoint | Check | What it finds |
|---|---|---|---|
| `PROT-102` | `before_split` | `enough_groups_in_data` | fewer subjects (cross-subject) or fewer sessions of a subject (cross-session) in the loaded data than the protocol needs |
| `PROT-101` | `before_augmentation` | `groups_disjoint_for_protocol` | a subject (cross-subject), subject+session (cross-session) or dataset (cross-dataset) in both training data (train + validation) and test data, per split or per fold; within-session / within-subject are not checked |
| `PROT-103` | `before_augmentation` | `split_has_required_partitions` | a partition the run uses has no epochs: train, test with a positive ratio, validation with a positive ratio for EEGNet (general split); train or test data of a fold |
| `PROT-104` | `before_augmentation` | `split_ratios_match_config` | actual train / validation / test fractions of the general split differ from the configured ratios by more than `max_ratio_deviation` (default 0.02, the limit itself is allowed) |
| `SEL-102` | `before_augmentation` | `eegnet_validation_missing_training_classes` | EEGNet validation data have no examples of a class present in train |
| `AUG-103` | `before_augmentation` | `augmentation_noise_matches_signal_amplitude` | Gaussian noise std is above `max_noise_to_signal` (0.5) or below `min_noise_to_signal` (0.001) times the std of the train signal (per fold in a benchmark) |
| `AUG-101` | `after_augmentation` | `augmentation_preserves_evaluation_data` | augmentation changed, added or removed validation / test data (fold test data): number of recordings or epochs, labels or signal values |
| `AUG-102` | `after_augmentation` | `augmentation_preserves_training_class_counts` | training class counts after augmentation are not the counts before it multiplied by one common factor, or labels were lost |
| `SEL-101` | `before_augmentation` | `eegnet_validation_class_imbalance` | one class accounts for at least 80% of validation windows by default when EEGNet selects a checkpoint across epochs |
| `EVAL-102` | `before_augmentation` | `eegnet_test_missing_training_classes` | an EEGNet test partition with multiple classes omits classes represented in train |
| `EVAL-101` | `before_evaluation` | `single_class_test_data` | test data (or a fold's test data) with only one class; unlabelled experiment data are skipped |

`SEL-101` reports class counts and the majority-class accuracy baseline. Set the threshold with
`params.min_majority_fraction` in `rules_runtime.yaml`. `EVAL-102` lists untested training class IDs.
Both rules report findings at `info` for exploratory runs and `warn` for standard and publication runs.

`PROT-104` uses the same severities. With small data the rounding of the general splitter alone can exceed the limit
(24 epochs at 70/10/20 give 18/2/4 = 75/8.3/16.7 %). `PROT-103` and `PROT-104` skip partitions whose recordings have
neither labels nor a NumPy / MNE signal, because their number of epochs is unknown. `AUG-102` derives the copy factor
from the data, so it does not depend on the augmentation backend; training data without integer labels before
augmentation are not checked. The thresholds of `PROT-104` and `AUG-103` are initial values, not validated limits.

### Writing a runtime check

```python
@methodology_check("groups_disjoint_for_protocol", checkpoint=RuntimeCheckpoint.BEFORE_AUGMENTATION)
def groups_disjoint_for_protocol(ctx: CheckContext) -> list[Finding]:
    split = require_checkpoint_data(ctx, DatasetSplitDTO)   # TypeError on unexpected data
    ...
    return [Finding(detail="...", location="fold 2.test")]
```

`location` names the data, not a config path (`split.test`, `fold 2.test`, `data.subject_id`).

## Adding a rule (checklist)

1. Pick the `rules_*.yaml` file of the matching section (or create a new one).
2. Choose a unique `id` with the category prefix.
3. Decide `certainty` using the decision question above.
4. Use `when` if a config condition is enough, otherwise write a Python check. A rule that needs the
   actual data is a runtime rule (`phase: runtime`, check with a checkpoint, file `rules_runtime.yaml`).
5. Restrict `pipeline_modes` if the rule makes sense only for some modes.
6. Override `severity` only if the defaults do not fit.
7. Fill in `description`, `impact` and `remediation` so the report is actionable.
8. Run `pytest tests/unit/validation/methodology`; the catalog is loaded and checked there.
