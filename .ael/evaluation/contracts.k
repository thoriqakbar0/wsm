import ael
import ael.impl
import ael.ref

_trials = ref.component("trials")
_grading = ref.component("grading")
_benchmark = ref.component("benchmark")
_trial_tests = "packages/python/tests/test_trial.py"
_campaign_tests = "packages/python/tests/test_benchmark.py"
_undo_test = "test_worse_edit_persists_explicit_undo_restores_and_next_trial_starts_fresh"

ael.Requirement("inspect_trial") {
    title = "Inspect trial history"
    statement = "A returning agent can reconstruct completed actions and the active checkpoint."
}

ael.Requirement("repeat_grade") {
    title = "Reproduce independent grades"
    statement = "Evaluators can regrade a frozen candidate without running the editing program again."
}

ael.Decision("trusted_grader") {
    title = "Separate editing from grading"
    statement = "The grader loads candidate tensors into the original model with its trusted tokenizer."
    rationale = "An editor can spoof scores or install hooks on the live model."
    governs = [_grading, _benchmark.operation("regrade")]
    motivated_by = [ref.requirement("repeat_grade")]
}

ael.Invariant("private_grades") {
    title = "Keep grades private"
    statement = "The controller excludes private grades from public events and agent observations."
    category = "security"
    scope = [_trials]
}
impl.Bind(ref.invariant("private_grades")) {
    verified_by = [
        impl.symbol(
            "TrialRecordTests::test_private_grade_is_not_in_agent_history_and_freeze_blocks_actions",
            file=_trial_tests
        )
    ]
    unverified = [
        impl.Gap {
            reason = "A journal test cannot catch a worker mount exposing controller files."
        }
    ]
}

ael.State(_trials, "public_journal") {
    title = "Public trial journal"
    statement = "One controller records intents and outcomes in events.jsonl to reconstruct trial state."
    form = "log"
    persistence = "disk"
    concurrency = "append_only"
}

ael.Operation(_trials, "edit") {
    title = "Record a trial edit"
    statement = "The controller logs intent before dispatch and advances on success regardless of score."
    description = "Unmatched intent yields outcome_unknown on reopening and blocks further actions."
    reads = [_trials.state("public_journal")]
    writes = [_trials.state("public_journal")]
    errors = {
        trial_budget = "No actions remain."
        trial_closed = "Inspect the journal before deciding how to recover."
    }
}
impl.Bind(_trials.operation("edit")) {
    code = [impl.symbol("Trial::execute")]
    verified_by = [
        impl.symbol(
            "TrialRecordTests::test_unfinished_intent_is_not_retried_after_reopening",
            file=_trial_tests
        )
        impl.symbol("TrialModelTests::" + _undo_test, file=_trial_tests)
    ]
}

ael.Operation(_trials, "observe") {
    title = "Read public history"
    statement = "Readers recover the active checkpoint, trial status and remaining action allowance."
    reads = [_trials.state("public_journal")]
    preserves = [ref.invariant("private_grades")]
    satisfies = [ref.requirement("inspect_trial")]
}
impl.Bind(_trials.operation("observe")) {
    code = [impl.symbol("Trial::observation"), impl.symbol("Trial::history")]
    verified_by = [
        impl.symbol(
            "TrialRecordTests::test_unfinished_intent_is_not_retried_after_reopening",
            file=_trial_tests
        )
    ]
}

ael.Operation(_trials, "freeze") {
    title = "Close trial editing"
    statement = "The controller freezes the final checkpoint before writing a separate private grade."
    writes = [_trials.state("public_journal")]
    preserves = [ref.invariant("private_grades")]
    errors = {trial_not_frozen = "Reject a grade while the trial still admits edits."}
}
impl.Bind(_trials.operation("freeze")) {
    code = [impl.symbol("Trial::finish"), impl.symbol("Trial::record_grade")]
    verified_by = [
        impl.symbol(
            "TrialRecordTests::test_overlapping_controller_cannot_write_or_grade_before_freeze",
            file=_trial_tests
        )
    ]
}

ael.Operation(_grading, "score") {
    title = "Grade retained tensors"
    statement = "A separate process checks layout and finite values before scoring held-out cases."
    pre = ["Close the editing sandbox before invoking the grader."]
    errors = {
        invalid_checkpoint = "Detailed grading rejects malformed exports."
        nonfinite = "Detailed grading rejects nonfinite tensor data."
        final_grading_failed = "Inspect restricted diagnostics before blaming candidate weights."
    }
}
impl.Bind(_grading.operation("score")) {
    code = [impl.symbol("grade_in_process"), impl.symbol("grade_weights")]
    verified_by = [
        impl.symbol(
            "ModelCampaignTests::test_independent_grading_pristine_resets_and_token_counts",
            file=_campaign_tests
        )
        impl.symbol(
            "ModelCampaignTests::test_nonfinite_artifact_retains_machine_readable_grader_error",
            file=_campaign_tests
        )
    ]
}

ael.Operation(_benchmark, "preflight") {
    title = "Validate campaign inputs"
    statement = "Preflight checks file identities and case partitions offline and returns the trial count."
    description = "Exact duplicate detection leaves semantic overlaps for review."
}
impl.Bind(_benchmark.operation("preflight")) {
    code = [impl.symbol("preflight"), impl.symbol("load_protocol")]
    verified_by = [
        impl.symbol(
            "ProtocolTests::test_preflight_is_offline_and_freezes_all_arms",
            file=_campaign_tests
        )
        impl.symbol(
            "ProtocolTests::test_rejects_mutated_inputs_and_normalized_cross_partition_duplicates",
            file=_campaign_tests
        )
    ]
}

ael.Operation(_benchmark, "run") {
    title = "Run a campaign"
    statement = "The controller records reservations and dispatch intent before launching each trial."
    description = "Rows can remain budget_blocked before dispatch or outcome_unknown after dispatch."
    calls = [_grading.operation("score")]
}
impl.Bind(_benchmark.operation("run")) {
    code = [impl.symbol("run", file="packages/python/src/wsm/benchmark.py")]
    verified_by = [
        impl.symbol(
            "ModelCampaignTests::test_budget_exhaustion_blocks_isolated_editing_before_provider_import",
            file=_campaign_tests
        )
    ]
    unverified = [
        impl.Gap {
            reason = "A crash before dispatch could lose intent despite correct budget checks."
        }
    ]
}

ael.Operation(_benchmark, "regrade") {
    title = "Regrade a frozen artifact"
    statement = "The controller checks retained evidence and compares grades without another edit."
    calls = [_grading.operation("score")]
    satisfies = [ref.requirement("repeat_grade")]
}
impl.Bind(_benchmark.operation("regrade")) {
    code = [impl.symbol("regrade")]
    verified_by = [
        impl.symbol(
            "ModelCampaignTests::test_frozen_artifact_can_be_regraded_without_rerunning_edits",
            file=_campaign_tests
        )
        impl.symbol(
            "ModelCampaignTests::test_regrade_rejects_token_count_mismatch",
            file=_campaign_tests
        )
    ]
}

ael.Flow("campaign_review") {
    title = "Review a completed trial"
    statement = "A reviewer checks a completed trial against the evidence behind its recorded result."
    mode = "pipeline"
    trigger = "An operator checks reproducibility of a benchmark result."
    steps = [
        _benchmark.operation("preflight")
        _benchmark.operation("run")
        ael.Step(_benchmark.operation("regrade")) {
            action = "Recheck the selected frozen artifact after the run."
        }
    ]
    satisfies = [ref.requirement("repeat_grade")]
}
