import ael
import ael.impl
import ael.ref

_sdk = ref.component("editing")
_program_tests = "packages/python/tests/test_program.py"
_model_tests = "packages/python/tests/test_editing.py"

ael.Requirement("reproduce_edit") {
    title = "Reproduce a local edit"
    statement = "Callers can compare a trusted edit with the original and reload the scored weights."
}

ael.Constraint("trusted_python") {
    title = "Trusted local execution"
    statement = "Local edits run trusted synchronous Python with the invoking process’s permissions."
    category = "security"
    scope = [_sdk.operation("execute"), ref.component("commands").operation("execute")]
}

ael.Constraint("exclusive_rename") {
    title = "Exclusive checkpoint rename"
    statement = "Checkpoint publication needs Linux renameat2 and filesystem support for RENAME_NOREPLACE."
    category = "platform"
    scope = [_sdk.operation("publish")]
}

ael.Invariant("no_overwrite") {
    title = "Preserve existing destinations"
    statement = "Publication preserves existing destinations even when another writer wins the race."
    scope = [_sdk.operation("publish")]
}
impl.Bind(ref.invariant("no_overwrite")) {
    verified_by = [
        impl.symbol("EditingTests::test_existing_destination_is_not_modified", file=_model_tests)
        impl.symbol(
            "ProgramTests::test_checkpoint_collision_at_rename_records_failure",
            file=_program_tests
        )
    ]
}

ael.Decision("score_reloaded_weights") {
    title = "Score the saved model"
    statement = "The runner scores a fresh reload of the staged checkpoint before publication."
    rationale = "Temporary hooks and training mode can affect scores but disappear after reloading."
    governs = [_sdk.operation("execute"), _sdk.operation("publish")]
    motivated_by = [ref.requirement("reproduce_edit")]
}

ael.State(_sdk, "run_receipt") {
    title = "Local run receipt"
    statement = "The run.json receipt records input digests, phases, scores and the outcome of one edit."
    form = "log"
    persistence = "disk"
    concurrency = "single_owner"
    description = "A crash after rename can leave a complete checkpoint marked verified."
}

ael.Operation(ref.component("commands"), "execute") {
    title = "Run the execute command"
    statement = "The CLI checks the cases file and reports success only for a published edit."
    calls = [_sdk.operation("execute")]
    errors = {invalid_cases = "Reject malformed case files before invoking the run."}
}
impl.Bind(ref.component("commands").operation("execute")) {
    code = [impl.symbol("main", file="packages/python/src/wsm/cli.py")]
    verified_by = [
        impl.symbol(
            "CommandTests::test_execute_returns_publication_status",
            file="packages/python/tests/test_cli.py"
        )
        impl.symbol(
            "CommandTests::test_rejects_invalid_cases_file",
            file="packages/python/tests/test_cli.py"
        )
    ]
}

ael.Operation(_sdk, "execute") {
    title = "Execute a trusted edit"
    statement = "The runner measures the baseline, calls the captured edit once and scores the reload."
    pre = ["Supply an unused output path outside the source snapshot."]
    writes = [_sdk.state("run_receipt")]
    calls = [_sdk.operation("publish")]
    satisfies = [ref.requirement("reproduce_edit")]
    errors = {
        output_exists = "Choose an unused directory. Existing files survive."
        source_snapshot_changed = "Stop publication if the source snapshot changed."
    }
}
impl.Bind(_sdk.operation("execute")) {
    code = [impl.symbol("execute_program")]
    verified_by = [
        impl.symbol(
            "ProgramTests::test_cli_scores_the_saved_checkpoint_without_temporary_hooks",
            file=_program_tests
        )
        impl.symbol("ProgramTests::test_source_edit_blocks_publication", file=_program_tests)
        impl.symbol(
            "ProgramTests::test_interrupt_after_checkpoint_rename_keeps_verified_receipt",
            file=_program_tests
        )
        impl.symbol(
            "BoundaryTests::test_existing_output_file_and_directory_are_unchanged",
            file=_program_tests
        )
    ]
}

ael.Operation(_sdk, "publish") {
    title = "Publish a verified checkpoint"
    statement = "The SDK checks finite weights, exact reload and tied storage before publication."
    description = "Program runs also score the reload. Failure before rename discards staging."
    preserves = [ref.invariant("no_overwrite")]
    errors = {
        export_exists = "The destination was already occupied or appeared during publication."
        nonfinite = "Reject nonfinite weights before exposing a checkpoint."
    }
}
impl.Bind(_sdk.operation("publish")) {
    code = [impl.symbol("WeightModel::_save"), impl.symbol("_publish")]
    verified_by = [
        impl.symbol(
            "EditingTests::test_save_reloads_exact_tied_float32_checkpoint",
            file=_model_tests
        )
        impl.symbol(
            "EditingTests::test_nonfinite_save_leaves_no_destination_or_staging",
            file=_model_tests
        )
    ]
}
