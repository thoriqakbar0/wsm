import ael
import ael.ref

# Accepted design constraints on future work. Current operations live in the contracts.
_trials = ref.component("trials")
_commands = ref.component("commands")
_benchmark = ref.component("benchmark")
_editing = ref.component("editing")
_grading = ref.component("grading")

ael.Decision("comparison_parent") {
    title = "Restore the chosen parent"
    statement = "Live comparisons restore the chosen parent between alternatives on one loaded model."
    description = "SPEC.md D1. Start from the original or a past edit. Stop if restoration fails."
    rationale = "Residual changes would make the outcome depend on the order of the attempts."
    governs = [_trials, _editing]
}

ael.Decision("comparison_inputs") {
    title = "Preserve evaluation inputs"
    statement = "The comparison design copies small inputs and verifies large inputs in place by default."
    description = "SPEC.md D2. Record overrides and stop scoring if a required digest changes."
    rationale = "Stable inputs should not require duplicating large recording collections."
    governs = [_benchmark]
}

ael.Decision("public_feedback") {
    title = "Summarize public results"
    statement = "The planned CLI summarizes gains and regressions with public examples on demand."
    description = "SPEC.md D3. Failed attempts get an explanation and no invented score."
    rationale = "Agents can diagnose regressions without reading every reply or seeing private cases."
    governs = [_commands]
}

ael.Decision("continue_accepted_batch") {
    title = "Continue accepted batches"
    statement = "The live worker design keeps accepted batches running within budget after disconnect."
    description = "SPEC.md D4. Support cancellation and reconnection. Never retry uncertain work silently."
    rationale = "Losing a terminal should neither lose work nor charge the same attempt twice."
    governs = [_trials]
}

ael.Decision("selected_export") {
    title = "Export selected edits"
    statement = "Selected comparisons export a cumulative patch by default or a standalone checkpoint."
    description = "SPEC.md D5. Verify each selection. Single edits still publish full checkpoints."
    rationale = "Patches save space for users who have the original model."
    governs = [_commands, _editing]
}

ael.Decision("malay_transcription") {
    title = "Transcribe Malay speech"
    statement = "The speech experiment checks whether an adapted English model transcribes Malay audio."
    description = "SPEC.md D6. Compare the original and candidate on the same unseen recordings."
    rationale = "An English translation can preserve meaning while failing to transcribe the spoken words."
    governs = [_grading]
}

ael.Decision("direct_modification") {
    title = "Edit target weights directly"
    statement = "The comparison experiments permit direct target weight edits and exclude target training."
    description = "SPEC.md D7. Editor training remains separate. Trusted scripts can violate this rule."
    rationale = "Training the target would prevent attributing any improvement to direct edits alone."
    governs = [ref.component("agents"), _benchmark]
}

ael.Decision("parity_evidence") {
    title = "Separate success from parity"
    statement = "Experiment reports separate practical success from parity with trained references."
    description = "SPEC.md D8. Leave parity unresolved when the reference is missing or incomparable."
    rationale = "A deployment threshold cannot establish parity with fine-tuning or RL."
    governs = [_benchmark, _grading]
}

ael.Decision("explicit_limits") {
    title = "Require explicit quality limits"
    statement = "Users set the regression limits for each capability they want to protect."
    description = "SPEC.md D8.1. An omitted allowance needs clarification. Zero means no regression."
    rationale = "A single aggregate improvement could hide an unacceptable loss in a protected capability."
    governs = [_benchmark, _commands]
}

ael.Decision("original_baseline") {
    title = "Keep the original baseline"
    statement = "Experimental branches measure regressions from the original on the same evaluation."
    description = "SPEC.md D8.2. The immediate parent explains the last change only."
    rationale = "Small losses relative to successive parents can add up beyond the agreed limit."
    governs = [_benchmark, _grading]
}

ael.Decision("repair_intermediate_edits") {
    title = "Allow intermediate repairs"
    statement = "The comparison design allows repairs of evaluated edits that miss a quality limit."
    description = "SPEC.md D8.3. Only final results must pass. Failed executions provide no parent."
    rationale = "A later edit may recover a protected capability while preserving an earlier gain."
    governs = [_trials]
}

ael.Decision("bounded_probes") {
    title = "Test bounded hypotheses"
    statement = "The agent sets a hypothesis and WSM probes edit locations and magnitudes."
    description = "SPEC.md D9. Record tensor, region, operation, magnitude, parent and public result."
    rationale = "Explicit controls let an agent distinguish promising locations from effects of edit size."
    governs = [ref.component("agents"), _trials]
}

ael.Decision("plain_text_exploration") {
    title = "Explore in plain text"
    statement = "The planned CLI presents plain text with reusable attempt IDs and tensor names."
    description = "SPEC.md D10. Browsing spends no attempts. Existing JSON commands retain their behavior."
    rationale = "An agent needs to find the next valid action without prior chat context."
    governs = [_commands]
}

ael.Decision("shared_session") {
    title = "Share one live session"
    statement = "Both planned CLI modes share one loaded model, history and remaining budget."
    description = "SPEC.md D10.1. Reject stale or ambiguous session references."
    rationale = "Agents can switch terminals without reloading weights or targeting another model."
    governs = [_commands, _trials]
}

ael.Decision("search_edit_history") {
    title = "Retain searchable comparisons"
    statement = "The history design supports searches by model, region and outcome after sessions close."
    description = "SPEC.md D10.2. Reading runs no old code. Only verified results can become parents."
    rationale = "A later agent needs evidence from rejected attempts as well as exported successes."
    governs = [_commands, _trials]
}

ael.Decision("sdk_edit_session") {
    title = "Simplify live edits"
    statement = "One SDK session validates edits, coordinates evaluation, restores the parent and records history across model adapters."
    description = """SPEC.md D12. An agent supplies only an inspected region and the change.
Adapters expose editable regions and run inference. Reuse the session settings, reject unsupported
regions before mutation and stop if rollback fails. Return a short result and attempt ID."""
    rationale = "Agents can try an edit without remembering model-specific setup or cleanup steps."
    rejected_alternatives = {
        "Model-specific sessions" = "Each adapter would have to prove the same rollback and history behavior."
        "Script-managed loops" = "Every agent would have to coordinate evaluation, budgets and recording."
    }
    governs = [_editing, _commands]
}

ael.Decision("session_region_id") {
    title = "Reuse inspected regions"
    statement = "Agents address inspected regions by short session IDs while history retains each full tensor name and range."
    description = """SPEC.md D12.1. Keep each ID bound to its original region during the session.
Reject unknown or expired IDs before editing or spending an attempt. Show how to inspect again."""
    rationale = "Copying an ID avoids retyping long tensor names and miscounting row boundaries."
    rejected_alternatives = {
        "Require full locations" = "Every attempt would repeat details already available from inspection."
    }
    governs = [_editing, _commands]
}

ael.Decision("region_discovery") {
    title = "Combine activity and history"
    statement = "Inspection suggests editable regions using public activity differences and past edit outcomes for the same model and task."
    description = """SPEC.md D12.2. Show short region IDs, reasons, inference costs and task-specific
outcomes separately from aggregate gains. Use either source alone when necessary and show editable
structure if neither is available. Inspection spends no edit attempts."""
    rationale = "Agents can find untried regions and see which previous edits actually helped the requested behavior."
    governs = [_editing, _commands]
}

ael.Decision("magnitude_probes") {
    title = "Guide probes with history"
    statement = "WSM recommends a starting magnitude from comparable public results and automatically probes alternatives within the remaining budget."
    description = """SPEC.md D12.3. Cite supporting attempts for the requested behavior or indicate
that history offers no guidance. Restore the parent between trials, respect both cost and attempt
limits and report untested magnitudes. A probe never selects or exports an edit."""
    rationale = "Agents can test a region without guessing a scale or repeating the search setup."
    governs = [_editing, _commands, _trials]
}

ael.Decision("bounded_refinement") {
    title = "Make automatic refinement optional"
    statement = "WSM recommends refinements from public results and runs follow-up edits only within an explicitly authorized budget."
    description = """SPEC.md D12.4. Default to advice without additional attempts. On opt-in, reuse
the approved scope and evaluation, restore the chosen parent between attempts and report the stop
reason. Respect attempt and cost limits. Never select or export automatically."""
    rationale = "Agents can follow promising evidence without repeatedly configuring trials or committing to unexpected work."
    governs = [_editing, _commands, _trials]
}

ael.Decision("refinement_stops") {
    title = "Stop refinement early"
    statement = "Refinement stops when the budget binds, progress plateaus or a candidate satisfies all requested public criteria."
    description = """SPEC.md D12.5. Check before each further edit and report the first applicable
stop with evidence. Respect protected limits against the original. Stopping never selects or
exports an edit and public success cannot replace independent review."""
    rationale = "Agents avoid wasting attempts once progress stalls or the requested goal is met."
    governs = [_editing, _commands, _trials]
}

ael.Decision("adaptive_plateau") {
    title = "Detect stalled refinement"
    statement = "Plateau detection requires stalled progress relative to observed score variability across distinct regions and edit magnitudes."
    description = """SPEC.md D12.6. Use comparable public results within the approved scope.
Report observed variation and coverage. Missing evidence cannot establish a plateau or extend the budget."""
    rationale = "A fixed streak of flat scores can reflect repeated edits in one unproductive region."
    governs = [_editing, _commands, _trials]
}

ael.Decision("plateau_guidance") {
    title = "Explain stalled refinement"
    statement = "After a plateau, WSM returns results and recommends a different approach and hypothesis based on public failures."
    description = """SPEC.md D12.7. Stop refinement and verify rollback. Link supporting cases and
attempts, suggest another region or strategy and explain how to test the hypothesis. Recommendations
never trigger more attempts or widen the approved scope."""
    rationale = "Agents can reconsider the cause of persistent failures without spending the remaining budget."
    governs = [_editing, _commands, _trials]
}
