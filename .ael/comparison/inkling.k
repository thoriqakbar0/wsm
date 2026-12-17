import ael
import ael.ref

# Decisions for the planned experiment. No operation or verifier claims an Inkling run.
ael.Decision("gepa_edit_proposals") {
    title = "Evolve weight edits"
    statement = "GEPA proposes Inkling weight edits and WSM controls execution and evaluation."
    description = """SPEC.md D11.3. Revise the tensor, region, operation and magnitude using
public scores and feedback. Match D9 attempt and cost caps. Keep prompts, decoding,
the judge and private review outside the search."""
    rationale = "Changes to prompts or grading can raise scores without improving weights."
    governs = [ref.component("agents"), ref.component("benchmark")]
    assumes = [ref.assumption("public_feedback_transfers")]
}

ael.Assumption("public_feedback_transfers") {
    title = "Useful search feedback"
    statement = "Public feedback can guide edits that generalize to new Javanese conversations."
    if_broken = "Public scores rise while a speaker sees no improvement on unseen pairs."
}

ael.Decision("inkling_first") {
    title = "Start with Javanese conversation"
    statement = "The first experiment compares edited and original Inkling replies on Javanese prompts."
    description = "SPEC.md D11. Use examples/benchmark/javanese-public.json for exploration only."
    rationale = "The baseline separates existing language ability and prompting effects from edit gains."
    governs = [ref.component("benchmark")]
}

ael.Decision("listener_register") {
    title = "Match the listener"
    statement = "Javanese pairs keep the message fixed and vary the listener to test Ngoko and Krama."
    description = "SPEC.md D11.1. Both replies must pass meaning, naturalness and speech level checks."
    rationale = "A factually correct response can still sound inappropriate to its recipient."
    governs = [ref.component("grading")]
}

ael.Decision("speaker_review") {
    title = "Separate search and review"
    statement = "An LLM guides search and a fluent Javanese speaker evaluates the final selection."
    description = "SPEC.md D11.2. Freeze the selection before blinded review of unseen situations."
    rationale = "Search needs fast feedback. A speaker can judge whether a reply fits its context."
    governs = [ref.component("grading"), ref.component("benchmark")]
}
