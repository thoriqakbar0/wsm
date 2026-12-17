import ael
import ael.impl
import ael.ref

_src = "packages/python/src/wsm/"

ael.Component("editing") {
    title = "Weight editing SDK"
    statement = "The SDK edits model weights and latent tensors and publishes verified checkpoints."
    forbids = [
        ael.Forbid(ref.component("agents")) {
            reason = "The standalone SDK must work without an agent framework or policy provider."
        }
        ael.Forbid(ref.component("trials")) {
            reason = "Local editing must remain independent of sandbox and controller setup."
        }
    ]
}
impl.Bind(ref.component("editing")) {
    owns = [
        impl.glob(_src + "__init__.py")
        impl.glob(_src + "_snapshot.py")
        impl.glob(_src + "_publication.py")
        impl.glob(_src + "editing.py")
        impl.glob(_src + "comparison.py")
        impl.glob(_src + "errors.py")
        impl.glob(_src + "program.py")
        impl.glob(_src + "theta.py")
    ]
}

ael.Component("commands") {
    title = "Terminal commands"
    statement = "The CLI and terminal UI dispatch local edits, trial inspection and benchmark commands."
    uses = [ref.component("editing"), ref.component("trials"), ref.component("benchmark")]
}
impl.Bind(ref.component("commands")) {
    owns = [
        impl.glob(_src + "__main__.py")
        impl.glob(_src + "cli.py")
        impl.glob(_src + "*tui.py")
    ]
}

ael.Component("trials") {
    title = "Trial controller"
    statement = "The controller journals actions, manages workers and freezes checkpoints before grading."
    uses = [ref.component("editing"), ref.component("agents"), ref.component("grading")]
}
impl.Bind(ref.component("trials")) {
    owns = [
        impl.glob(_src + "trial.py")
        impl.glob(_src + "trial_worker.py")
        impl.glob(_src + "trial_poc.py")
        impl.glob(_src + "modal_trial.py")
    ]
}

ael.Component("agents") {
    title = "Editing agents"
    statement = "Agent integrations collect editing actions and optionally train the editing policy."
    uses = [
        ael.Use(ref.component("editing")) {purpose = "Use the SDK error type for transport failures."}
    ]
}
impl.Bind(ref.component("agents")) {
    owns = [
        impl.glob(_src + "trial_editor.py")
        impl.glob(_src + "trial_transport.py")
        impl.glob(_src + "trial_training.py")
        impl.glob(_src + "trial_distillation.py")
    ]
}

ael.Component("grading") {
    title = "Independent grading"
    statement = "An independent process validates exported tensors and scores them on held-out cases."
    uses = [ref.component("editing")]
    forbids = [
        ael.Forbid(ref.component("agents")) {per = [ref.decision("trusted_grader")]}
        ael.Forbid(ref.component("trials")) {per = [ref.decision("trusted_grader")]}
    ]
}
impl.Bind(ref.component("grading")) {owns = [impl.glob(_src + "trial_grading.py")]}

ael.Component("benchmark") {
    title = "Benchmark campaigns"
    statement = "Campaigns freeze inputs, reserve budgets and report outcomes from retained evidence."
    uses = [
        ref.component("editing")
        ref.component("agents")
        ref.component("trials")
        ref.component("grading")
    ]
}
impl.Bind(ref.component("benchmark")) {owns = [impl.glob(_src + "benchmark*.py")]}

ael.Component("scripts") {
    title = "Verification scripts"
    statement = "Repository scripts prepare fixtures, check packaged commands and supervise remote runs."
    uses = [ref.component("editing"), ref.component("trials"), ref.component("benchmark")]
}
impl.Bind(ref.component("scripts")) {owns = [impl.glob("scripts/**")]}

ael.Component("site") {
    title = "Documentation site"
    statement = "The Astro site publishes searchable guides and examples for WSM users."
}
impl.Bind(ref.component("site")) {owns = [impl.glob("site/**")]}
