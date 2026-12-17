"""Preview and try one public preference using a local Inkling Small snapshot."""

import argparse

import wsm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--try-edit", action="store_true")
    args = parser.parse_args()
    with wsm.open(args.model) as model:
        proposal = model.prefer("monggo", over="mangga", dry_run=True)
        for target, control in zip(proposal["targets"], proposal["controls"], strict=True):
            print("Target", target)
            print("Protect", control)
        if args.try_edit:
            result = model.prefer("monggo", over="mangga")
            print(result["reason"], *result["ids"])
            if result["attempts"]:
                model.verify()


if __name__ == "__main__":
    main()
