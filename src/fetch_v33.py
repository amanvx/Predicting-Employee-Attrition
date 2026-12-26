"""Fetch missing public predictions for v33-v35. No submission or upload."""
from kaggle import api

from build_v33 import P4, SRC, ART, PUBLIC, OOF, STACK, PINS, digest
from build_v34 import SUPER, SOURCE


def main():
    SRC.mkdir(parents=True, exist_ok=True)
    SUPER.mkdir(parents=True, exist_ok=True)
    if not PUBLIC.exists():
        api.kernels_output(P4, path=str(SRC), file_pattern=r"^submission\.csv$")
    for path in (OOF, STACK):
        if not path.exists():
            api.dataset_download_file(ART, path.name, path=str(SRC))
    for path in (OOF, STACK, PUBLIC):
        if digest(path) != PINS[path]:
            raise ValueError(f"Expected the pinned December 25 release for {path}")
    for f in ("stack/stack_oof_logit.npy", "stack/stack_test_logit.npy",
              "stack/stack_report.json", "folds_skf5_seed42.npy", "README.md"):
        if not (SUPER / f).exists():
            api.dataset_download_file(SOURCE, f, path=str(SUPER))


if __name__ == "__main__":
    main()
