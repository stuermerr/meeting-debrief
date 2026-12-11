"""Fetch only pinned permitted sources, or verify manually supplied archives."""

import argparse
import subprocess
import zipfile
from pathlib import Path

from audio_transcriptions.samples import (
    ManualSampleRequired,
    fetch_sample,
    load_sample_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("evaluation/samples.json")
    )
    parser.add_argument(
        "--recordings", type=Path, default=Path("recordings/evaluation")
    )
    args = parser.parse_args()
    try:
        manifest = load_sample_manifest(args.manifest)
        for entry in manifest.samples:
            path = fetch_sample(entry, args.recordings)
            print(
                f"Verified {entry.sample_id}: {path.name} and {path.with_suffix('.reference.json').name}"
            )
    except ManualSampleRequired as error:
        parser.exit(1, f"error: {error}\n")
    except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile):
        parser.exit(
            1,
            "error: Sample acquisition or verification failed; check manifest, "
            "source checksums, access permissions, and FFmpeg.\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
