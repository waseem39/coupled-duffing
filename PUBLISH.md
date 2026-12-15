# Release checklist

1. Keep both original ZIP files outside the repository. Run `python tools/prepare_release.py /path/to/originals` with Python 3.12.
2. Inspect public-release/inventory.txt and retained content for sensitive material, check permissions and review any third-party assets.
3. From the repository root run `python scripts/Quickstart.py` and `python scripts/Duffing_Study.py --data-dir /path/to/originals/public-release`. Review the output before publishing.
4. Tag the reviewed commit with a new version. Attach the two verified ZIP files and SHA256SUMS.txt. Confirm access while signed out. Record the code version and dataset version separately when they differ.
