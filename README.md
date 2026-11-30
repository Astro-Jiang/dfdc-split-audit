# DFDC split audit

Check whether videos derived from the same original clip appear in different train, validation, or test splits. Two fakes can share an original even when the original itself is absent from your split manifest. The audit reads metadata only and requires Python 3.9 or later with no third-party runtime dependencies.

## Usage

Run the module from the project directory.

```console
python -m dfdc_split_audit DATASET_ROOT splits.csv
```

You can also install the command with `python -m pip install .` and run `dfdc-split-audit DATASET_ROOT splits.csv`.

- **Metadata** can be a dataset directory containing per-part `metadata.json` files, or a consolidated CSV file with columns `filename,folder,label,original`. The CSV may have any filename, including one without an extension. The `original` field on a FAKE row names its source clip. For each fake in the manifest, the tool checks the source filename in the same part and expects a REAL record. If the name is absent from that part, it must match exactly one REAL clip elsewhere in the metadata. [DFDC dataset description](https://www.kaggle.com/competitions/deepfake-detection-challenge/data)
- **Split manifest** is a CSV with columns `video,split`. Use paths relative to the dataset root, such as `dfdc_train_part_0/clip.mp4`. Supply at least two distinct split names. Use your actual training and evaluation assignments here.

## Try it with three metadata rows

Run this Python snippet from the project directory. It creates temporary CSVs for two fake clips derived from the same real clip, then assigns the fakes to different splits.

```python
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    metadata = root / "metadata.csv"
    manifest = root / "splits.csv"
    metadata.write_text(
        "filename,folder,label,original\n"
        "source.mp4,part_0,REAL,\n"
        "fake_a.mp4,part_0,FAKE,source.mp4\n"
        "fake_b.mp4,part_0,FAKE,source.mp4\n",
        encoding="utf-8",
    )
    manifest.write_text(
        "video,split\n"
        "part_0/fake_a.mp4,train\n"
        "part_0/fake_b.mp4,validation\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "dfdc_split_audit", str(metadata), str(manifest)]
    )
    assert result.returncode == 1
```

The expected result is one source family crossing `train` and `validation`. The exit code can be used in a training pipeline.

| Exit code | Meaning |
| --- | --- |
| 0 | No annotated source family crosses the supplied splits. |
| 1 | At least one source family crosses splits. |
| 2 | The inputs are invalid or the audit could not resolve the required metadata. |

Coverage depends on the supplied manifest and the recorded original-clip links. Actor overlap, face-donor overlap and near-duplicate recordings require separate checks.

Run the synthetic test suite with `python -m unittest discover -s tests -v`. The initial implementation, documentation and tests were generated with assistance from OpenAI Codex.
