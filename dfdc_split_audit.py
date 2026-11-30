"""Check whether annotated DFDC source videos span multiple dataset splits."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath


def csv_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)):
            raise ValueError(f"{path}: duplicate CSV column name")
        if not required.issubset(header):
            raise ValueError(f"{path}: required columns are {', '.join(sorted(required))}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: row length differs from header")
            yield row


def relative_name(value, *, basename=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a relative path, got {value!r}")
    value = value.replace("\\", "/")
    path = PurePosixPath(value)
    if (not path.name or path.is_absolute() or ".." in path.parts
            or ":" in value or (basename and len(path.parts) != 1)):
        raise ValueError(f"Invalid relative path: {value!r}")
    return path


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def metadata_entries(source):
    if source.is_dir():
        for path in sorted(source.rglob("metadata.json")):
            with path.open(encoding="utf-8-sig") as stream:
                try:
                    records = json.load(stream, object_pairs_hook=unique_keys)
                except ValueError as error:
                    raise ValueError(f"{path}: {error}") from error
            if not isinstance(records, dict):
                raise ValueError(f"{path}: expected a mapping from filename to record")
            folder = PurePosixPath(path.parent.relative_to(source).as_posix())
            for filename, record in records.items():
                if not isinstance(record, dict):
                    raise ValueError(f"{path}: invalid record for {filename!r}")
                yield folder / relative_name(filename, basename=True), record
    else:
        for row in csv_rows(source, {"folder", "filename", "label", "original"}):
            folder = row["folder"]
            part = PurePosixPath(".") if folder in ("", ".") else relative_name(folder)
            yield part / relative_name(row["filename"], basename=True), row


def audit(source, manifest):
    # A part-qualified filename identifies a video. None marks a real source.
    originals = {}
    real_by_name = defaultdict(list)
    for video, record in metadata_entries(source):
        if video in originals:
            raise ValueError(f"Duplicate metadata for {video}")
        label = record.get("label")
        if label == "REAL":
            originals[video] = None
            real_by_name[video.name].append(video)
        elif label == "FAKE":
            try:
                originals[video] = relative_name(record.get("original"), basename=True)
            except ValueError as error:
                raise ValueError(f"{video}: invalid original filename") from error
        else:
            raise ValueError(f"{video}: unknown label {label!r}")
    if not originals:
        raise ValueError(f"{source}: no DFDC metadata records found")

    groups = defaultdict(lambda: defaultdict(set))
    splits = set()
    for row in csv_rows(manifest, {"video", "split"}):
        video = relative_name(row["video"])
        split = (row["split"] or "").strip()
        if not split:
            raise ValueError(f"{video}: missing split name")
        if video not in originals:
            raise ValueError(f"{video}: missing from metadata")
        original = originals[video]
        family = video
        if original is not None:
            family = video.parent / original
            if family in originals:
                if originals[family] is not None:
                    raise ValueError(f"{video}: original {family} is labeled FAKE")
            else:
                candidates = real_by_name[original.name]
                if len(candidates) != 1:
                    raise ValueError(f"{video}: found {len(candidates)} REAL matches for {original}")
                family = candidates[0]
        groups[family][split].add(video)
        splits.add(split)
    if len(splits) < 2:
        raise ValueError(f"{manifest}: provide assignments for at least two splits")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="DFDC dataset directory or combined metadata CSV")
    parser.add_argument("manifest", type=Path, help="CSV with video and split columns")
    args = parser.parse_args()
    try:
        groups = audit(args.metadata, args.manifest)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Audit incomplete: {error}", file=sys.stderr)
        return 2
    leaked = 0
    for original, members in sorted(groups.items()):
        if len(members) > 1:
            leaked += 1
            print(original.as_posix())
            for split, videos in sorted(members.items()):
                print(f"  {split}: {', '.join(v.as_posix() for v in sorted(videos))}")
    print(f"{leaked} of {len(groups)} source families cross splits.")
    return int(leaked > 0)


if __name__ == "__main__":
    sys.exit(main())
