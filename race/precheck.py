"""Validate the course TXT offline using the archived website parser."""
import argparse
import json
from pathlib import Path
import subprocess

PREFLIGHT = """
import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
const [parser, file] = process.argv.slice(1);
const { parseSubmissionLog, submissionDirectory } = await import(pathToFileURL(parser));
const bytes = readFileSync(file);
const name = basename(file);
const digest = createHash('sha256').update(bytes).digest('hex');
console.log(JSON.stringify({ ...parseSubmissionLog(name, bytes.toString('utf8'), digest),
                             directory: submissionDirectory(name), sha256: digest }));
"""


def precheck(log, parser):
    if log.stat().st_size > 24 * 1024 * 1024:
        raise ValueError("The TXT exceeds the website's 24 MiB limit")
    result = subprocess.run(["node", "--input-type=module", "-e", PREFLIGHT,
                             str(parser.resolve()), str(log.resolve())], text=True, capture_output=True)
    if result.returncode:
        raise ValueError(f"Course precheck failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logfile", type=Path)
    p.add_argument("--parser", type=Path, default=Path(__file__).resolve().parents[1] / "references/sources/2026-12-09/course-log.mjs")
    a = p.parse_args()
    print(json.dumps(precheck(a.logfile, a.parser), ensure_ascii=False, indent=2))
