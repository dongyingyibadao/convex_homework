#!/usr/bin/env python3
"""Line-for-line port of the course site's log checker (course-log.js, parseCourseLog).

Usage: python verify_log.py path/to/<team>__model-..__data-..__params-..__run-001.txt
Exits non-zero with the site's own error message if the log would be rejected.
"""
import json
import math
import os
import re
import sys

TAG = r"[a-z0-9]+(?:-[a-z0-9]+)*"
COURSE_FILENAME = re.compile(rf"^({TAG})__model-{TAG}__data-{TAG}__params-{TAG}__(run-\d{{3,}})\.txt$")
QUALIFYING_LOSS = 3.28
NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$", re.I)


class LogError(Exception):
    pass


def _is_number(s: str) -> bool:
    return bool(NUMBER.match(s)) and math.isfinite(float(s))


def parse_course_log(filename: str, log: str, require_timing: bool = True) -> dict:
    if not COURSE_FILENAME.match(filename):
        raise LogError("请按模板分段命名 .txt 文件。")

    sections = re.split(r"^\[(nvidia-smi|Code|Training|Run status)\][\t ]*\r?$", log.lstrip(), flags=re.M)
    if (len(sections) != 9 or sections[1] != "nvidia-smi" or sections[3] != "Code"
            or sections[5] != "Training" or sections[7] != "Run status"):
        raise LogError("请用采集脚本生成完整的 GPU、源码、训练和退出状态段。")
    header, _, gpu, _, code, _, training, _, run_status = sections
    if not re.search(r"\bNVIDIA-SMI[\t ]+\d+(?:\.\d+)+", gpu, re.I):
        raise LogError("[nvidia-smi] 中缺少命令输出。")
    if run_status.strip() != "Exit Code: 0":
        raise LogError("训练命令尚未成功结束。")

    intro = re.match(r"^Title:[\t ]*(\S[^\r\n]*)\r?\nDescription:([^\r\n]*(?:\r?\n[\t ]+[^\r\n]*)*)", header, re.I)
    description = "\n".join(l.strip() for l in re.split(r"\r?\n", intro.group(2))).strip() if intro else ""
    if not description:
        raise LogError("请在日志开头填写 Title 和 Description。")

    fields = header[len(intro.group(0)):]
    declared_steps = None
    for key in ["Dataset", "Preprocess", "Architecture", "Parameters"]:
        m = re.search(rf"^{key}:([^\r\n]*)", fields, re.I | re.M)
        value = m.group(1).strip() if m else ""
        if not value:
            raise LogError(f"缺少 {key}。")
        if key in ("Preprocess", "Parameters"):
            try:
                parsed = json.loads(value)
            except Exception:
                parsed = None
            if not isinstance(parsed, dict):
                raise LogError(f"{key} 必须是一行 JSON 对象。")
            if key == "Parameters":
                declared_steps = parsed.get("steps")

    source_files = set()
    for line in re.split(r"\r?\n", code.strip()):
        try:
            f = json.loads(line)
        except Exception:
            raise LogError("[Code] 需由采集脚本写入。")
        if (not isinstance(f, dict) or not isinstance(f.get("path"), str) or not f["path"]
                or f["path"] in source_files or not isinstance(f.get("contents"), str)):
            raise LogError("源码记录缺少路径、正文，或路径重复。")
        source_files.add(f["path"])

    steps, total = 0, None
    for m in re.finditer(r"^step:(\d+)/(\d+)[\t ]+train_loss:[\t ]*(\S*)", training, re.M):
        index, target, value = int(m.group(1)), int(m.group(2)), m.group(3)
        if total is None:
            total = target
        steps += 1
        if index != steps or target != total or not _is_number(value):
            raise LogError("训练步编号须连续且每步 loss 为有限数值。")
    if not steps or steps != total:
        raise LogError("请保留从第 1 步到最后一步的训练 loss。")
    if declared_steps != steps or isinstance(declared_steps, bool):
        raise LogError("Parameters.steps 必须与实际训练步数一致。")
    result = dict(title=intro.group(1).strip(), description=description, steps=steps,
                  source_files=sorted(source_files))
    if not require_timing:
        return result

    completed, last_step, last_time, qualifying, n_val = 0, 0, 0.0, None, 0
    for m in re.finditer(r"^(step:|validation_step:)[^\r\n]*", training, re.M):
        line = m.group(0)
        if m.group(1) == "step:":
            if re.match(r"^step:\d+/\d+[\t ]+train_loss:", line):
                completed += 1
            continue
        if not re.search(r"[\t ]wall_clock_seconds:", line):
            raise LogError("验证记录缺少累计 wall_clock_seconds。请使用带计时的训练脚本生成日志。")
        fm = re.match(r"^validation_step:(\d+)/(\d+)[\t ]+val_loss:[\t ]*(\S+)[\t ]+wall_clock_seconds:[\t ]*(\S+)[\t ]*$", line)
        ok = fm is not None
        if ok:
            step, planned, loss, elapsed = int(fm.group(1)), int(fm.group(2)), fm.group(3), fm.group(4)
            ok = (step > last_step and step == completed and planned < 2 ** 53 and planned >= steps
                  and _is_number(loss) and float(loss) >= 0 and _is_number(elapsed) and float(elapsed) > last_time)
        if not ok:
            raise LogError("验证记录须按步递增，并记录有效的 val_loss 与累计 wall_clock_seconds。")
        last_step, last_time = step, float(elapsed)
        n_val += 1
        if qualifying is None and float(loss) <= QUALIFYING_LOSS:
            qualifying = dict(step=step, score=float(loss), wall_clock_seconds=float(elapsed))
    if not last_step:
        raise LogError("缺少 validation_step、val_loss 和 wall_clock_seconds 验证记录。")
    return dict(result, qualifying=qualifying, validations=n_val)


def submission_directory(filename: str) -> str:
    m = COURSE_FILENAME.match(filename)
    if not m:
        raise LogError("请先完成日志校验。")
    return f"submissions/{m.group(1)}/{m.group(2)}"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rc = 0
    for path in sys.argv[1:]:
        name = os.path.basename(path)
        try:
            with open(path, encoding="utf-8") as f:
                res = parse_course_log(name, f.read(), require_timing=True)
        except LogError as e:
            print(f"[FAIL] {name}: {e}")
            rc = 1
            continue
        q = res["qualifying"]
        print(f"[PASS] {name}")
        print(f"  title       : {res['title']}")
        print(f"  steps       : {res['steps']}  validations: {res['validations']}")
        print(f"  source files: {', '.join(res['source_files'])}")
        print(f"  run dir     : {submission_directory(name)}")
        if q:
            print(f"  QUALIFIED   : val_loss {q['score']} at step {q['step']}, "
                  f"wall_clock_seconds {q['wall_clock_seconds']}")
        else:
            print("  not qualified: no validation reached val_loss <= 3.28")
            rc = rc or 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
