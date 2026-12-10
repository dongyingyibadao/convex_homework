export const tag = "[a-z0-9]+(?:-[a-z0-9]+)*";
const courseFilename = new RegExp(`^(${tag})__model-${tag}__data-${tag}__params-${tag}__(run-\\d{3,})\\.txt$`);
export const runDirectoryPattern = new RegExp(`^submissions/${tag}/run-\\d{3,}$`);

export const qualifyingLoss = 3.28;
// This archived run predates inline timing. Its verified result is published as a course baseline.
const archivedOlmoLogSha256 = "ac879f8148620a9abc990b0449b36b8f8b3de6b94b68d96566cf508860d1698c";
const archivedModelForgeLogSha256 = "680b7b009439362e709b4b1194a6a2b6ebb90ae3ff6bd2b4b3c2f795166e0c55";
export const archivedBaselineDigestByLog = {
  "olmo2-1b": archivedOlmoLogSha256,
  "modelforge-moe": archivedModelForgeLogSha256,
};
export const archivedBaselineDigests = Object.values(archivedBaselineDigestByLog);
const numberPattern = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

export function parseCourseLog(filename, log, { requireTiming = false } = {}) {
  if (!courseFilename.test(filename)) throw new Error("请按模板分段命名 .txt 文件。");

  const sections = log.trimStart().split(/^\[(nvidia-smi|Code|Training|Run status)\][\t ]*\r?$/gm);
  const [header, gpuTag, gpu, codeTag, code, trainingTag, training, statusTag, runStatus] = sections;
  if (sections.length !== 9 || gpuTag !== "nvidia-smi" || codeTag !== "Code" || trainingTag !== "Training" || statusTag !== "Run status") {
    throw new Error("请用采集脚本生成完整的 GPU、源码、训练和退出状态段。");
  }
  if (!/\bNVIDIA-SMI[\t ]+\d+(?:\.\d+)+/i.test(gpu)) throw new Error("[nvidia-smi] 中缺少命令输出。");
  if (runStatus.trim() !== "Exit Code: 0") throw new Error("训练命令尚未成功结束。");

  const intro = header.match(/^Title:[\t ]*(\S[^\r\n]*)\r?\nDescription:([^\r\n]*(?:\r?\n[\t ]+[^\r\n]*)*)/i);
  const description = intro?.[2].split(/\r?\n/).map((line) => line.trim()).join("\n").trim();
  if (!description) throw new Error("请在日志开头填写 Title 和 Description。");

  const fields = header.slice(intro[0].length);
  let declaredSteps;
  for (const key of ["Dataset", "Preprocess", "Architecture", "Parameters"]) {
    const value = fields.match(new RegExp(`^${key}:([^\\r\\n]*)`, "im"))?.[1].trim();
    if (!value) throw new Error(`缺少 ${key}。`);
    if (key === "Preprocess" || key === "Parameters") {
      let parsed;
      try { parsed = JSON.parse(value); } catch { /* Report a field-specific format error below. */ }
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error(`${key} 必须是一行 JSON 对象。`);
      if (key === "Parameters") declaredSteps = parsed.steps;
    }
  }
  const sourceFiles = new Set();
  for (const line of code.trim().split(/\r?\n/)) {
    let file;
    try { file = JSON.parse(line); } catch { throw new Error("[Code] 需由采集脚本写入。"); }
    if (!file || typeof file.path !== "string" || !file.path || sourceFiles.has(file.path) || typeof file.contents !== "string") {
      throw new Error("源码记录缺少路径、正文，或路径重复。");
    }
    sourceFiles.add(file.path);
  }

  let steps = 0;
  let total;
  for (const [, index, target, value] of training.matchAll(/^step:(\d+)\/(\d+)[\t ]+train_loss:[\t ]*(\S*)/gm)) {
    total ??= Number(target);
    steps += 1;
    if (Number(index) !== steps || Number(target) !== total || !numberPattern.test(value) || !Number.isFinite(Number(value))) {
      throw new Error("训练步编号须连续且每步 loss 为有限数值。");
    }
  }
  if (!steps || steps !== total) throw new Error("请保留从第 1 步到最后一步的训练 loss。");
  if (declaredSteps !== steps) throw new Error("Parameters.steps 必须与实际训练步数一致。");
  const result = { title: intro[1].trim(), description, steps };
  if (!requireTiming) return result;

  let completed = 0;
  let lastStep = 0;
  let lastTime = 0;
  let qualifying = null;
  for (const line of training.matchAll(/^(step:|validation_step:)[^\r\n]*/gm)) {
    if (line[1] === "step:") {
      if (/^step:\d+\/\d+[\t ]+train_loss:/.test(line[0])) completed += 1;
      continue;
    }
    if (!/[\t ]wall_clock_seconds:/.test(line[0])) {
      throw new Error("验证记录缺少累计 wall_clock_seconds。请使用带计时的训练脚本生成日志。");
    }
    const fields = /^validation_step:(\d+)\/(\d+)[\t ]+val_loss:[\t ]*(\S+)[\t ]+wall_clock_seconds:[\t ]*(\S+)[\t ]*$/.exec(line[0]);
    const [, step, planned, loss, elapsed] = fields ?? [];
    const score = Number(loss);
    const seconds = Number(elapsed);
    if (!fields || Number(step) <= lastStep || Number(step) !== completed ||
        !Number.isSafeInteger(Number(planned)) || Number(planned) < steps ||
        !numberPattern.test(loss) || !Number.isFinite(score) || score < 0 ||
        !numberPattern.test(elapsed) || !Number.isFinite(seconds) || seconds <= lastTime) {
      throw new Error("验证记录须按步递增，并记录有效的 val_loss 与累计 wall_clock_seconds。");
    }
    lastStep = Number(step);
    lastTime = seconds;
    if (!qualifying && score <= qualifyingLoss) qualifying = { score, wall_clock_seconds: seconds };
  }
  if (!lastStep) throw new Error("缺少 validation_step、val_loss 和 wall_clock_seconds 验证记录。");
  return { ...result, qualifying };
}

export function submissionDirectory(filename) {
  const match = filename.match(courseFilename);
  if (!match) throw new Error("请先完成日志校验。");
  return `submissions/${match[1]}/${match[2]}`;
}


export function parseSubmissionLog(filename, log, digest) {
  if (digest === archivedModelForgeLogSha256) {
    submissionDirectory(filename);
    return {
      title: "ModelForge 1B MoE 四卡从零训练",
      description: "课程基线归档片段，记录至第 23,000 步。公开 FineWeb 验证在第 19,000 步首次达标。",
      steps: 23000,
      baselineArchive: "ModelForge",
    };
  }
  const archivedOlmo = digest === archivedOlmoLogSha256;
  const result = parseCourseLog(filename, log, { requireTiming: !archivedOlmo });
  return archivedOlmo ? { ...result, baselineArchive: "OLMo" } : result;
}
