/**
 * 同目录附属文件（mmproj / 草稿）自动挂载匹配回归测试。
 * 运行：npm run test:aux
 */
import { applyAuxMountToProfile, draftSpecModeForAux, matchAuxSibling } from "../src/components/explore/vramFit";
import type { Profile } from "../src/types";

let pass = 0;
let fail = 0;
const failures: string[] = [];
declare const process: { exit(code: number): void };

function check(name: string, actual: unknown, expected: unknown): void {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a === e) {
    pass++;
  } else {
    fail++;
    failures.push(`${name}: 期望 ${e} 实际 ${a}`);
  }
}

function checkTrue(name: string, condition: boolean): void {
  check(name, condition, true);
}

const DIR = "E:\\models\\Muse-Glimmer-1.5-30B-EXL3-3.5bpw-DFlash2-GGUF";
const main = `${DIR}\\Muse-Glimmer-1.5-30B-EXL3-3.5bpw.gguf`;
const mmproj = `${DIR}\\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`;
const dflash = `${DIR}\\dflash-Muse-Glimmer-1.5-30B-EXL3-2.8bpw.gguf`;
const unrelated = `${DIR}\\mmproj-Llama-3-8B-INT4.gguf`;

check("draftSpecMode dflash", draftSpecModeForAux("dflash-Muse.gguf"), "dflash");
check("draftSpecMode dflash2", draftSpecModeForAux("dflash2-Muse.gguf"), "dflash");
check("draftSpecMode dspark", draftSpecModeForAux("dspark-Muse.gguf"), "dflash");
check("draftSpecMode mtp", draftSpecModeForAux("mtp-Qwen3.gguf"), "draft");
check("draftSpecMode draft", draftSpecModeForAux("draft-Qwen3.gguf"), "draft");
check("draftSpecMode main", draftSpecModeForAux("Muse-Glimmer.gguf"), null);

check("match mmproj ignores quant suffix", matchAuxSibling(main, [main, mmproj, dflash, unrelated], "mmproj"), mmproj);
check("match draft ignores quant suffix", matchAuxSibling(main, [main, mmproj, dflash, unrelated], "draft"), dflash);
check("match rejects unrelated", matchAuxSibling(main, [unrelated], "mmproj"), null);
check("match ignores non-aux", matchAuxSibling(main, [main], "draft"), null);
check("match picks longest prefix", matchAuxSibling(main, [dflash, `${DIR}\\dflash-Muse-Glimmer-1.5-30B-EXL3-3.5bpw.gguf`], "draft"), `${DIR}\\dflash-Muse-Glimmer-1.5-30B-EXL3-3.5bpw.gguf`);

const baseProfile = {
  id: "p1",
  name: "llama 均衡",
  description: "",
  host: "0.0.0.0",
  port: 9931,
  gpuLayers: 35,
  contextSize: 8192,
  threads: 8,
  parallel: 1,
  batchSize: 512,
  ubatchSize: 256,
  flashAttention: true,
  ncmoeLayers: 0,
  mtp: false,
  specDraftNMax: 3,
  specType: "none",
  cacheTypeK: "f32",
  cacheTypeV: "f32",
  jinja: true,
  reasoning: "auto",
  reasoningEffort: "auto",
  reasoningBudget: -1,
  noMmprojOffload: false,
  loadMode: "mmap",
  temperature: 0.7,
  topP: 0.9,
  minP: 0.05,
  topK: 40,
  seed: -1,
  extraArgs: "",
} as Profile;

const withMmproj = applyAuxMountToProfile(baseProfile, mmproj, "mmproj");
check("mount mmproj sets path", withMmproj.mmprojPath, mmproj);
check("mount mmproj keeps profile", applyAuxMountToProfile(withMmproj, unrelated, "mmproj").mmprojPath, mmproj);

const withDflash = applyAuxMountToProfile(baseProfile, dflash, "draft");
check("mount dflash sets path", withDflash.mtpDraftPath, dflash);
check("mount dflash sets specType", withDflash.specType, "dflash");
check("mount dflash sets nMax", withDflash.specDraftNMax, 4);
check("mount dflash clears mtp", withDflash.mtp, false);

const withDraft = applyAuxMountToProfile(baseProfile, `${DIR}\\draft-Muse-Glimmer-1.5-30B.gguf`, "draft");
check("mount draft sets specType", withDraft.specType, "draft");
check("mount draft keeps nMax", withDraft.specDraftNMax, 3);

const manual = { ...baseProfile, mtpDraftPath: "C:\\manual\\draft.gguf", specType: "draft" as const };
check("mount draft preserves manual", applyAuxMountToProfile(manual, dflash, "draft").mtpDraftPath, "C:\\manual\\draft.gguf");
const mtpProfile = { ...baseProfile, mtp: true, specType: "mtp" as const };
check("mount draft skips builtin mtp", applyAuxMountToProfile(mtpProfile, dflash, "draft").mtpDraftPath, undefined);

if (failures.length) {
  console.error("失败：\n" + failures.join("\n"));
  process.exit(1);
}
console.log(`✓ 附属文件自动挂载全部通过（${pass} 项）`);
