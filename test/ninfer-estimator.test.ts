/**
 * ninfer / KVMem 智能推荐回归测试：KVMem 256K 上下文、Host 分页、标准 ninfer 容量与显存不足回退。
 * 运行：npm run test:ninfer
 */
import type { GgufCapacity } from "../src/profileEstimator";
import { autoProfileName, buildAutoProfiles, engineKindOf, isBasaltEngine, pickBasaltEngine, pickNinferEngine, polystrataKindOf } from "../src/autoProfiles";
import { applyBasaltEstimate, estimateBasaltTiers } from "../src/basaltEstimator";
import { assessExploreFileVram, isMoeExploreModel } from "../src/components/explore/vramFit";
import { quantBadge } from "../src/components/explore/modelUtils";
import { applyNinferEstimate, estimateNinferTiers } from "../src/ninferEstimator";
import { applyPolystrataEstimate, estimatePolystrataTiers } from "../src/polystrataEstimator";
import type { Profile } from "../src/types";
import type { Translate } from "../src/hooks/types";
import { parseQuantization } from "../src/utils";

const fakeT = ((key: string, vars?: Record<string, string | number>) =>
  Object.entries(vars ?? {}).reduce((text, [name, value]) => text.replaceAll(`{${name}}`, String(value)), key)) as Translate;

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

/** 27B Qwen3.8 GSQ IQ3_S：64 层中 16 层全注意力、4 个 KV 头、256 维、256K 原生上下文 */
const swift: GgufCapacity = {
  blockCount: 64,
  attentionLayerCount: 16,
  headCountKv: 4,
  headDim: 256,
  contextLength: 262144,
  weightsBytes: 12_481_698_816,
};
const host = { vramMb: 16303, cpuThreads: 16, systemRamMb: 49152, nvfp4Supported: true };
const hostNoNvfp4 = { vramMb: 16303, cpuThreads: 16, systemRamMb: 49152, nvfp4Supported: false };
const base = { kvmemBudget: 36864, kvmemGenReserve: 16384, kvmemHostMib: 12288, kvCapacity: 65536, hostCacheMib: 6144 } as Profile;

{
  const tiers = estimateNinferTiers(swift, host, "ninfer_kvmem");
  check("KVMem 档位数量", tiers.length, 3);
  const [fast, balanced, quality] = tiers;
  check("KVMem 快速 64K", fast.contextSize, 65536);
  check("KVMem 快速 nvfp4", fast.kvDtype, "nvfp4");
  check("KVMem 快速生成预留 16K", fast.kvmemGenReserve, 16384);
  check("KVMem 快速历史预算 36864", fast.kvmemBudget, 36864);
  check("KVMem 均衡 128K", balanced.contextSize, 131072);
  check("KVMem 均衡 rk8v4", balanced.kvDtype, "rk8v4");
  check("KVMem 均衡生成预留 4096", balanced.kvmemGenReserve, 4096);
  check("KVMem 均衡历史预算 36864", balanced.kvmemBudget, 36864);
  check("KVMem 质量 256K", quality.contextSize, 262144);
  check("KVMem 质量 int8", quality.kvDtype, "int8");
  check("KVMem 质量生成预留 2048", quality.kvmemGenReserve, 2048);
  check("KVMem 质量历史预算 36864", quality.kvmemBudget, 36864);
  checkTrue("KVMem 质量档有 Host 分页", quality.hostKvMb > 0);
  checkTrue("KVMem 质量档 Host 配额不小于历史 KV", quality.kvmemHostMib >= quality.hostKvMb);
  checkTrue("KVMem 质量档显存不超预算", quality.totalMb <= quality.budgetMb);
  checkTrue("KVMem 质量档剩余显存给桌面", quality.budgetMb - quality.totalMb < 512);

  const applied = applyNinferEstimate(base, quality, "p1", "KVMem · 256K", "长上下文", "engine-kvmem");
  check("预设写入 256K", applied.contextSize, 262144);
  check("预设绑定 KVMem 引擎", applied.engineId, "engine-kvmem");
  check("预设写入历史预算", applied.kvmemBudget, quality.kvmemBudget);
  check("预设写入生成预留", applied.kvmemGenReserve, 2048);
  check("预设写入 Host 配额", applied.kvmemHostMib, quality.kvmemHostMib);
  check("KVMem 预设不使用 kv-capacity", applied.kvCapacity, undefined);
  check("预设写入质量档 int8", applied.kvDtype, "int8");
}

{
  const tiers = estimateNinferTiers(swift, host, "ninfer");
  check("NInfer 档位数量", tiers.length, 3);
  const [fast, balanced, quality] = tiers;
  check("NInfer 快速 64K", fast.contextSize, 65536);
  check("NInfer 快速用低精度", fast.kvDtype, "nvfp4");
  check("NInfer 均衡 rk8v4", balanced.kvDtype, "rk8v4");
  check("NInfer 均衡 64K（受显存限制）", balanced.contextSize, 65536);
  check("NInfer 质量 int8", quality.kvDtype, "int8");
  checkTrue("NInfer 质量档不超过原生上下文", quality.contextSize <= 262144);
  check("NInfer 容量等于上下文", quality.kvCapacity, quality.contextSize);
  check("NInfer 不写 Host 分页", quality.hostKvMb, 0);
  checkTrue("NInfer 质量档显存不超预算", quality.totalMb <= quality.budgetMb);

  const applied = applyNinferEstimate(base, quality, "p2", "NInfer · 51K", "全量驻留", "engine-ninfer");
  check("NInfer 预设写入容量", applied.kvCapacity, quality.contextSize);
  check("NInfer 预设保留原有 KVMem 字段", applied.kvmemBudget, 36864);
  check("NInfer 预设写入质量档精度", applied.kvDtype, "int8");
}

{
  const tiers = estimateNinferTiers(swift, hostNoNvfp4, "ninfer_kvmem");
  check("无 nvfp4 档位数量", tiers.length, 3);
  check("无 nvfp4 快速退回 rk4v4", tiers[0].kvDtype, "rk4v4");
  check("无 nvfp4 均衡仍为 rk8v4", tiers[1].kvDtype, "rk8v4");
  check("无 nvfp4 质量为 int8", tiers[2].kvDtype, "int8");
  const plain = estimateNinferTiers(swift, hostNoNvfp4, "ninfer");
  check("无 nvfp4 标准 NInfer 快速退回 rk4v4", plain[0].kvDtype, "rk4v4");
  check("无 nvfp4 标准 NInfer 均衡仍为 rk8v4", plain[1].kvDtype, "rk8v4");
  check("无 nvfp4 标准 NInfer 质量为 int8", plain[2].kvDtype, "int8");
}

{
  const tiers = estimateNinferTiers(swift, { vramMb: 32768, cpuThreads: 16, systemRamMb: 49152, nvfp4Supported: true }, "ninfer");
  const [fast, balanced, quality] = tiers;
  check("宽显存 NInfer 快速 64K nvfp4", `${fast.contextSize}/${fast.kvDtype}`, "65536/nvfp4");
  check("宽显存 NInfer 均衡 128K rk8v4", `${balanced.contextSize}/${balanced.kvDtype}`, "131072/rk8v4");
  check("宽显存 NInfer 质量 bf16 256K", `${quality.contextSize}/${quality.kvDtype}`, "262144/bf16");
}

{
  const bigVram = { vramMb: 32768, cpuThreads: 16, systemRamMb: 49152, nvfp4Supported: true };
  const tiers = estimateNinferTiers(swift, bigVram, "ninfer_kvmem");
  const quality = tiers.find((tier) => tier.tier === "quality");
  check("显存宽裕质量档用 bf16", quality?.kvDtype, "bf16");
  check("bf16 档预算保持默认", quality?.kvmemBudget, 36864);
  check("bf16 档上下文 256K", quality?.contextSize, 262144);
}

{
  const tight = estimateNinferTiers(swift, { vramMb: 15000, cpuThreads: 16, systemRamMb: 49152 }, "ninfer_kvmem");
  check("显存压力下过紧的档位被剔除", tight.length, 2);
  const tightQuality = tight.find((tier) => tier.tier === "quality");
  checkTrue("显存压力下仍保留质量档", Boolean(tightQuality));
  checkTrue("显存压力下历史预算低于 36864", (tightQuality?.kvmemBudget ?? 0) < 36864);
  check("显存压力下历史预算按 64 对齐", (tightQuality?.kvmemBudget ?? 0) % 64, 0);
  check("显存放不下权重时返回空", estimateNinferTiers(swift, { vramMb: 8192, cpuThreads: 8, systemRamMb: 32768 }, "ninfer_kvmem"), []);
  check("元数据缺失返回空", estimateNinferTiers({ ...swift, headCountKv: 0 }, host, "ninfer"), []);
}

{
  const both = [
    { id: "e-kvmem", name: "Kvmem-19-rc1", path: "E:\\AI\\kvmem\\ninfer-kvmem-server.exe", engineType: "ninfer_kvmem" },
    { id: "e-ninfer", name: "NInfer", path: "E:\\AI\\ninfer-run\\engine\\ninfer-serve.exe", engineType: "ninfer" },
  ] as never[];
  check("双引擎优先 KVMem", pickNinferEngine(both)?.engine.id, "e-kvmem");
  check("仅标准引擎用 ninfer", pickNinferEngine(both.slice(1))?.kind, "ninfer");
  check("仅 KVMem 引擎用 kvmem", pickNinferEngine(both.slice(0, 1))?.kind, "ninfer_kvmem");
  check("无引擎返回空", pickNinferEngine([]), null);

  const hw = { vramMb: 16303, cpuThreads: 16, systemRamMb: 49152, nvfp4Supported: true };
  const auto = buildAutoProfiles(swift, hw, fakeT, { isNinfer: true, engines: both as never });
  checkTrue("入库智能推荐生成三档", auto?.profiles.length === 3);
  check("入库智能推荐绑定 KVMem 引擎", auto?.profiles[0].engineId, "e-kvmem");
  check("入库智能推荐默认指向均衡档", auto?.defaultProfileId, auto?.profiles[1].id);
  checkTrue("GGUF 入库智能推荐可用", Boolean(buildAutoProfiles(swift, hw, fakeT, { isNinfer: false })));
  check("无引擎 ninfer 入库退回空（由调用方兜底）", buildAutoProfiles(swift, hw, fakeT, { isNinfer: true, engines: [] }), null);
  check("无显存入库退回空", buildAutoProfiles(swift, { ...hw, vramMb: 0 }, fakeT, { isNinfer: false }), null);
}

// 社区探索文件列表实时可跑性标注
{
  const hw8g = { vramTotalMb: 8192, systemRamMb: 32768, gpuName: "RTX 4060" };
  const hw16g = { vramTotalMb: 16303, systemRamMb: 49152, gpuName: "RTX 5070 Ti" };
  const gib = 1024 * 1024 * 1024;
  check("社区文件忽略 README 等非模型文件", assessExploreFileVram({ name: "README.md", sizeBytes: 4096 }, null, hw8g, null, fakeT), null);
  check("社区文件忽略 mmproj 视觉投影", assessExploreFileVram({ name: "mmproj-BF16.gguf", sizeBytes: 1.2 * gib }, null, hw8g, null, fakeT), null);
  check("8G 显卡跑 4.5GB 模型判定 fit", assessExploreFileVram({ name: "qwen3-8b-Q4_K_M.gguf", sizeBytes: 4.5 * gib }, null, hw8g, null, fakeT)?.level, "fit");
  check("8G 显卡跑 5.8GB 模型判定 tight", assessExploreFileVram({ name: "qwen3-9b-Q4_K_M.gguf", sizeBytes: 5.8 * gib }, null, hw8g, null, fakeT)?.level, "tight");
  check("8G 显卡跑 7.2GB GGUF 判定 partial", assessExploreFileVram({ name: "qwen3-14b-IQ3_M.gguf", sizeBytes: 7.2 * gib }, null, hw8g, null, fakeT)?.level, "partial");
  check("16G 显卡跑 14.5GB GGUF 判定 partial", assessExploreFileVram({ name: "qwen3.8-27b-Q4_XS.gguf", sizeBytes: 14.5 * gib }, null, hw16g, null, fakeT)?.level, "partial");
  check("16G 显卡跑 18.3GB GGUF 判定 exceed", assessExploreFileVram({ name: "qwen3.8-27b-Q5_K_M.gguf", sizeBytes: 18.3 * gib }, null, hw16g, null, fakeT)?.level, "exceed");
  check("16G 显卡跑 27.1GB GGUF 判定 exceed", assessExploreFileVram({ name: "qwen3.8-27b-Q8_0.gguf", sizeBytes: 27.1 * gib }, null, hw16g, null, fakeT)?.level, "exceed");
  check("16G 显卡跑 17GB NInfer 判定 exceed", assessExploreFileVram({ name: "qwen3-27b.ninfer", sizeBytes: 17 * gib }, null, hw16g, null, fakeT)?.level, "exceed");

  const shards = [
    { name: "sub/Qwen3-32B-Q4_K_M-00001-of-00004.gguf", sizeBytes: 3.9 * gib },
    { name: "sub/Qwen3-32B-Q4_K_M-00002-of-00004.gguf", sizeBytes: 3.9 * gib },
    { name: "sub/Qwen3-32B-Q4_K_M-00003-of-00004.gguf", sizeBytes: 3.9 * gib },
    { name: "sub/Qwen3-32B-Q4_K_M-00004-of-00004.gguf", sizeBytes: 3.8 * gib },
  ];
  const splitEval = assessExploreFileVram(shards[0], shards, hw16g, null, fakeT);
  check("分卷 GGUF 自动累加整组体积（15.5GB 在 16G 显存判定 partial）", splitEval?.level, "partial");
  const bigShards = shards.map((s) => ({ ...s, sizeBytes: 4.8 * gib }));
  check("分卷 GGUF 超限（19.2GB 在 16G 显存判定 exceed）", assessExploreFileVram(bigShards[0], bigShards, hw16g, null, fakeT)?.level, "exceed");
  check("分卷数量识别为 4", splitEval?.splitTotal, 4);
  checkTrue("无硬件显存时退回兼容估算", assessExploreFileVram({ name: "small-Q4.gguf", sizeBytes: 3 * gib }, null, null, null, fakeT) !== null);

  // 35B-A3B MoE 社区探索显存评估、MTP 草稿过滤与 IQ 量化徽章回归测试
  checkTrue("识别 Qwen4-35B-A3B 为 MoE", isMoeExploreModel("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"));
  checkTrue("识别 26B-A4B 为 MoE", isMoeExploreModel("gemma-4-26B-A4B-it-Q4_K_M.gguf"));
  check("27B 稠密模型不误判为 MoE", isMoeExploreModel("qwen3.8-27b-Q5_K_M.gguf"), false);
  check("独立附属 MTP 草稿文件跳过显存评估", assessExploreFileVram({ name: "mtp-Qwen4-35B-A3B-Q8_0.gguf", sizeBytes: 1.87 * gib }, null, hw16g, null, fakeT, "unsloth/Qwen4-35B-A3B-GGUF"), null);
  check("独立 dSpark 草稿文件跳过显存评估", assessExploreFileVram({ name: "dspark-Inkling-2-Mini-Q8_0.gguf", sizeBytes: 1.2 * gib }, null, hw16g, null, fakeT), null);

  const q4MoeShards = [
    { name: "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", sizeBytes: 11.2 * gib },
    { name: "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", sizeBytes: 11.1 * gib },
  ];
  const moeQ4Eval = assessExploreFileVram(q4MoeShards[0], q4MoeShards, hw16g, null, fakeT, "unsloth/Qwen4-35B-A3B-GGUF");
  check("16G 显存 + 48G 内存跑 22.3GB 35B-A3B Q4 判定 partial（MoE 混合可跑）", moeQ4Eval?.level, "partial");
  check("35B-A3B Q4 使用 MoE 专属标签", moeQ4Eval?.label, "explore.vramMoePartial");

  const q1MoeShards = [
    { name: "Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf", sizeBytes: 10.1 * gib },
    { name: "Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf", sizeBytes: 10.7 * gib },
  ];
  check("16G 显存跑 20.8GB 35B-A3B IQ1_M 判定 partial", assessExploreFileVram(q1MoeShards[0], q1MoeShards, hw16g, null, fakeT, "unsloth/Qwen4-35B-A3B-GGUF")?.level, "partial");

  const q8MoeShards = [
    { name: "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", sizeBytes: 35.6 * gib },
    { name: "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", sizeBytes: 20.3 * gib },
  ];
  check("16G 显存跑 55.9GB 35B-A3B Q8_0 仍判定 exceed", assessExploreFileVram(q8MoeShards[0], q8MoeShards, hw16g, null, fakeT, "unsloth/Qwen4-35B-A3B-GGUF")?.level, "exceed");

  check("quantBadge 完整提取 IQ1_M", quantBadge("Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf"), "IQ1_M");
  check("quantBadge 完整提取 IQ1_S", quantBadge("Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"), "IQ1_S");
  check("quantBadge 完整提取 Q4_K_M", quantBadge("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"), "Q4_K_M");
}

// PolyStrata 识别保护与智能推荐测试
{
  const polyOrig = { id: "e-poly", name: "PolyStrata", path: "E:\\AI\\polystrata\\terminal\\engine-poly\\strata-poly.exe", engineType: "polystrata" as const };
  const polyKv = { id: "e-poly-kv", name: "KVMem PolyStrata", path: "D:\\kvmem\\workers\\polystrata\\strata-poly.exe", engineType: "polystrata_kvmem" as const };
  const polyKvLegacy = { id: "e-poly-kv-old", name: "KVMem PolyStrata", path: "D:\\kvmem\\workers\\polystrata\\strata-poly.exe" };
  check("polystrata 不被 engineKindOf 误判为 ninfer", engineKindOf(polyOrig), null);
  check("polystrata_kvmem 不被 engineKindOf 误判为 ninfer_kvmem", engineKindOf(polyKv), null);
  check("无 engineType 的 KVMem PolyStrata 也不被误判为 ninfer_kvmem", engineKindOf(polyKvLegacy), null);
  check("pickNinferEngine 跳过所有 PolyStrata 引擎", pickNinferEngine([polyOrig, polyKv, polyKvLegacy]), null);
  check("polystrataKindOf 识别原版", polystrataKindOf(polyOrig), "polystrata");
  check("polystrataKindOf 识别 KVMem 版", polystrataKindOf(polyKvLegacy), "polystrata_kvmem");

  // Qwen4-35B-A3B UD-Q4_K_M（约 22.3GB）在 16GB 显存 + 16 线程上的推荐
  const qwen4: GgufCapacity = {
    blockCount: 40,
    attentionLayerCount: 10,
    headCountKv: 2,
    headDim: 256,
    contextLength: 262144,
    weightsBytes: 22_300_000_000,
  };
  const polyTiers = estimatePolystrataTiers(qwen4, host, "polystrata");
  check("PolyStrata 生成 3 档预设", polyTiers.length, 3);
  const [pFast, pBal, pQual] = polyTiers;
  check("PolyStrata 快速 64K", pFast.contextSize, 65536);
  check("PolyStrata 均衡 128K", pBal.contextSize, 131072);
  check("PolyStrata 质量 256K", pQual.contextSize, 262144);
  check("PolyStrata 16G 显存预留 768 MiB", pBal.vramReserveMib, 768);
  check("PolyStrata 16 线程推荐 12 线程", pBal.threads, 12);
  check("PolyStrata 卸载场景均衡档启用 cache-bias 0.5", pBal.polyCacheBias, 0.5);
  check("PolyStrata 卸载场景均衡档启用 tail-skip 4", pBal.polyTailSkip, 4);
  check("PolyStrata 卸载场景均衡档启用 defer-rank 4", pBal.polyDeferRank, 4);
  check("PolyStrata 卸载场景质量档默认也启用 cache-bias 0.5", pQual.polyCacheBias, 0.5);
  check("PolyStrata 卸载场景质量档默认也启用 tail-skip 4", pQual.polyTailSkip, 4);
  check("PolyStrata 卸载场景质量档默认也启用 defer-rank 4", pQual.polyDeferRank, 4);

  // 关闭专家调度加速（严格无损模式）
  const losslessTiers = estimatePolystrataTiers(qwen4, host, "polystrata", { enabled: false });
  check("无损模式均衡档 cache-bias 为 0", losslessTiers[1]?.polyCacheBias, 0);
  check("无损模式均衡档 tail-skip 为 0", losslessTiers[1]?.polyTailSkip, 0);
  check("无损模式质量档 defer-rank 为 -1", losslessTiers[2]?.polyDeferRank, -1);

  // 自定义专家加速参数透传
  const customTiers = estimatePolystrataTiers(qwen4, host, "polystrata", {
    enabled: true,
    cacheBias: 0.8,
    tailSkip: 6,
    deferRank: 5,
  });
  check("自定义 cache-bias 透传", customTiers[2]?.polyCacheBias, 0.8);
  check("自定义 tail-skip 透传", customTiers[2]?.polyTailSkip, 6);
  check("自定义 defer-rank 透传", customTiers[2]?.polyDeferRank, 5);

  check("autoProfileName: Poly 质量", autoProfileName("polystrata", "质量"), "Poly 质量");
  check("autoProfileName: Poly Kvmem 质量", autoProfileName("polystrata_kvmem", "质量"), "Poly Kvmem 质量");
  check("autoProfileName: Kvmem 质量", autoProfileName("ninfer_kvmem", "质量"), "Kvmem 质量");
  check("autoProfileName: Ninfer 质量", autoProfileName("ninfer", "质量"), "Ninfer 质量");
  check("autoProfileName: llama 质量", autoProfileName("llamacpp", "质量"), "llama 质量");

  const applied = applyPolystrataEstimate(
    { ...base, polyKvOffload: "basinkv", polyKvResident: 4096 },
    pBal,
    "p-poly-bal",
    autoProfileName("polystrata", "均衡"),
    "desc",
    polyOrig.id,
  );
  check("applyPolystrataEstimate 绑定 PolyStrata engineId", applied.engineId, polyOrig.id);
  check("applyPolystrataEstimate 启用内置 MTP", applied.specType, "mtp");
  check("applyPolystrataEstimate expertProfilePath 留空自动托管", applied.expertProfilePath, undefined);
  check("applyPolystrataEstimate 重置 polyKvOffload 为 off", applied.polyKvOffload, "off");
  check("applyPolystrataEstimate 清空 polyKvResident", applied.polyKvResident, undefined);
  check("applyPolystrataEstimate 清空 extraArgs", applied.extraArgs, "");

  // 32GB 大显存全常驻场景：不需要有损专家跳过
  const bigHost = { vramMb: 32768, cpuThreads: 16, systemRamMb: 65536 };
  const fullTiers = estimatePolystrataTiers(qwen4, bigHost, "polystrata");
  checkTrue("32G 显存均衡档全权重常驻", fullTiers[1]?.fullyResident === true);
  check("全常驻时 cache-bias 为 0", fullTiers[1]?.polyCacheBias, 0);
  check("全常驻时 tail-skip 为 0", fullTiers[1]?.polyTailSkip, 0);

  // KVMem PolyStrata v0.20.poly2：6GB+ 极速档 (16K/2K, P=1024/512, MTP=3, 8K 思考) & 质量档 (32K/4K + 8K+8K 首尾保留 + CacheMin=2048 + 3 会话 + 16K 思考) 回归
  const host6g = { vramMb: 6000, cpuThreads: 12, systemRamMb: 32768 };
  const kv6gTiers = estimatePolystrataTiers(qwen4, host6g, "polystrata_kvmem");
  check("KVMem Poly 6GB 生成 3 档预设", kv6gTiers.length, 3);
  check("KVMem Poly 6GB 极速档 256K 上下文", kv6gTiers[0]?.contextSize, 262144);
  check("KVMem Poly 6GB 极速档 Q8_0 KV", kv6gTiers[0]?.kvDtype, "q8_0");
  check("KVMem Poly 6GB 极速档 16K/2K", `${kv6gTiers[0]?.kvmemBudget}/${kv6gTiers[0]?.kvmemGenReserve}`, "16384/2048");
  check("KVMem Poly 6GB 极速档 Prefill=512", kv6gTiers[0]?.prefillChunk, 512);
  check("KVMem Poly 6GB 极速档 Host=8 GiB", kv6gTiers[0]?.kvmemHostMib, 8192);
  check("KVMem Poly 6GB 极速档自动前缀 (0)", kv6gTiers[0]?.kvmemSinkTokens, 0);
  check("KVMem Poly 6GB 均衡(质量)档 32K/4K", `${kv6gTiers[1]?.kvmemBudget}/${kv6gTiers[1]?.kvmemGenReserve}`, "32768/4096");
  check("KVMem Poly 6GB 均衡(质量)档 8K+8K 首尾保留", `${kv6gTiers[1]?.kvmemSinkTokens}/${kv6gTiers[1]?.kvmemRecentTokens}`, "8192/8192");

  const kv16gTiers = estimatePolystrataTiers(qwen4, host, "polystrata_kvmem");
  check("KVMem Poly 16GB 极速档 Prefill=1024", kv16gTiers[0]?.prefillChunk, 1024);
  check("KVMem Poly 16GB 极速档 Host=12 GiB", kv16gTiers[0]?.kvmemHostMib, 12288);
  check("KVMem Poly 16GB 极速档 MTP=3", kv16gTiers[0]?.draftTokens, 3);
  check("KVMem Poly 16GB 极速档开启专家调度加速", `${kv16gTiers[0]?.polyCacheBias}/${kv16gTiers[0]?.polyTailSkip}/${kv16gTiers[0]?.polyDeferRank}`, "0.5/4/4");
  check("KVMem Poly 16GB 均衡档 MTP=3 + 专家加速", `${kv16gTiers[1]?.draftTokens}/${kv16gTiers[1]?.polyCacheBias}/${kv16gTiers[1]?.polyTailSkip}/${kv16gTiers[1]?.polyDeferRank}`, "3/0.5/4/4");
  check("KVMem Poly 16GB 质量档 F16 KV + 8K+8K 首尾 + Prefill=2048", `${kv16gTiers[2]?.kvDtype}/${kv16gTiers[2]?.kvmemSinkTokens}/${kv16gTiers[2]?.kvmemRecentTokens}/${kv16gTiers[2]?.prefillChunk}`, "f16/8192/8192/2048");
  check("KVMem Poly 16GB 质量档关闭专家跳过（严格无损）", `${kv16gTiers[2]?.polyCacheBias}/${kv16gTiers[2]?.polyTailSkip}/${kv16gTiers[2]?.polyDeferRank}`, "0/0/-1");

  const kv16gLossless = estimatePolystrataTiers(qwen4, host, "polystrata_kvmem", { enabled: false });
  check("KVMem Poly 关闭加速开关时快速档严格无损", `${kv16gLossless[0]?.polyCacheBias}/${kv16gLossless[0]?.polyTailSkip}/${kv16gLossless[0]?.polyDeferRank}`, "0/0/-1");
  check("KVMem Poly 关闭加速开关时均衡档严格无损", `${kv16gLossless[1]?.polyCacheBias}/${kv16gLossless[1]?.polyTailSkip}/${kv16gLossless[1]?.polyDeferRank}`, "0/0/-1");

  const kv32gFull = estimatePolystrataTiers(qwen4, bigHost, "polystrata_kvmem");
  checkTrue("KVMem Poly 32G 显存全权重常驻", kv32gFull[0]?.fullyResident === true);
  check("KVMem Poly 全常驻自动关闭专家跳过", `${kv32gFull[0]?.polyCacheBias}/${kv32gFull[0]?.polyTailSkip}/${kv32gFull[0]?.polyDeferRank}`, "0/0/-1");

  const appliedKvSpeed = applyPolystrataEstimate(
    { ...base, host: "0.0.0.0" },
    kv16gTiers[0],
    "p-poly-kv-speed",
    autoProfileName("polystrata_kvmem", "快速"),
    "desc",
    polyKv.id,
  );
  check("KVMem Poly 无 API Key 自动回环 127.0.0.1", appliedKvSpeed.host, "127.0.0.1");
  check("KVMem Poly 极速档默认输出上限 0 (不限)", appliedKvSpeed.defaultMaxTokens, 0);
  check("KVMem Poly 极速档保留会话 2", appliedKvSpeed.kvmemSessions, 2);
  check("KVMem Poly 极速档不固定 sink/recent", `${appliedKvSpeed.kvmemSinkTokens}/${appliedKvSpeed.kvmemRecentTokens}`, "undefined/undefined");
  check("KVMem Poly 极速档写入 8K 思考预算", appliedKvSpeed.reasoningBudget, 8192);
  check("KVMem Poly 极速档写入专家加速参数", `${appliedKvSpeed.polyCacheBias}/${appliedKvSpeed.polyTailSkip}/${appliedKvSpeed.polyDeferRank}`, "0.5/4/4");
  check("KVMem Poly 极速档写入 MTP=3", appliedKvSpeed.draftTokens, 3);

  const appliedKvQuality = applyPolystrataEstimate(
    { ...base, host: "0.0.0.0", apiKey: "secret-key" },
    kv16gTiers[1],
    "p-poly-kv-qual",
    autoProfileName("polystrata_kvmem", "均衡"),
    "desc",
    polyKv.id,
  );
  check("KVMem Poly 有 API Key 保留原 host", appliedKvQuality.host, "0.0.0.0");
  check("KVMem Poly 均衡/质量档写入 8K+8K 首尾、2048 缓存门槛、3 会话与 16K 思考预算", `${appliedKvQuality.kvmemSinkTokens}/${appliedKvQuality.kvmemRecentTokens}/${appliedKvQuality.kvmemCacheMinTokens}/${appliedKvQuality.kvmemSessions}/${appliedKvQuality.reasoningBudget}`, "8192/8192/2048/3/16384");
}

/* ============ Basalt 引擎识别与 3 档估算回归 ============ */
{
  const basaltEng = { id: "e-basalt", name: "Basalt", path: "E:\\AI\\basalt\\bin\\basalt.exe", engineType: "basalt" as const };
  const llamaEng = { id: "e-llama", name: "llama.cpp", path: "E:\\AI\\llama\\llama-server.exe", engineType: "llamacpp" as const };
  check("isBasaltEngine 识别 basalt", isBasaltEngine(basaltEng), true);
  check("engineKindOf 排除 basalt", engineKindOf(basaltEng), null);
  check("pickBasaltEngine 选中 basalt", pickBasaltEngine([llamaEng, basaltEng])?.id, basaltEng.id);
  check("autoProfileName: Basalt 均衡", autoProfileName("basalt", "均衡"), "Basalt 均衡");

  const GIB = 1024 * 1024 * 1024;
  // 官方 Qwen4-35B-A3B-NVFP4.basalt：活跃权重 ~20.4 GiB，IQ4_NL PLE 表 ~10.73 GiB
  const qwen4Basalt: GgufCapacity = {
    blockCount: 40,
    attentionLayerCount: 10,
    headCountKv: 2,
    headDim: 256,
    contextLength: 262144,
    weightsBytes: Math.round(20.4 * GIB),
    pleTableBytes: 11_520_258_048,
  };
  const tiers16g = estimateBasaltTiers(qwen4Basalt, { vramMb: 16384, cpuThreads: 16, systemRamMb: 49152 });
  check("Basalt 16G 生成 3 档", tiers16g.length, 3);
  check("Basalt 16G 快速档满血 256K 弹性 KV", tiers16g[0]?.contextSize, 262144);
  check("Basalt 16G 快速档关闭静态 kv-resident（弹性 KV）", tiers16g[0]?.basaltKvResident, undefined);
  check("Basalt 16G 快速档显存预留 900 MiB", tiers16g[0]?.vramReserveMib, 900);
  check("Basalt 16G 均衡档满血 256K 弹性 KV", tiers16g[1]?.contextSize, 262144);
  check("Basalt 16G 均衡档关闭静态 kv-resident（弹性 KV）", tiers16g[1]?.basaltKvResident, undefined);
  check("Basalt 16G 均衡档 KV 为 int8", tiers16g[1]?.kvDtype, "int8");
  check("Basalt 16G 均衡档显存预留 1050 MiB", tiers16g[1]?.vramReserveMib, 1050);
  check("Basalt 16G 质量档满血 256K 弹性 KV", tiers16g[2]?.contextSize, 262144);
  check("Basalt 16G 质量档 KV 为 fp16 无量化", tiers16g[2]?.kvDtype, "fp16");
  check("Basalt 16G 质量档关闭静态 kv-resident（弹性 KV）", tiers16g[2]?.basaltKvResident, undefined);
  check("Basalt 16G 默认开启 fit-max-tokens", tiers16g[1]?.basaltFitMaxTokens, true);
  check("Basalt 16G 默认关闭显式 resident-experts（交给引擎自动管理）", tiers16g[1]?.basaltResidentExperts, false);
  check("Basalt 默认 PLE 行缓存为 0（不覆写引擎默认）", tiers16g[1]?.basaltPleRowCache, 0);
  check("Basalt 48G 内存 + NVFP4(10.7G PLE) 自动开启 ple-io ram", tiers16g[1]?.basaltPleIo, "ram");
  check("Basalt 默认自动管理内存专家预算（不硬限制 12 GiB）", tiers16g[1]?.basaltResidentBudgetGib, undefined);
  check("Basalt 8C/16T + 16G 显存智能推荐 6 工作线程", tiers16g[1]?.basaltPoolWorkers, 6);

  // 大体积 BF16 PLE 表（~38.15 GiB，如 Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt）
  const qwen4Bf16Ple: GgufCapacity = {
    ...qwen4Basalt,
    weightsBytes: Math.round(17.5 * GIB),
    pleTableBytes: 40_960_917_504,
  };
  const tiers16g48Bf16 = estimateBasaltTiers(qwen4Bf16Ple, { vramMb: 16384, cpuThreads: 16, systemRamMb: 49152 });
  check("Basalt 48G 内存 + BF16(38.1G PLE) 保持 ple-io auto（避免爆内存启动失败）", tiers16g48Bf16[1]?.basaltPleIo, "auto");
  const tiers32g64Bf16 = estimateBasaltTiers(qwen4Bf16Ple, { vramMb: 32768, cpuThreads: 16, systemRamMb: 65536 });
  check("Basalt 32G 显存全驻留 + 64G 内存 + BF16(38.1G PLE) 自动开启 ple-io ram", tiers32g64Bf16[1]?.basaltPleIo, "ram");
  const tiers16g96Bf16 = estimateBasaltTiers(qwen4Bf16Ple, { vramMb: 16384, cpuThreads: 16, systemRamMb: 98304 });
  check("Basalt 96G 内存 + BF16(38.1G PLE) 自动开启 ple-io ram", tiers16g96Bf16[1]?.basaltPleIo, "ram");

  // MXFP8 8-bit 包：活跃权重 ~36.7 GiB + Q8_0 PLE ~20.3 GiB
  const qwen4Mxfp8: GgufCapacity = {
    ...qwen4Basalt,
    weightsBytes: Math.round(36.7 * GIB),
    pleTableBytes: Math.round(20.3 * GIB),
  };
  const tiers16g48Mxfp8 = estimateBasaltTiers(qwen4Mxfp8, { vramMb: 16384, cpuThreads: 16, systemRamMb: 49152 });
  check("Basalt 16G 显存 + 48G 内存 + MXFP8(溢出22G+PLE20G) 保持 auto（防挤占专家内存）", tiers16g48Mxfp8[1]?.basaltPleIo, "auto");
  const tiers32g48Mxfp8 = estimateBasaltTiers(qwen4Mxfp8, { vramMb: 32768, cpuThreads: 16, systemRamMb: 49152 });
  check("Basalt 32G 显存 + 48G 内存 + MXFP8(少量溢出+PLE20G) 自动开启 ple-io ram", tiers32g48Mxfp8[1]?.basaltPleIo, "ram");

  // 32G 内存区分显存：16G 显存有专家溢出保持 auto；32G 显存全驻留可开 ram
  const tiers16g32ram = estimateBasaltTiers(qwen4Basalt, { vramMb: 16384, cpuThreads: 16, systemRamMb: 32768 });
  check("Basalt 16G 显存 + 32G 内存 + NVFP4 保持 ple-io auto（避免爆内存）", tiers16g32ram[1]?.basaltPleIo, "auto");
  check("Basalt 32G 内存不限 resident-budget-gib", tiers16g32ram[1]?.basaltResidentBudgetGib, undefined);
  const tiers32g32ram = estimateBasaltTiers(qwen4Basalt, { vramMb: 32768, cpuThreads: 16, systemRamMb: 32768 });
  check("Basalt 32G 显存全驻留 + 32G 内存 + NVFP4(10.7G PLE) 自动开启 ple-io ram", tiers32g32ram[1]?.basaltPleIo, "ram");

  // 无 PLE 表或未知 PLE 表体积时始终保持 auto
  const noPleBasalt: GgufCapacity = { ...qwen4Basalt, pleTableBytes: 0 };
  const unknownPleBasalt: GgufCapacity = { ...qwen4Basalt, pleTableBytes: undefined };
  check("Basalt 无 PLE 表模型保持 auto", estimateBasaltTiers(noPleBasalt, { vramMb: 32768, cpuThreads: 16, systemRamMb: 65536 })[1]?.basaltPleIo, "auto");
  check("Basalt 未知 PLE 表大小时保守保持 auto", estimateBasaltTiers(unknownPleBasalt, { vramMb: 32768, cpuThreads: 16, systemRamMb: 65536 })[1]?.basaltPleIo, "auto");

  const tiers32g = estimateBasaltTiers(qwen4Basalt, { vramMb: 32768, cpuThreads: 16, systemRamMb: 65536 });
  check("Basalt 32G 大卡快速档显存预留 700 MiB", tiers32g[0]?.vramReserveMib, 700);
  check("Basalt 32G 大卡均衡档显存预留 900 MiB", tiers32g[1]?.vramReserveMib, 900);
  check("Basalt 32G 大卡 + 64G 内存全显存驻留时不限制 budget 与 workers", tiers32g[1]?.basaltResidentBudgetGib, undefined);
  check("Basalt 32G 大卡全显存驻留时不限制 pool-workers", tiers32g[1]?.basaltPoolWorkers, undefined);

  const built = buildAutoProfiles(
    qwen4Basalt,
    { vramMb: 16384, cpuThreads: 16, systemRamMb: 49152 },
    fakeT,
    {
      engines: [llamaEng, basaltEng],
      isNinfer: false,
      isBasalt: true,
    },
  );
  check("buildAutoProfiles(isBasalt) 生成 3 组预设", built?.profiles.length, 3);
  check("buildAutoProfiles(isBasalt) 绑定 basalt 引擎", built?.profiles[1]?.engineId, basaltEng.id);
  check("buildAutoProfiles(isBasalt) 默认开启 auto drafter", built?.profiles[1]?.basaltDrafter, "auto");
  check("buildAutoProfiles(isBasalt) NVFP4+48G 内存写入 basaltPleIo=ram", built?.profiles[1]?.basaltPleIo, "ram");
  check("buildAutoProfiles(isBasalt) 默认不硬限 basaltResidentBudgetGib", built?.profiles[1]?.basaltResidentBudgetGib, undefined);
  check("buildAutoProfiles(isBasalt) 16T CPU 写入 basaltPoolWorkers=6", built?.profiles[1]?.basaltPoolWorkers, 6);

  const appliedBasalt = applyBasaltEstimate(
    base,
    tiers16g[1],
    "p-basalt-bal",
    autoProfileName("basalt", "均衡"),
    "desc",
    basaltEng.id,
  );
  check("applyBasaltEstimate 设置 basaltVision dynamic", appliedBasalt.basaltVision, "dynamic");
  check("applyBasaltEstimate 默认开启 basaltMediaCache", appliedBasalt.basaltMediaCache, true);
  check("applyBasaltEstimate 设置 kvDtype int8", appliedBasalt.kvDtype, "int8");
  check("applyBasaltEstimate 设置 basaltPleIo ram", appliedBasalt.basaltPleIo, "ram");
  check("applyBasaltEstimate 设置 basaltResidentExperts false", appliedBasalt.basaltResidentExperts, false);
  check("applyBasaltEstimate 设置 basaltPleRowCache 0", appliedBasalt.basaltPleRowCache, 0);

  // ===== Muse Glimmer 1.5（稠密 30B）：官方推荐 int8 KV / 256K 上下文 / DFlash 2 / dynamic 视觉 =====
  // NVFP4 包：文本 14.6 GiB + 草稿器 1.74 GiB = 16.34 GiB（视觉塔不计显存）；39 层窗口 + 13 层全局
  const museNvfp4: GgufCapacity = {
    blockCount: 52,
    attentionLayerCount: 13,
    headCountKv: 2,
    headDim: 128,
    contextLength: 1048576,
    weightsBytes: Math.round(16.34 * GIB),
    drafterBytes: Math.round(1.74 * GIB),
    pleTableBytes: 0,
    architecture: "Muse Glimmer",
    slidingLayerCount: 39,
    slidingWindowSize: 2048,
  };
  const muse24g = estimateBasaltTiers(museNvfp4, { vramMb: 24576, vramFreeMb: 23000, cpuThreads: 16, systemRamMb: 49152 });
  check("Muse 24G NVFP4 生成 3 档", muse24g.length, 3);
  check("Muse 24G 快速档 128K int8", { ctx: muse24g[0]?.contextSize, kv: muse24g[0]?.kvDtype }, { ctx: 131072, kv: "int8" });
  check("Muse 24G 均衡档 256K int8（官方推荐）", { ctx: muse24g[1]?.contextSize, kv: muse24g[1]?.kvDtype }, { ctx: 262144, kv: "int8" });
  check("Muse 24G 质量档 256K FP16", { ctx: muse24g[2]?.contextSize, kv: muse24g[2]?.kvDtype }, { ctx: 262144, kv: "fp16" });
  check("Muse 均衡档单槽运行", muse24g[1]?.maxRunning, 1);
  check("Muse 均衡档预留 300 MiB", muse24g[1]?.vramReserveMib, 300);
  check("Muse 默认保留 DFlash 2 自动投机", muse24g[1]?.basaltDrafter, "auto");
  check("Muse 不写入 Qwen4 专属 PLE/专家参数", [muse24g[1]?.basaltPleIo, muse24g[1]?.basaltPoolWorkers, muse24g[1]?.basaltKvResident, muse24g[1]?.basaltResidentExperts], ["auto", undefined, undefined, false]);
  checkTrue("Muse 均衡档总占用不超显存预留预算", (muse24g[1]?.totalMb ?? Infinity) <= 24576 - 512);

  // 16G 装不下 NVFP4 包（文本+草稿器 16.34 GiB）：不生成实际跑不起来的档位
  check("Muse 16G NVFP4 不生成不可用档位", estimateBasaltTiers(museNvfp4, { vramMb: 16384, vramFreeMb: 13708, cpuThreads: 16, systemRamMb: 32768 }).length, 0);

  // STQ 3.00 包：文本 10.47 + 草稿器 1.74 = 12.21 GiB；16G 上按可用显存自动收敛
  const museStq3: GgufCapacity = {
    ...museNvfp4,
    weightsBytes: Math.round(12.21 * GIB),
    drafterBytes: Math.round(1.74 * GIB),
  };
  const muse16g = estimateBasaltTiers(museStq3, { vramMb: 16384, vramFreeMb: 13708, cpuThreads: 16, systemRamMb: 32768 });
  check("Muse 16G STQ3.00 生成 3 档", muse16g.length, 3);
  check("Muse 16G STQ3.00 均衡档 128K int8（显存紧张关草稿器）", { ctx: muse16g[1]?.contextSize, kv: muse16g[1]?.kvDtype, drafter: muse16g[1]?.basaltDrafter }, { ctx: 131072, kv: "int8", drafter: "off" });
  check("Muse 16G STQ3.00 质量档回退 FP16 64K", { ctx: muse16g[2]?.contextSize, kv: muse16g[2]?.kvDtype }, { ctx: 65536, kv: "fp16" });

  // 12G + STQ 2.50（文本 9.0 + 草稿器 1.74）：显存不足时自动关闭草稿器保 128K 可用
  const museStq25: GgufCapacity = {
    ...museNvfp4,
    weightsBytes: Math.round(10.74 * GIB),
    drafterBytes: Math.round(1.74 * GIB),
  };
  const muse12g = estimateBasaltTiers(museStq25, { vramMb: 12288, vramFreeMb: 11800, cpuThreads: 16, systemRamMb: 16384 });
  check("Muse 12G STQ2.50 仍能生成档位", muse12g.length > 0, true);
  check("Muse 12G STQ2.50 自动关闭草稿器保住 128K", { drafter: muse12g[0]?.basaltDrafter, ctx: muse12g[0]?.contextSize }, { drafter: "off", ctx: 131072 });

  // 复现本机 16G（RTX 5070 Ti，桌面占用后实时空闲 13.4 GiB）：
  // 均衡档不能再给「草稿器 + 256K int8」导致启动失败，应落到可启动的 NVFP4 128K + DFlash 2
  const muse5070ti = estimateBasaltTiers(museStq25, { vramMb: 16303, vramFreeMb: 13708, cpuThreads: 16, systemRamMb: 32768 });
  check("Muse 16G 实时空闲显存生成 3 档", muse5070ti.length, 3);
  check("Muse 16G 快速档 96K int8 DFlash 2", { ctx: muse5070ti[0]?.contextSize, kv: muse5070ti[0]?.kvDtype, drafter: muse5070ti[0]?.basaltDrafter }, { ctx: 98304, kv: "int8", drafter: "auto" });
  check("Muse 16G 均衡档 128K NVFP4 保留 DFlash 2", { ctx: muse5070ti[1]?.contextSize, kv: muse5070ti[1]?.kvDtype, drafter: muse5070ti[1]?.basaltDrafter }, { ctx: 131072, kv: "nvfp4", drafter: "auto" });
  check("Muse 16G 质量档 128K FP16 关闭草稿器", { ctx: muse5070ti[2]?.contextSize, kv: muse5070ti[2]?.kvDtype, drafter: muse5070ti[2]?.basaltDrafter }, { ctx: 131072, kv: "fp16", drafter: "off" });

  const builtMuse = buildAutoProfiles(
    museStq3,
    { vramMb: 16384, cpuThreads: 16, systemRamMb: 32768 },
    fakeT,
    { engines: [llamaEng, basaltEng], isNinfer: false, isBasalt: true },
  );
  check("buildAutoProfiles(Muse) 绑定 basalt 引擎", builtMuse?.profiles[1]?.engineId, basaltEng.id);
  checkTrue("buildAutoProfiles(Muse) 使用 Muse 专用档位说明", (builtMuse?.profiles[1]?.description ?? "").includes("basaltMuseTier.balanced.desc"));
  check("buildAutoProfiles(Muse) 写入 int8 KV", builtMuse?.profiles[1]?.kvDtype, "int8");

  check("parseQuantization 精准识别 MXFP8（不被 FP8 截断）", parseQuantization("Qwen4-35B-A3B-MXFP8.basalt", ""), "MXFP8");
  check("quantBadge 精准识别 MXFP8 文件徽章", quantBadge("Qwen4-35B-A3B-MXFP8.basalt"), "MXFP8");
}

if (fail > 0) {
  console.error(`\n✗ ${fail} 项失败 / ${pass + fail} 项：`);
  failures.forEach((line) => console.error("  - " + line));
  process.exit(1);
} else {
  console.log(`✓ ninfer 智能推荐全部通过（${pass} 项）`);
}
