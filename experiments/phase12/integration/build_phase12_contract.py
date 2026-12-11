#!/usr/bin/env python3
"""Build deterministic Phase12 integration contract and budget artifacts."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase12" / "integration"
RC1 = ROOT / "research" / "phase11" / "working_model_rc1" / "RC1_CONTRACT.json"
MASTER_SHA = "39e0748777b8a47d1cf513f5f094fe7fc27f62df"
PR33695_SHA = "a659fb2e6456dc0390f723425e8516f10fdd5a1f"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def artifact(repo, revision, path, size, sha256, role, license="apache-2.0"):
    return {
        "repo": repo,
        "revision": revision,
        "path": path,
        "size_bytes": size,
        "sha256": sha256,
        "role": role,
        "license": license,
        "download_url": f"https://huggingface.co/{repo}/resolve/{revision}/{path}",
        "hash_evidence": "Hugging Face tree API LFS oid; verify local SHA256 after download",
    }


def main():
    rc1 = json.loads(RC1.read_text())
    superlogic = "2fd6dc3541d7c673ece1be452d4decac9208bd55"
    ista = "5ad37d0645bfce69cab202c1077fad1243e25bed"
    gufo = "66d7eb473e4a26ce6331e7cf78a2551b439e341a"
    unsloth = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"

    artifacts = [
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15537914144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033", "alpha-standard trunk and routed/dense weights"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf", 11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", "alpha-standard PLE/ngram memory table"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "mmproj-BF16.gguf", 902822144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e", "vision projector"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf", 15051128128, "9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b", "Flash2 engine trunk"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/dense.bin", 1868714496, "91a03984bc98782ae1f8c616a865c805259c8e475168672500ab553d703fb561", "Flash2 dense/expert pack"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "dflash2/dflash2-q4_0-sel4.pack", 222655488, "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b", "Flash2 runtime DFlash2 draft"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "dflash2/expert-profile-40x256.bin", 81944, "b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36", "Flash2 expert routing profile"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/compat-bf16.json", 27277, "f3060cf74ba04f586a3eae69aca30446529a77fe0799a4929e1528371fce59ad", "Flash2 compatibility metadata"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/conversions.json", 119598, "2ef232657f258d8c7eb45f19a9e2a1a9e2f1991a5373d869e083bdf55e417ea2", "Flash2 conversion metadata"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/index.txt", 79265, "317d358db960936483f8b5079689f5e5c9852014dfd1d5f17db81b349cdcac60", "Flash2 pack index"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/native_experts.txt", 2689, "3d74f197744e02345871fbba726ae342f55d8708177436fd727fe3a2b943035a", "Flash2 native expert list"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/tokenizer/chat_template.jinja", 11670, "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f", "Flash2 chat template"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/tokenizer/merges.txt", 3600844, "080cf95432173729d160346b7882bd2a644b07f7a3813a3eb73f4e66787bfde9", "Flash2 tokenizer merges"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/tokenizer/token_type.json", 744960, "4b6efcb1612066847b5ad7522d44908d311484f022bd521f470daa621c29db36", "Flash2 tokenizer token types"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/tokenizer/tokenizer.json", 536, "3fb7a67360ce4d41c7092eb6411f8f4925bed65ea99cbe57ed19f2ffe4ae7ea5", "Flash2 tokenizer config"),
        artifact("SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF", superlogic, "packs/qwen4-gsq-iq3xxs/tokenizer/vocab.json", 5737005, "4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4", "Flash2 tokenizer vocabulary"),
        artifact("gufo-org/Qwen4-35B-A3B-DFlash2-GGUF", gufo, "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf", 240356608, "a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac", "llama.cpp DFlash2 Q4_K_M draft"),
        artifact("gufo-org/Qwen4-35B-A3B-DFlash2-GGUF", gufo, "Qwen4-35B-A3B-DFlash2-BF16.gguf", 801484032, "f06ee2892f8fb7c7124eb8487c1c36a7739dce41fb295cc6e29f3fe4941b7d5b", "llama.cpp DFlash2 BF16 reference draft"),
        artifact("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", ista, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13386391840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11", "smallest GSQ-RCO trunk"),
        artifact("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", ista, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15537914144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033", "quality-best measured GSQ-RCO trunk"),
        artifact("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", ista, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e", "Q8 PLE/ngram table"),
        artifact("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", ista, "ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40960917696, "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49", "BF16 PLE/ngram table"),
        artifact("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", ista, "mmproj-Qwen4-35B-A3B-BF16.gguf", 902822048, "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a", "ISTA vision projector"),
        artifact("unsloth/Qwen4-35B-A3B-GGUF", unsloth, "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", 9752076384, "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee", "compact reference trunk"),
        artifact("unsloth/Qwen4-35B-A3B-GGUF", unsloth, "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf", 11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", "compact reference PLE/ngram table"),
        artifact("unsloth/Qwen4-35B-A3B-GGUF", unsloth, "mmproj-BF16.gguf", 902822144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e", "vision projector"),
    ]

    def total(paths):
        # Candidate lists use display paths. Some repos reuse the same basename
        # (notably mmproj-BF16.gguf), so choose the first artifact matching each
        # requested path exactly once instead of summing every cross-repo match.
        used = set()
        out = 0
        for path in paths:
            for i, a in enumerate(artifacts):
                if i not in used and a["path"] == path:
                    used.add(i)
                    out += a["size_bytes"]
                    break
            else:
                raise KeyError(f"artifact path not in inventory: {path}")
        return out

    candidates = {
        "alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16": {
            "status": "ALPHA_QUALITY_REFERENCE_REAL_WEIGHTS_NOT_FINAL_SIZE",
            "quality_evidence": "closest available diagnostic to the ISTA model-card measurement: IQ3_XXS trunk plus the BF16 ngram/PLE table that the card says was used for all results; still not independently reproduced here",
            "runtime_layout_note": "download.ps1 hard-links or copies shard1 and the ngram BF16 artifact into the separate runtime-bf16-ple directory because GGUF split loading expects exact adjacent shard filenames and Q8/BF16 variants must not overwrite each other",
            "storage_bytes": total([
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
                "mmproj-Qwen4-35B-A3B-BF16.gguf",
                "Qwen4-35B-A3B-DFlash2-BF16.gguf",
            ]),
            "files": [
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
                "mmproj-Qwen4-35B-A3B-BF16.gguf",
                "Qwen4-35B-A3B-DFlash2-BF16.gguf",
            ],
        },
        "alpha_standard_gsq_iq3xxs_q8ple_dflash2": {
            "status": "ALPHA_DIAGNOSTIC_REAL_WEIGHTS_NOT_FINAL_SIZE_PLE_QUALITY_UNVERIFIED",
            "quality_evidence": "IQ3_XXS trunk publisher evidence was measured with BF16 PLE, not Q8_0 PLE; this is a smaller diagnostic tier with unverified quality delta",
            "runtime_layout_note": "download.ps1 hard-links or copies shard1 and the ngram Q8_0 artifact into the separate runtime-q8-ple directory because GGUF split loading expects exact adjacent shard filenames and Q8/BF16 variants must not overwrite each other",
            "storage_bytes": total([
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                "mmproj-Qwen4-35B-A3B-BF16.gguf",
                "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            ]),
            "files": [
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                "mmproj-Qwen4-35B-A3B-BF16.gguf",
                "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            ],
        },
        "alpha_standard_gsq_iq3xxs_dflash2": {
            "status": "ALPHA_DIAGNOSTIC_REAL_WEIGHTS_NOT_FINAL_SIZE",
            "quality_evidence": "ISTA reports IQ3_XXS task-average recovery 100.2%, but explicitly measured it with the BF16 PLE table; this candidate substitutes IQ4_NL PLE, so that evidence does not directly validate this pairing",
            "storage_bytes": total([
                "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
                "mmproj-BF16.gguf",
                "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            ]),
            "files": [
                "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
                "mmproj-BF16.gguf",
                "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            ],
        },
        "alpha_compact_reference_ud_iq1s_dflash2": {
            "status": "ALPHA_DIAGNOSTIC_REAL_WEIGHTS_NOT_FINAL_SIZE_QUALITY_UNVERIFIED",
            "quality_evidence": "no independent quality pass; selected only because trunk is smaller",
            "storage_bytes": total([
                "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
                "mmproj-BF16.gguf",
                "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            ]),
            "files": [
                "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
                "mmproj-BF16.gguf",
                "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            ],
        },
        "flash2_engine_diagnostic": {
            "status": "EXTERNAL_ENGINE_DIAGNOSTIC_NOT_RX570_NOT_STANDARD_GGUF_RUNTIME",
            "quality_evidence": "same GSQ-RCO numerics according to publisher; 91.5 tok/s claim is RTX4060 Laptop CUDA, not RX570",
            "storage_bytes": total([
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf",
                "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
                "packs/qwen4-gsq-iq3xxs/dense.bin",
                "dflash2/dflash2-q4_0-sel4.pack",
                "dflash2/expert-profile-40x256.bin",
                "packs/qwen4-gsq-iq3xxs/compat-bf16.json",
                "packs/qwen4-gsq-iq3xxs/conversions.json",
                "packs/qwen4-gsq-iq3xxs/index.txt",
                "packs/qwen4-gsq-iq3xxs/native_experts.txt",
                "packs/qwen4-gsq-iq3xxs/tokenizer/chat_template.jinja",
                "packs/qwen4-gsq-iq3xxs/tokenizer/merges.txt",
                "packs/qwen4-gsq-iq3xxs/tokenizer/token_type.json",
                "packs/qwen4-gsq-iq3xxs/tokenizer/tokenizer.json",
                "packs/qwen4-gsq-iq3xxs/tokenizer/vocab.json",
                "mmproj-BF16.gguf",
            ]),
            "files": [
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf",
                "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
                "packs/qwen4-gsq-iq3xxs/dense.bin",
                "dflash2/dflash2-q4_0-sel4.pack",
                "dflash2/expert-profile-40x256.bin",
                "packs/qwen4-gsq-iq3xxs/compat-bf16.json",
                "packs/qwen4-gsq-iq3xxs/conversions.json",
                "packs/qwen4-gsq-iq3xxs/index.txt",
                "packs/qwen4-gsq-iq3xxs/native_experts.txt",
                "packs/qwen4-gsq-iq3xxs/tokenizer/chat_template.jinja",
                "packs/qwen4-gsq-iq3xxs/tokenizer/merges.txt",
                "packs/qwen4-gsq-iq3xxs/tokenizer/token_type.json",
                "packs/qwen4-gsq-iq3xxs/tokenizer/tokenizer.json",
                "packs/qwen4-gsq-iq3xxs/tokenizer/vocab.json",
                "mmproj-BF16.gguf",
            ],
        },
    }

    candidate_repo_rules = {
        "alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16": [
            ("Qwen4-35B-A3B-DFlash2-", "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF"),
            ("", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"),
        ],
        "alpha_standard_gsq_iq3xxs_q8ple_dflash2": [
            ("Qwen4-35B-A3B-DFlash2-", "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF"),
            ("", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"),
        ],
        "alpha_standard_gsq_iq3xxs_dflash2": [
            ("Qwen4-35B-A3B-DFlash2-", "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF"),
            ("", "SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF"),
        ],
        "alpha_compact_reference_ud_iq1s_dflash2": [
            ("Qwen4-35B-A3B-DFlash2-", "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF"),
            ("", "unsloth/Qwen4-35B-A3B-GGUF"),
        ],
        "flash2_engine_diagnostic": [
            ("", "SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF"),
        ],
    }
    runtime_layouts = {
        "alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16": {
            "target_model": "ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF/runtime-bf16-ple/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "target_second_shard": "ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF/runtime-bf16-ple/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
            "draft_model": "gufo-org__Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
            "mmproj": "ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf",
        },
        "alpha_standard_gsq_iq3xxs_q8ple_dflash2": {
            "target_model": "ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF/runtime-q8-ple/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "target_second_shard": "ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF/runtime-q8-ple/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
            "draft_model": "gufo-org__Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            "mmproj": "ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf",
        },
        "alpha_standard_gsq_iq3xxs_dflash2": {
            "target_model": "SuperLogic__Qwen4-35B-A3B-Dflash2-GGUF/standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "target_second_shard": "SuperLogic__Qwen4-35B-A3B-Dflash2-GGUF/standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
            "draft_model": "gufo-org__Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            "mmproj": "SuperLogic__Qwen4-35B-A3B-Dflash2-GGUF/mmproj-BF16.gguf",
        },
        "alpha_compact_reference_ud_iq1s_dflash2": {
            "target_model": "unsloth__Qwen4-35B-A3B-GGUF/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
            "target_second_shard": "unsloth__Qwen4-35B-A3B-GGUF/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
            "draft_model": "gufo-org__Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            "mmproj": "unsloth__Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf",
        },
    }
    for cname, layout in runtime_layouts.items():
        candidates[cname]["runtime_layout"] = {
            "path_semantics": "relative to download.ps1 Destination; repository slashes are normalized to the local filesystem separator",
            **layout,
        }

    for cname, candidate in candidates.items():
        refs = []
        for path in candidate["files"]:
            repo = None
            for prefix, preferred in candidate_repo_rules[cname]:
                if path.startswith(prefix):
                    repo = preferred
                    break
            matches = [a for a in artifacts if a["path"] == path and a["repo"] == repo]
            if len(matches) != 1:
                raise KeyError(f"cannot resolve {cname}:{path} in {repo}")
            a = matches[0]
            refs.append({k: a[k] for k in ["repo", "revision", "path", "size_bytes", "sha256", "role", "license"]})
        candidate["file_refs"] = refs

    contract = {
        "schema_version": "qwen4-boom.phase12-contract.v1",
        "status": "ACTIVE_INTEGRATION_CONTRACT_ALPHA_DIAGNOSTIC_NOT_RELEASE",
        "base": {"previous_pr": 41, "sha": "10a8e64cff9f71e986bcfd668f7fae87e850e713", "branch": "devin/phase12-integration"},
        "model_revisions": {
            "llama_cpp_master": {"sha": MASTER_SHA, "evidence": "contains Qwen4 support, lazy tensor mode, --moe-cache-mib/--moe-cache-cpu-share and generic DFlash infrastructure; it does not by itself contain the PR33695 Qwen4 attn_mix capture path"},
            "llama_cpp_pr33695": {"sha": PR33695_SHA, "state": "open; required source of the correct Qwen4 attn_mix feature capture semantics; backported locally onto pinned master", "url": "https://github.com/ggml-org/llama.cpp/pull/33695"},
            "local_integration_patch": "experiments/phase12/integration/patches/llama-master-39e074877-dflash2-backport.patch",
            "qwen4_support_pr33626": {"merged": True, "url": "https://github.com/ggml-org/llama.cpp/pull/33626"},
        },
        "tensor_inventory": {
            "target_main_trunk_tensor_count": len([t for t in rc1.get("target_model", {}).get("tensors", []) if not t.get("name", "").startswith("blk.40.")]),
            "target_nextn_prediction_tensor_count": len([t for t in rc1.get("target_model", {}).get("tensors", []) if t.get("name", "").startswith("blk.40.")]),
            "target_shard1_tensor_count": len(rc1.get("target_model", {}).get("tensors", [])),
            "target_ple_tensor_count": 1,
            "target_complete_tensor_count": len(rc1.get("target_model", {}).get("tensors", [])) + 1,
            "target_ple_tensor_name": "per_layer_token_embd.weight",
            "draft_tensor_count": len(rc1.get("dflash2_draft", {}).get("tensors_q8_reference", [])),
            "target_inventory_source": "research/phase11/working_model_rc1/RC1_CONTRACT.json target_model.reference_gguf_inventory split into 881 main-trunk tensors and 30 NextN prediction-block tensors, plus REMOTE_METADATA_CHECK.json for the separate PLE tensor",
            "target_main_trunk_tensors": [t for t in rc1.get("target_model", {}).get("tensors", []) if not t.get("name", "").startswith("blk.40.")],
            "target_nextn_prediction_tensors": [t for t in rc1.get("target_model", {}).get("tensors", []) if t.get("name", "").startswith("blk.40.")],
            "draft_tensors_q8": rc1.get("dflash2_draft", {}).get("tensors_q8_reference", []),
        },
        "representations": {
            "moe": "256 routed experts/layer, top-k 8, shared expert; standard GGUF mixed scalar quant for diagnostic candidates; MQE1 diagnostic only and quality NO-GO",
            "ple": "separate ngram/PLE GGUF shard mandatory; never count backbone-only size as complete model",
            "router": rc1.get("router_semantics"),
            "vision": "external mmproj BF16 GGUF required for vision inference",
            "draft": "DFlash2 Q4_K_M GGUF for llama.cpp; Flash2 .pack is engine-specific and not interchangeable",
        },
        "runtime_abi": {
            "required_master_flags": ["--lazy-mode on", "--load-mode mmap", "-cmoe", "--moe-cache-mib", "--moe-cache-cpu-share", "--spec-type draft-dflash2", "--reasoning-effort"],
            "attention_mix_patch_required": True,
            "rx570_optimization_surface": {
                "upstream_vulkan_kernels": "static master audit: Vulkan has qwen4exp-relevant implementations/fusion paths for LIGHTNING_INDEXER, TOP_K/TOP_K_MASK, GATED_DELTA_NET, SSM_CONV and CONV_2D_DW, but support is conditional on tensor types/shapes/device limits; build requires glslc; no RX570 execution evidence",
            "qsa_sparse_attention": "qwen4exp row-list custom attention has an explicit mask-path fallback when a backend lacks the internal row-list op; actual Polaris selection/performance is unmeasured",
                "expert_residency_cache": "-cmoe/--n-cpu-moe plus --moe-cache-mib/--moe-cache-cpu-share control expert residency and cache-miss policy; hit rate/prefetch not measured",
                "cpu_avx2": "native ggml CPU build can use host SIMD on Ryzen, but no Ryzen measurement is claimed",
                "hybrid_inference": "CPU-resident experts plus GPU-resident non-expert work is the intended hybrid diagnostic path",
                "memory_mapped_ple": "--load-mode mmap --lazy-mode on enables lazy row reads for large per-layer embedding tensors",
                "lazy_vision_loading": "no separate lazy vision runtime mechanism identified; mmproj loads when supplied and can only be omitted for text-only diagnostics",
                "wave64": "custom q4p20 wave64 shader is compile-checked and guarded by subgroup-size 64; portable tiled shader is fallback",
                "adaptive_speculative_width": "upstream runtime exposes fixed draft width controls, not a measured adaptive-width policy; benchmark.ps1 can sweep fixed widths before adaptive policy work",
                "pcie_synchronization": "MoE cache controls are the upstream mechanism intended to reduce repeated PCIe expert traffic; no traffic or synchronization measurement exists",
            },
            "forbidden_claims": ["reference GGUF is Qwen4-Boom compression", "CUDA/RTX measurements are RX570 evidence", "backbone-only size is complete model size"],
        },
        "integration_validation": {
            "cpu_compile_linux": {
                "status": "PASS",
                "command": "cmake -S <patched-master> -B <build> -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF && cmake --build <build> --parallel 4 --target llama-cli llama-server",
                "evidence": "llama-cli --version reports commit 39e074877; llama-cli/server help exposes --load-mode, --lazy-mode, --moe-cache-mib, --moe-cache-cpu-share and --reasoning-effort; compile validates patch syntax/integration only, not model correctness",
            },
            "end_to_end_inference": "BLOCKED_ON_THIS_VM_NO_GPU_NO_DOWNLOADED_REAL_MODEL",
            "vulkan_execution": "BLOCKED_ON_THIS_VM_NO_VULKAN_DEVICE",
        },
        "gpu_ownership": {
            "this_vm": {"gpu_present": False, "nvidia_visible": False, "vulkan_device_visible": False, "checkpoint_downloaded": False, "inference_possible": False},
            "agent4_gpu": {"visible_to_this_session": False, "ownership": "UNKNOWN_EXTERNAL_AGENT", "instruction": "do not assume unlimited GPU time; provide reproducible jobs instead"},
            "paid_resources": "not used",
        },
        "external_artifacts": artifacts,
        "candidates": candidates,
        "known_documentation_discrepancies": [
            "SuperLogic README says expert-profile-40x256.bin is 84 MB, but the published file is 81,944 bytes; the byte ledger uses the measured file size",
        ],
        "remote_metadata_verification": {
            "artifact": "research/phase12/integration/REMOTE_METADATA_CHECK.json",
            "evidence": "MEASURED_REMOTE_GGUF_METADATA_RANGE_ONLY_NO_WEIGHT_PAYLOAD",
            "gsq_iq3xxs_vs_gufo_draft_tokenizer": "tokens, token_type and merges SHA256 all equal for both Q4_K_M and BF16 Gufo drafts; target embedded chat template SHA256 exactly matches the published pack chat_template.jinja",
            "target_split_inventory": "shard1 has 911 tensors: 881 main-trunk tensors plus 30 NextN prediction-block tensors; SuperLogic shard2 has exactly one IQ4_NL per_layer_token_embd.weight tensor; ISTA BF16/Q8 ngram files also carry split shard2 metadata with complete count 912; complete split metadata count is 912",
            "draft_feature_metadata": "both Q4_K_M and BF16 drafts have legacy dflash.target_feature=hc_mixed but no dflash.target_feature_source key; patched runtime fallback selects attn_mix for 40-layer Qwen4Exp target according to upstream PR33695 semantics; end-to-end correctness remains unverified",
        },
        "quality_gates": {
            "pr42_ple": "uniform PVQ17 format works on bounded slice but quality NO-GO: validation mean relL2 0.373953, unseen 0.398287",
            "pr44_moe": "MQE1 packed format works on bounded slices but EWU/recovery quality NO-GO; k120 controls around 0.22 and quantized candidates worse",
            "pr40_joint": "joint compressed surrogate mean KLD 0.118875629 and worst-domain 0.289450966 against gates 0.03/0.05",
        },
        "pr_dependencies": [
            {"pr": 41, "role": "runtime harness and RC1 contract"},
            {"pr": 42, "role": "Agent3 bounded PLE format, quality NO-GO"},
            {"pr": 44, "role": "Agent2 MQE1 physical diagnostic, quality NO-GO"},
            {"pr": 40, "role": "joint quality falsification"},
        ],
    }

    budget = {
        "schema_version": "qwen4-boom.phase12-global-budget.v1",
        "decimal_limit_bytes": 10_000_000_000,
        "candidates": candidates,
        "size_verdicts": {k: {"bytes": v["storage_bytes"], "over_limit_bytes": v["storage_bytes"] - 10_000_000_000, "final_size_pass": False} for k, v in candidates.items()},
        "pareto_interpretation": [
            "alpha_compact_reference_ud_iq1s_dflash2 is the smaller diagnostic but has no quality approval",
            "alpha_standard_gsq_iq3xxs_dflash2 is the smaller GGUF diagnostic, but its IQ4_NL PLE pairing is not the configuration measured in the ISTA model card",
            "alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16 is the quality-first reference diagnostic because it uses the BF16 PLE table explicitly used for the publisher measurements",
            "no current candidate approaches the decimal 10GB complete-artifact budget",
        ],
    }

    actual_generation = {
        "schema_version": "qwen4-boom.phase12-actual-generation.v1",
        "status": "BLOCKED_NOT_RUN_ON_THIS_VM",
        "reason": "VM has no visible GPU and no real Qwen4 checkpoint downloaded; downloading/running a 22-58GB diagnostic model on this CPU-only VM would not produce RX570 evidence; the quality-reference diagnostic alone is 58.2GB",
        "not_a_substitute": "this file intentionally does not contain synthetic or mock generation",
        "reproducible_user_command": "see research/phase12/integration/LOCAL_TEST.md",
        "required_outputs_on_user_machine": ["generation log", "benchmark_summary.json", "generation_outputs.json", "peak RAM/VRAM evidence where available"],
    }

    kernel_header = [
        "engine", "shader", "format", "rows_per_matrix", "expert_replicas", "shape",
        "mode", "width", "effective_rows", "cols", "batch", "iters",
        "wall_first_ns", "wall_median_ns", "wall_p95_ns", "gpu_first_ns", "gpu_median_ns", "gpu_p95_ns",
        "logical_weight_bytes", "resident_weight_bytes", "maxabs", "maxrel", "validation", "timestamp", "device", "driver_version", "api_version", "memory_heaps",
        "status", "evidence",
    ]
    def blocked_kernel_row(engine, shader, fmt, shape, evidence):
        return [
            engine, shader, fmt, "512" if shape == "up" else "2048", "1", shape,
            fmt, "512", "512" if shape == "up" else "2048", "2048" if shape == "up" else "512", "4", "0",
            "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "BLOCKED", "UNKNOWN", "", "0", "0", "",
            "BLOCKED_NO_GPU_ON_VM", evidence,
        ]
    kernel_rows = [kernel_header]
    kernel_rows.extend([
        blocked_kernel_row("phase9-naive-row-per-thread", "int4_routed_matvec.comp", "q4_0", "up", "harness prepared; no RX570 measurement invented"),
        blocked_kernel_row("phase11-tiled", "int4_q4_0_tiled.comp", "q4_0", "up", "same host/format/shape/batch/working set as old shader"),
        blocked_kernel_row("phase11-tiled", "int4_q4p20_tiled.comp", "q4p20", "up", "experimental layout; do not compare directly as same-format evidence"),
        blocked_kernel_row("phase11-wave64", "int4_q4p20_wave64_subgroup.comp", "q4p20", "up", "requires subgroup size 64"),
        blocked_kernel_row("upstream-llama-vulkan", "ggml-vulkan", "q4_0/gguf-native", "up", "requires local llama.cpp benchmark integration; not extrapolated"),
    ])

    OUT.mkdir(parents=True, exist_ok=True)
    for name, obj in [("PHASE12_CONTRACT.json", contract), ("GLOBAL_BUDGET.json", budget), ("ACTUAL_GENERATION.json", actual_generation)]:
        data = json.dumps(obj, indent=2, ensure_ascii=False).encode() + b"\n"
        (OUT / name).write_bytes(data)
    with open(OUT / "KERNEL_COMPARISON.csv", "w", encoding="utf-8", newline="") as f:
        import csv
        csv.writer(f, lineterminator="\n").writerows(kernel_rows)

    manifest = {"schema_version": "qwen4-boom.phase12-manifest.v1", "files": {}}
    artifact_files = [
        "PHASE12_CONTRACT.json",
        "GLOBAL_BUDGET.json",
        "ACTUAL_GENERATION.json",
        "KERNEL_COMPARISON.csv",
        "LOCAL_TEST.md",
        "DECISION.md",
        "REPRODUCE.md",
        "GPU_AGENT_TASKS.json",
        "REMOTE_METADATA_CHECK.json",
    ]
    for name in artifact_files:
        path = OUT / name
        if not path.exists():
            continue
        data = path.read_bytes()
        manifest["files"][name] = {"path": str(path.relative_to(ROOT)), "size_bytes": len(data), "sha256": sha256_bytes(data)}
    for name in [
        "build.ps1",
        "download.ps1",
        "run.ps1",
        "benchmark.ps1",
        "runtime/rc1/LOCAL_KERNEL_COMPARISON.ps1",
        "runtime/rc1/tools/benchmark_server.py",
        "experiments/phase12/integration/build_phase12_contract.py",
        "experiments/phase12/integration/verify_remote_metadata.py",
        "experiments/phase11/working_model_rc1/vulkan_int4_bench.cpp",
        "experiments/phase11/working_model_rc1/int4_q4p20_cpu_reference.cpp",
        "experiments/phase11/working_model_rc1/vulkan/int4_q4_0_tiled.comp",
        "experiments/phase11/working_model_rc1/vulkan/int4_q4p20_tiled.comp",
        "experiments/phase11/working_model_rc1/vulkan/int4_q4p20_wave64_subgroup.comp",
        "experiments/phase9/execution_breakthrough/vulkan/int4_routed_matvec.comp",
        "experiments/phase12/integration/patches/llama-master-39e074877-dflash2-backport.patch",
    ]:
        path = ROOT / name
        if path.exists():
            data = path.read_bytes()
            manifest["files"][name] = {"path": name, "size_bytes": len(data), "sha256": sha256_bytes(data)}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
