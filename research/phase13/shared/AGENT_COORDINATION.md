# Phase13 agent coordination

Corrected PR47 handoff передан Agent2/Agent3 через PR comments:

- PR48 comment id `7614432525`
- PR49 comment id `7614434219`

Archive:

- URL: https://app.devin.ai/attachments/059267c9-4c71-4d87-87ad-1cba7cd58b1e/phase12_layer10_handoff_corrected.tar.zst
- SHA256: `89b11be54adbe472d56c0abf6d3f0cba92c89a85acd279a1ce69105355320e7e`

Critical semantics: `global_pos = chunk_index*512 + local_pos`, `-b512`, `QWEN_PERTURB_NSEQ=1`.

Agent4 local copies:

- Agent2: `research/phase13/shared/agent2/`
- Agent3: `research/phase13/shared/agent3/`
- Agent1: `research/phase13/shared/agent1/`

Known missing Agent3 asset: exact PVQ33/H33 `(32,256,4)` codebooks/assignments are absent from committed handoff artifacts. PVQ33 downstream quality therefore remains `BLOCKED_ASSET_MISSING`; it must not be inferred from PVQ17 or local validation.

Known Agent1 blocker: no integrated physically packed runtime/model artifact. Byte ledgers and projections are not runnable models.
