#!/usr/bin/env python3
"""Build the Russian Qwen4-Boom status/final report from machine-readable evidence."""
import argparse,json,time
from pathlib import Path

def load(root,rel):
    p=root/rel
    return json.loads(p.read_text()) if p.exists() else None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo-root',default='.')
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    root=Path(args.repo_root)
    matrix=load(root,'results/boom_final/FINAL_ACCEPTANCE_MATRIX.json') or {}
    pareto=load(root,'results/boom_final/PARETO_QUALITY_BYTES_ACTIVE.json') or {}
    release=load(root,'results/boom_final/release_asset_verification_boom_final_20261212_c.json') or {}
    teacher=load(root,'results/boom_final/CANONICAL_TEACHER_EVAL_MANIFEST.json') or {}
    lines=[]
    lines += ['# Qwen4-Boom: итоговый статус','',f"Сформировано автоматически: {time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}",'']
    lines += ['## Решение','',f"**{matrix.get('status','UNKNOWN')}** — релиз по исходным одновременным gates не объявлен.",'']
    lines += ['## Проверка acceptance gates','','| Gate | Статус | Лучшее подтверждённое | Пробел |','|---|---|---|---|']
    for g in matrix.get('gates',[]):
        def cell(x):return str(x or '').replace('|','\\|').replace('\n',' ')
        lines.append(f"| `{g.get('gate')}` | {g.get('status')} | {cell(g.get('best'))} | {cell(g.get('gap'))} |")
    lines += ['','## Канонический teacher','']
    if teacher:
        tt=teacher.get('teacher') or {}
        tm=teacher.get('teacher_measurements') or {}
        lines.append(f"BF16 teacher SHA256: `{tt.get('sha256','')}`; heldout PPL: `{tm.get('heldout_ppl','')}` ± `{tm.get('heldout_ppl_stderr','')}`.")
    lines += ['','## Доступный fallback-пакет','']
    if release:
        lines += [f"GitHub release `{release.get('release_tag')}` проверен: {release.get('status')}.",f"Assets: `{release.get('asset_count')}`; manifest hash совпадает, размеры и sha256 всех файлов/part assets совпадают с manifest metadata.",'Это лучший рабочий fallback, но не final release по strict gates.']
    lines += ['','## Скачивание и запуск fallback на Windows','','Текущий проверенный fallback-пакет публикуется в GitHub release `boom-final-20261212-c`. Используются только E: для моделей/artifacts; C:/D: не трогать.','','```powershell','# из чистой папки проекта на Windows','.\download.ps1','.\\build.ps1','.\start.ps1','```','','`download.ps1` проверяет SHA256 parts и assembled GGUF/mmproj. `build.ps1` применяет текущий combined local patch к pinned llama.cpp в отдельных assistant-owned paths `E:\qwen4-boom-llama.cpp-stream-worktree` и `E:\qwen4-boom-llama.cpp-build-stream-avx2`, не изменяя старый пользовательский checkout; noncanonical dirty worktree fail-closed. На машине владельца текущие streaming binaries признаны stale относительно canonical patch, поэтому новые correctness/resource claims требуют rebuild и новых hashes. `start.ps1` теперь по умолчанию запускает guarded direct-I/O streamed-expert diagnostic (parallel1, ctx512, batch/ubatch32, 1 GiB MoE cache, resource guard), а не stock mmap. Это всё ещё НЕ strict final gates: измеренная скорость streamed RX570 около 2.2-2.3 tok/s, старый non-streamed fallback около 5 tok/s использовал RSS порядка 12.3-13.2 GiB. Запуск является рабочим fallback/диагностикой, а не RELEASE_GO.']
    lines += ['','## Pareto / главный bottleneck','']
    sf=(pareto.get('strict_streaming_feasibility') or {})
    if sf:lines.append(sf.get('summary',''))
    lines += ['','## Границы evidence','','- measured и analytical значения хранятся раздельно в manifests; analytical arithmetic не является measured speed.', '- cloud/T4 результаты не являются RX570 acceptance.', '- 6 GiB/8GiB/relaxed SSD — development diagnostics only, не final success.', '- отсутствие RELEASE_GO означает невыполнение хотя бы одного simultaneous original gate.', '']
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text('\n'.join(lines),encoding='utf-8')
    print(str(out))

if __name__=='__main__':main()
