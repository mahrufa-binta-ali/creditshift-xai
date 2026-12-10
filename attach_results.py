"""Attach the exact original benchmark outputs and embed the full PNG gallery.

Only copies the 17 expected aggregate/anonymized outputs; never copies input data.
Run from the updated repository root.
"""
import argparse
import json
from pathlib import Path
import shutil

EXPECTED = {
    'attribution_shift.csv','attribution_shift.png','business_cost.png',
    'calibration.png','cost_sensitivity.csv','feature_drift.csv','feature_drift.png',
    'local_explanation.csv','local_explanation.png','local_summary.json','metrics.csv',
    'pr.png','roc.png','run_manifest.json','splits.csv','subgroup_audit.csv','SUMMARY.md'
}
BENCHMARK_SHA = '45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0'
START = '<!-- ORIGINAL_GALLERY_START -->'
END = '<!-- ORIGINAL_GALLERY_END -->'
PLOTS = [
    ('ROC curves','roc.png'),
    ('Precision–recall curves','pr.png'),
    ('Probability calibration diagrams','calibration.png'),
    ('Population stability index','feature_drift.png'),
    ('Global TreeSHAP attribution shift','attribution_shift.png'),
    ('Individual TreeSHAP explanation','local_explanation.png'),
    ('Hypothetical cost comparison','business_cost.png')
]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from',dest='source',type=Path,default=Path('results'))
    args=parser.parse_args()
    source=args.source.resolve()
    root=Path(__file__).resolve().parent
    dest=root/'results'
    missing=sorted(name for name in EXPECTED if not (source/name).is_file())
    if missing: parser.error('Missing original benchmark files: '+', '.join(missing))
    manifest=json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('sha256')!=BENCHMARK_SHA or manifest.get('seed')!=42 or manifest.get('fn_cost')!=5 or manifest.get('fp_cost')!=1:
        parser.error('These results do not match the documented benchmark manifest. Review them separately before publishing.')
    readme=root/'README.md'
    doc=readme.read_text(encoding='utf-8')
    if doc.count(START)!=1 or doc.count(END)!=1:
        parser.error('Expected exactly one gallery marker pair.')
    dest.mkdir(exist_ok=True)
    for name in EXPECTED:
        if (source/name).resolve()!=(dest/name).resolve():
            shutil.copy2(source/name,dest/name)
    gallery='\n\nThe original benchmark artifacts are included in [results/](results/). See the [generated experiment summary](results/SUMMARY.md) and [run manifest](results/run_manifest.json).\n\n'
    for label,name in PLOTS:
        gallery+=f'**{label}**\n\n![{label}](results/{name})\n\n'
    a=doc.index(START)+len(START); b=doc.index(END)
    doc=doc[:a]+gallery+doc[b:]
    doc=doc.replace('The original result files have not yet been committed.', 'The original result files are included in the gallery below.')
    readme.write_text(doc,encoding='utf-8')
    print('Attached 17 original result files and embedded seven PNG figures.')
    print('Review git diff and commit README.md and results/. Do not commit data/.')

if __name__=='__main__': main()
