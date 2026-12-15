"""Run with Python 3.12 in a folder containing both original study ZIPs."""
from pathlib import Path, PurePosixPath
import hashlib, json, zipfile, tempfile, shutil, sys

PREFIX = 'Duffing_Diverse_Long_Study/'
MAIN = 'Duffing_Diverse_Long_Main_Data.zip'
RESULTS = 'Duffing_Diverse_Long_Study_Results.zip'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def check(condition, message):
    if not condition:
        raise ValueError(message)

def include(name):
    path = PurePosixPath(name)
    if path.parts[0].lower() in {'reviewer_comments','execution_logs','runtime_checks'}:
        return False
    if path.suffix.lower() in {'.log','.md','.ipynb','.docx','.pdf','.eml'}:
        return False
    return 'reviewer' not in name.lower() and name != 'FILE_SHA256.json'

def build(folder):
    out = folder/'public-release'
    check(not out.exists(), 'Move the existing public-release folder before building again.')
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp)
        hashes = {}
        with zipfile.ZipFile(folder/MAIN) as main, zipfile.ZipFile(folder/RESULTS) as results:
            expected = json.loads(results.read(PREFIX+'FILE_SHA256.json'))
            companion = json.loads(results.read(PREFIX+'COMPANION_DATA.json'))
            check(sha((folder/MAIN).read_bytes()) == companion['sha256'], 'Main ZIP digest mismatch')
            for src, dest in [(main, MAIN),(results, RESULTS)]:
                if dest == MAIN:
                    shutil.copyfile(folder/MAIN,tmp/MAIN)
                with zipfile.ZipFile(tmp/RESULTS,'w',zipfile.ZIP_DEFLATED) if dest == RESULTS else __import__('contextlib').nullcontext() as target:
                    for item in src.infolist():
                        if item.is_dir():
                            continue
                        name = item.filename
                        check(name.startswith(PREFIX) and not any(x in name for x in ('..', ':', chr(92),'//')), 'Unsafe path '+name)
                        rel = name[len(PREFIX):]
                        data = src.read(item)
                        if dest == MAIN:
                            check(include(rel) and (rel.startswith('dataset/') or rel in {'protocol.json','MAIN_DATA_MANIFEST.json','COMPANION_EVIDENCE_MANIFEST.json'}),'Unexpected main file '+rel)
                        if not include(rel):
                            continue
                        digest = sha(data)
                        check(expected.get(rel) == digest, 'Unexpected or modified file '+rel)
                        if rel in hashes:
                            check(hashes[rel] == digest,'Conflicting file '+rel)
                            continue
                        hashes[rel] = digest
                        if target:
                            target.writestr(name,data)
                    if target:
                        missing = [key for key in expected if include(key) and key not in hashes]
                        check(not missing, 'Missing files '+str(missing[:5]))
                        for key,count in [('main',256),('ood',192)]:
                            check(sum(k.startswith('dataset/blocks/'+key) and k.endswith('/accepted.npz') for k in hashes)==count, 'Wrong block count '+key)
                        for key in ['validation/reference_bank.npz','selection_frozen.json','overall_selection_frozen.json','generate_dataset.py']:
                            check(key in hashes,'Missing '+key)
                        target.writestr(PREFIX+'FILE_SHA256.json',json.dumps(hashes,indent=2))
        with zipfile.ZipFile(tmp/RESULTS) as z:
            check(z.testzip() is None,'Output CRC failed')
        (tmp/'SHA256SUMS.txt').write_text(''.join(sha((tmp/f).read_bytes())+'  '+f+'\n' for f in [MAIN,RESULTS]))
        (tmp/'inventory.txt').write_text('\n'.join(sorted(hashes)))
        tmp.rename(out)
    print('Verified',len(hashes),'files. Review inventory.txt before publishing the two ZIPs and SHA256SUMS.txt.')

if __name__=='__main__':
    try:
        build(Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve())
    except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
        sys.exit('STOP. Do not publish these archives. '+str(exc))
