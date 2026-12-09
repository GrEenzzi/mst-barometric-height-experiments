#!/usr/bin/env python3
"""Restore or verify this backup with Python 3.8+; no ML dependencies needed."""
import argparse, gzip, hashlib, json, os, shutil, sys, tarfile, tempfile
from pathlib import Path, PurePosixPath
BASE = Path(__file__).resolve().parent.parent
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def rel(s):
    p=PurePosixPath(s)
    if p.is_absolute() or '..' in p.parts or not p.parts: raise ValueError('Unsafe manifest path')
    return p
def checked(root,k):
    f=root/rel(k)
    if root.resolve() not in f.resolve().parents: raise ValueError('Path escapes target')
    return f
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('target',nargs='?',type=Path)
    ap.add_argument('--verify-archives',action='store_true')
    ap.add_argument('--verify-tree',action='store_true')
    args=ap.parse_args()
    archive=json.loads((BASE/'manifests/archives.json').read_text())
    data={}
    for ln in (BASE/'manifests/files.tsv').read_text().splitlines()[1:]:
        digest,size,kind,name=ln.split('\t',3); rel(name)
        if name in data:raise ValueError('Duplicate manifest entry '+name)
        data[name]=(digest,int(size),kind)
    def verify(f,d,n):
        if not f.is_file() or f.stat().st_size!=n or sha(f)!=d:raise ValueError('Missing or corrupt file: '+str(f))
    exe=set((BASE/'manifests/executable-paths.txt').read_text().splitlines())
    if not exe.issubset(data): raise ValueError('Unknown executable path')
    trg=args.target.resolve() if args.target else None
    if args.verify_tree:
        if not trg:ap.error('--verify-tree needs the restored target')
        for k,(d,n,kind) in data.items():
            f=checked(trg,k); verify(f,d,n)
            if os.name=='posix' and bool(f.stat().st_mode&0o111)!=(k in exe):raise ValueError('Unexpected execute permission: '+k)
        print('Verified',len(data),'restored files'); return
    if not args.verify_archives:
        if not trg:ap.error('Supply an empty target directory')
        if trg.exists() and any(trg.iterdir()):ap.error('Choose a new or empty target directory')
        trg.mkdir(parents=True,exist_ok=True)
    done=set()
    for k,(d,n,kind) in data.items():
        if kind!='direct': continue
        orig=checked(BASE,k); verify(orig,d,n)
        if not args.verify_archives:
            dst=checked(trg,k);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(orig,dst);dst.chmod(0o755 if k in exe else 0o644)
        done.add(k)
    for group in archive:
        for p in group['parts']: verify(checked(BASE,p['path']),p['sha256'],p['bytes'])
        if args.verify_archives: continue
        with tempfile.TemporaryFile() as buf:
            for p in group['parts']:
                with checked(BASE,p['path']).open('rb') as f:shutil.copyfileobj(f,buf,1024*1024)
            buf.seek(0)
            with tarfile.open(fileobj=buf,mode='r|gz') as ar:
                for member in ar:
                    k=member.name;rel(k)
                    if not member.isfile() or k in done or k not in data or data[k][2]!=group['name'] or member.size!=data[k][1]:
                        raise ValueError('Invalid archive member '+k)
                    dst=checked(trg,k);dst.parent.mkdir(parents=True,exist_ok=True)
                    with ar.extractfile(member) as src, dst.open('xb') as out: shutil.copyfileobj(src,out,1024*1024)
                    dst.chmod(0o755 if k in exe else 0o644)
                    verify(dst,*data[k][:2]);done.add(k)
    if not args.verify_archives and done!=set(data):raise ValueError('Incomplete restoration')
    print('Verified archive parts and direct files' if args.verify_archives else 'Restored and verified '+str(len(done))+' files',flush=True)
if __name__=='__main__':main()
