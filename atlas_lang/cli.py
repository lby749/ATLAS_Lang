"""Command-line compiler and recursive validator for .atl sources."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import tempfile
from .compiler import compile_source
from . import __version__


def document(source):
    obj=compile_source(source.read_text(encoding="utf-8-sig"),work_dir=source.parent)
    return {"version":__version__,"source":str(source),**asdict(obj)}


def emit(data, path):
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    if path is None:
        print(payload,end="")
        return
    if path.suffix.lower()!=".json":
        raise ValueError("output must be a .json file")
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=path.parent,prefix=".atlas-",suffix=".tmp")
    try:
        with os.fdopen(fd,"w",encoding="utf8") as stream:
            stream.write(payload)
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def main(argv=None):
    parser=argparse.ArgumentParser(prog="python -m atlas_lang")
    parser.add_argument("--version",action="version",version=__version__)
    sub=parser.add_subparsers(dest="command",required=True)
    one=sub.add_parser("compile")
    one.add_argument("source",type=Path)
    one.add_argument("--emit-json",type=Path)
    many=sub.add_parser("validate")
    many.add_argument("directory",type=Path)
    args=parser.parse_args(argv)
    try:
        if args.command=="compile":
            if args.source.suffix.lower()!=".atl":
                raise ValueError("expected an .atl input file")
            data=document(args.source)
            if not data["ok"]:
                print(json.dumps(data["diagnostics"],ensure_ascii=False),file=sys.stderr)
                return 1
            emit(data,args.emit_json)
            return 0
        files=sorted(args.directory.rglob("*.atl"))
        if not args.directory.is_dir() or not files:
            raise ValueError("no .atl files to validate")
        valid=True
        for path in files:
            data=document(path)
            print(json.dumps({key:data[key] for key in ("source","ok","diagnostics")},ensure_ascii=False))
            valid=valid and data["ok"]
        return 0 if valid else 1
    except (OSError,ValueError,TypeError,RecursionError) as exc:
        print(f"ATLAS: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
