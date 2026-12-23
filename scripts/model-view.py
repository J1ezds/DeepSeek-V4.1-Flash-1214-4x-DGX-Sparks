#!/usr/bin/env python3
"""Expose just the indexed checkpoint to the engine's directory scanner."""
import json, pathlib, sys
base=pathlib.Path(sys.argv[1]).resolve()
dst=pathlib.Path(sys.argv[2])
if base.name!='DeepSeek-V4.1-Flash-1214-Uncensored' or base.name!=dst.name:raise ValueError("wrong model")
idx=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
names=set(idx.values())
if names!={f'model-{n:05d}-of-00048.safetensors' for n in range(1,49)}:
 raise ValueError("expected 48 official shards")
dst.mkdir(parents=True,exist_ok=True)
names.update(['model.safetensors.index.json','config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja'])
for name in sorted(names):
 path=base/name
 if not path.is_file():raise FileNotFoundError(path)
 new=dst/name
 if not new.is_symlink():new.symlink_to(path)
 if not new.samefile(path): raise ValueError(new)
if set(p.name for p in dst.iterdir())!=names: raise ValueError('extra files in '+str(dst))
print('Index OK:',len(idx),'tensors, 48 shards',file=sys.stderr)
