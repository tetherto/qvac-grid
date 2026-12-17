#!/usr/bin/env python3
"""Extract the unchanged FlashInfer globaltimer device function for the sidecar."""
import ast
def extract(source,spec):
    tree=ast.parse(source)
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==spec['source_function'])
    value=next(ast.literal_eval(n.value) for n in function.body if isinstance(n,ast.Assign) and
               any(isinstance(t,ast.Name) and t.id==spec['source_variable'] for t in n.targets))
    start=value.index('__global__ void '+spec['kernel'])
    begin=value.index('{',start);end=begin+1;depth=1
    while depth:
        depth+=(value[end]=='{')-(value[end]=='}');end+=1
    return value[start:end]

if __name__ == "__main__":
    raise SystemExit("Globaltimer now compiles through the runtime sidecar; no diagnostic cubin is packaged.")
