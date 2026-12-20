"""Check the flat workbench manifest and the relocated install with isolated Python."""
import argparse
import ast
from graphlib import TopologicalSorter
import importlib
from pathlib import Path
import shutil
import sys
import tempfile


def imports(path):
    # Include local imports inside functions. Some are used only on replay.
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.partition('.')[0]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise RuntimeError(f'{path.name} uses a package-relative import')
            yield node.module.partition('.')[0]


def check(directory):
    files = {p.stem: p for p in directory.glob('*.py')}
    graph = {}
    for name, path in files.items():
        deps = set(imports(path)) - sys.stdlib_module_names
        missing = deps - files.keys()
        if missing:
            raise RuntimeError(f'{name} requires missing modules {sorted(missing)}')
        graph[name] = deps
    # Keep the static import graph acyclic. Lazy GUI registry edges are
    # exercised separately, against the actual installed provider modules.
    sys.path.insert(0, str(directory))
    for name in TopologicalSorter(graph).static_order():
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != files[name].resolve():
            raise RuntimeError(f'{name} was imported outside the workbench')
    import gui_view
    for kind, (name, schema) in gui_view.PROVIDERS.items():
        if name not in files:
            raise RuntimeError(f'{kind} has no installed provider')
        provider = gui_view.provider(kind)
        actual = provider.VIEW if kind == 'native-periodic' else provider.SCHEMA
        if actual != schema or not callable(provider.build):
            raise RuntimeError(f'{kind} provider contract mismatch')
    print(f'PASS {len(files)} workbench modules, {len(gui_view.PROVIDERS)} GUI providers')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest', nargs='+', type=Path)
    source.add_argument('--installed', type=Path)
    args = parser.parse_args()
    if args.installed:
        check(args.installed.resolve(strict=True))
        return
    with tempfile.TemporaryDirectory(prefix='eonopt layout ') as tmp:
        for path in args.manifest:
            target = Path(tmp)/path.name
            if target.exists():
                raise RuntimeError(f'duplicate workbench file {path.name}')
            shutil.copyfile(path, target)
        check(Path(tmp))


if __name__ == '__main__':
    main()
