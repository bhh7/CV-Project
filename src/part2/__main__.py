"""Command dispatch for the Part 2 implementation package."""
import argparse
import importlib
import sys

COMMANDS = {
    'refine': 'refinement',
    'quality': 'quality_runner',
    'quality-compact': 'compact_runner',
    'evaluate': 'evaluation',
    'evaluate-quality': 'quality_evaluation',
    'select-keyframes': 'keyframes',
    'check-exports': 'export_validation',
}

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    selected = parser.parse_args(args[:1])
    previous = sys.argv
    try:
        sys.argv = [f'{parser.prog} {selected.command}', *args[1:]]
        return importlib.import_module('part2.' + COMMANDS[selected.command]).main()
    finally:
        sys.argv = previous

if __name__ == '__main__':
    main()
