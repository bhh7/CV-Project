"""Compatibility entry point for part2.quality_evaluation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from part2.quality_evaluation import *

if __name__ == '__main__':
    main()
