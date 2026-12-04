#!/usr/bin/env python3
"""AMG physical expert for this published AIR-VLA task."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from run_experts_30 import main
if __name__=='__main__':
    main(['--task', 'long__turn_on_the_stove_and_put_the_yellow_bowl_on_the_stove', *sys.argv[1:]])
