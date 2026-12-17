#!/usr/bin/env python3
"""Opt-in full TP8-rank checkpoint loading test; does not launch TP workers."""
import os
from pathlib import Path
import subprocess
import sys

model=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_MODEL')
package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
if os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_LOAD')!='1' or not model or not package or not Path(model,'config.json').is_file() or not Path(package,'manifest.json').is_file():
    print('QVAC_GRID_TEST_SKIPPED: opt-in, checkpoint or package missing')
    sys.exit(77)
sys.exit(subprocess.run([sys.argv[1],model,str(Path(package)/'manifest.json'),package,'0','8']).returncode)
