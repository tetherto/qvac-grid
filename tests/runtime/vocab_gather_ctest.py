#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import sys
package=os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE')
world=os.environ.get('QVAC_GRID_TEST_VOCAB_GATHER_WORLD')
width=os.environ.get('QVAC_GRID_TEST_VOCAB_GATHER_WIDTH')
if not package or not world or not width or not Path(package,'manifest.json').is_file():
    print('QVAC_GRID_TEST_SKIPPED: package/world/local-width inputs missing')
    sys.exit(77)
sys.exit(subprocess.run([sys.argv[1],world,str(Path(package,'manifest.json')),package,width]).returncode)
