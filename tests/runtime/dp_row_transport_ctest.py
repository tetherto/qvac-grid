#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import sys
# argv[2]: the variable naming the package (default the DeepSeek V4.1 one).
package_var=sys.argv[2] if len(sys.argv)>2 else 'QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE'
package=os.environ.get(package_var)
world=os.environ.get('QVAC_GRID_TEST_DP_ROW_TRANSPORT_WORLD')
width=os.environ.get('QVAC_GRID_TEST_DP_ROW_TRANSPORT_WIDTH')
if not package or not world or not width or not Path(package,'manifest.json').is_file():
    print(f'QVAC_GRID_TEST_SKIPPED: package ({package_var})/world/row-width inputs missing')
    sys.exit(77)
sys.exit(subprocess.run([sys.argv[1],world,str(Path(package,'manifest.json')),package,width]).returncode)
