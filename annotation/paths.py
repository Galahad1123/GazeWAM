"""Allow annotation scripts to run directly without an editable installation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazewam.paths import *
