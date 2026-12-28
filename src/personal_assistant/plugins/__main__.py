"""`python -m personal_assistant.plugins plugins list|show|trust|enable|disable|category|result|conformance` (the same
as `pa plugins ...`)."""

import sys

from personal_assistant.plugins.cli import main

sys.exit(main())
