"""Print the pip pins of the upstream environment.yml as a constraints file."""
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as handle:
    env = yaml.safe_load(handle)
for entry in env["dependencies"]:
    if isinstance(entry, dict):
        print("\n".join(entry["pip"]))
