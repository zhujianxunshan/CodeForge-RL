#!/bin/sh
# Run against an installed wheel or a source checkout with PYTHONPATH=src.
set -eu
python_bin=${PYTHON:-python3}
check_dir=$(mktemp -d)
trap 'rm -rf "$check_dir"' EXIT
forge() { "$python_bin" -m codeforge "$@"; }

"$python_bin" -m unittest discover -s tests -v
forge demo --out "$check_dir/demo"
forge validate --tasks "$check_dir/demo/tasks.jsonl"
forge build-data --input "$check_dir/demo/trajectories.jsonl" --out "$check_dir/train"
diff -ru "$check_dir/demo/train" "$check_dir/train"
tail -n +3 examples/report.md | diff -u - "$check_dir/demo/evaluation/report.md"
for file in private/prepared/audit.json scratch/rows.jsonl.gz scratch/data.jsonl.meta.json; do
    git check-ignore --no-index -q "$file"
done
