#!/bin/sh
# Run against an installed wheel or a source checkout with PYTHONPATH=src.
set -eu
python_bin=${PYTHON:-python3}
check_dir=$(mktemp -d)
trap 'rm -rf "$check_dir"' EXIT
forge() { "$python_bin" -m codeforge "$@"; }

"$python_bin" -m unittest discover -s tests -v
forge demo --out "$check_dir/demo"
forge init "$check_dir/study"
study="$check_dir/study/experiment.json"
forge experiment --config "$study" --dry-run
test ! -e "$check_dir/study/runs"
forge experiment --config "$study" --until collect
forge experiment --config "$study" --resume
test -s "$check_dir/study/runs/first/report/report.html"
grep -q 'Teaching example' "$check_dir/study/runs/first/report/report.html"
grep -q 'Source changes' "$check_dir/study/runs/first/report/report.html"
forge validate --tasks "$check_dir/demo/tasks.jsonl"
forge build-data --input "$check_dir/demo/trajectories.jsonl" --out "$check_dir/train"
diff -ru "$check_dir/demo/train" "$check_dir/train"
for source in first repair; do
    forge build-data --input "$check_dir/demo/trajectories.jsonl" --sft-source "$source" --out "$check_dir/$source"
    test -s "$check_dir/$source/audit.json"
    for pool in dpo grpo review; do
        cmp "$check_dir/train/$pool.jsonl" "$check_dir/$source/$pool.jsonl"
    done
done
test "$(wc -l < "$check_dir/first/sft.jsonl")" -eq 2
test "$(wc -l < "$check_dir/repair/sft.jsonl")" -eq 1
tail -n +3 examples/report.md | diff -u - "$check_dir/demo/evaluation/report.md"
if test -e .git; then
    for file in private/prepared/audit.json scratch/rows.jsonl.gz scratch/data.jsonl.meta.json scratch/report.html \
        inbox/000001.request.json inbox/000001.reply.json; do
        git check-ignore --no-index -q "$file"
    done
fi
