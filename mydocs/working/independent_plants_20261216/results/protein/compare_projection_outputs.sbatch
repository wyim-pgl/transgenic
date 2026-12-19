#!/bin/bash
# Read-only diagnostic on finished search stages. No input to scoring.
set -euo pipefail
umask 077
export LC_ALL=C
cd "${J:?}"
coverage=protein_audit/6344795/coverage.tsv
echo "77dc4a3478a0fdd6afe583955e98a875c57f9c5f14c65fda3010b8db8e89cb5d  $coverage" | sha256sum -c -
out=protein_audit/${SLURM_JOB_ID:?}
mkdir "$out"
table=$out/projection_comparison.tsv
printf 'species\tcontrol_job\taccepted_job\trows\tbusco_full_sha256\tcontrol_omamer_sha256\taccepted_omamer_sha256\tshared_sha256_except_date_run\n' > "$table"
controls=(6344751_0 6344755_1 6344755_2 6344751_3)
total=0
for i in "${!controls[@]}"; do
    old=${controls[$i]}
    new=6344789_$i
    read -r sp n full raw < <(awk -v i="$i" '$1==i && $3=="MP" && $4==$5 {print $2,$4,$11,$12}' "$coverage")
    a=protein_qc/$old
    b=protein_qc/$new
    dir=result/run_embryophyta_odb10
    cmp "$a/$dir/short_summary.txt" "$b/$dir/short_summary.txt"
    cmp "$a/$dir/full_table.tsv" "$b/$dir/full_table.tsv"
    echo "$full  $b/$dir/full_table.tsv" | sha256sum -c -
    echo "$raw  $b/query.omamer" | sha256sum -c -
    for d in "$a" "$b"; do
        grep -qF 'BUSCO analysis done' "$d/busco.stdout"
        grep -qxF 'OMAmer search complete:' "$d/omamer.log"
        f=$d/query.omamer
        test "$(wc -l < "$f")" -eq "$((n+8))"
        sed -n '3p;3q' "$f" | grep -Eq '^!date-run: [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+$'
    done
    # Keep query and database identities, header and every row in the original order.
    shared=$(sed '3d' "$b/query.omamer" | sha256sum | cut -d' ' -f1)
    test "$shared" = "$(sed '3d' "$a/query.omamer" | sha256sum | cut -d' ' -f1)"
    original=$(sha256sum "$a/query.omamer" | cut -d' ' -f1)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$sp" "$old" "$new" "$n" "$full" "$original" "$raw" "$shared" >> "$table"
    total=$((total+n))
done
test "$total" -eq 10402698
test "$(wc -l < "$table")" -eq 5
sha256sum "$table"
echo "PAIRED_SEARCH_OK 4 $total"
