#!/usr/bin/env bash
# Scratch CI job, not for merge. bash ci_fl/run_fl.sh: the cards_1203b card method (ab_b08.sh) on one CI P150b runner = one session.
# Arms ci_fl/arms (P T P_s4 T_s4 ... P_s52 T_s52), device files ci_fl/files.txt (tt_metal/hw + tt_metal/tt-llk diff P..T, plus trisck.cc),
# variants ci_fl/v/<arm>/ (+ .absent). Pass p runs every arm once, order arms[(j+p) % n], one pytest process per arm-run with all ids,
# own JIT cache per arm. Each arm-run's prof_plugin jsonl is printed as gzip+base64 chunks (CIFL B lines) for get_fl.sh.
# A timeout kill or any non-zero rc makes the session VOID (no card reset on CI); get_fl.sh refuses VOID or incomplete sessions.
set +e +o pipefail
W=${CIAB_W:-/work}; cd $W; export TT_METAL_HOME=$W; S=$W/ci_fl; OUT=$W/generated/cifl; rm -rf $OUT; mkdir -p $OUT
N=$(cat $S/passes); read -r -a A < $S/arms; n=${#A[@]}; TMO=$(cat $S/tmo); DL=${CIFL_DEADLINE_S:-6000}; T0=$(date +%s)
rm -rf ${HOME:?}/.cache/tt-metal-cache /tmp/tt-metal-cache 2>/dev/null
SP=$(cd /tmp && env -u PYTHONPATH python3 -c "import ttnn, os; print(os.path.dirname(os.path.dirname(os.path.abspath(ttnn.__file__))))")
echo "CIFL HOST $(hostname) $(date -u +%FT%TZ) head $(git log -1 --format=%H) package $SP passes $N arms ${A[*]} tmo $TMO"
PKGV=$(env -u PYTHONPATH python3 -c "import importlib.metadata as m; print(m.version('ttnn'))" 2>/dev/null); SO=$(find $SP -name '_ttnn*.so' 2>/dev/null | head -1); PKGSHA=none; [[ -n $SO ]] && PKGSHA=$(sha256sum $SO | cut -c1-16)
MAN="runner=$(hostname) package_version=${PKGV:-none} package_sha=$PKGSHA requested_head=${CIFL_REQ_HEAD:-unset} head=$(git log -1 --format=%H)"
echo "CIFL MANIFEST $MAN"; echo "$MAN" > $OUT/manifest.txt
[[ -e $S/aa ]] && echo "CIFL AA 1"
cat $S/ARMS.txt | sed 's/^/CIFL ARMS /'
: > $OUT/pkg.txt; [[ -d $SP && $SP != $W ]] && find $SP -type f \( -path '*/tt_metal/hw/*' -o -path '*/tt-llk/*' \) 2>/dev/null | grep -v "^$W/" > $OUT/pkg.txt
declare -A PK; np=0
while read -r rel; do PK[$rel]=$(grep -E "/${rel//./\\.}\$" $OUT/pkg.txt); np=$((np + $(echo ${PK[$rel]} | wc -w))); done < $S/files.txt
echo "CIFL FILES $(wc -l < $S/files.txt) device files, $np package copies"
use() { while read -r rel; do
  if grep -qxF "$rel" $S/v/$1/.absent; then rm -f "${W:?}/$rel"; for p in ${PK[$rel]}; do rm -f "$p"; done
  else mkdir -p "$(dirname "$W/$rel")"; cp "$S/v/$1/$rel" "$W/$rel"; for p in ${PK[$rel]}; do cp "$S/v/$1/$rel" "$p"; done; fi
  done < $S/files.txt; }
for a in "${A[@]}"; do use $a; echo "CIFL VARIANT $a $(while read -r rel; do cat $W/$rel 2>/dev/null; done < $S/files.txt | md5sum | cut -c1-8)"; done
export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 PYTHONPATH=$W:$W/ttnn:$W/tools:$S OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mapfile -t ID < <(grep -v '^#' $S/ids.txt | grep .)
void=0; ok=0
for p in $(seq 0 $((N-1))); do for j in $(seq 0 $((n-1))); do a=${A[$(( (j+p) % n ))]}
  el=$(( $(date +%s) - T0 )); if (( el > DL )); then echo "CIFL DEADLINE pass$p $a elapsed $el"; void=1; break 2; fi
  use $a; export TT_METAL_CACHE=$OUT/cache_$a TT_METAL_PROFILER_DIR=$OUT/prof_$a; mkdir -p $TT_METAL_CACHE; rm -rf $TT_METAL_PROFILER_DIR; mkdir -p $TT_METAL_PROFILER_DIR
  j_=$OUT/p${p}_$a.jsonl; t1=$(date +%s)
  PROF_OUT=$j_ timeout -k 20 $TMO python3 -m pytest -p prof_plugin -q --no-header -p no:cacheprovider "${ID[@]}" > $OUT/p${p}_$a.log 2>&1; rc=$?
  dt=$(( $(date +%s) - t1 )); r=0; [[ -e $j_ ]] && r=$(wc -l < $j_)
  if [[ $rc == 124 || $rc == 137 ]] || (( dt >= TMO )); then st=KILL; elif [[ $rc != 0 ]]; then st=FAIL; elif (( r == 0 )); then st=EMPTY; else st=ok; ok=$((ok+1)); fi
  echo "CIFL RUN pass$p $a rc=$rc ${dt}s records $r status=$st $(grep -aE '[0-9]+ (passed|failed|error)' $OUT/p${p}_$a.log | tail -1)"
  [[ $st != ok ]] && { grep -a -m5 -E '^(FAILED|ERROR)|Error' $OUT/p${p}_$a.log | cut -c1-200; void=1; }
  [[ -s $j_ ]] && gzip -c $j_ | base64 -w 3000 | awk -v p=$p -v a=$a '{print "CIFL B " p " " a " " NR " " $0}'
  [[ $st == KILL ]] && { echo "CIFL KILL pass$p $a: session VOID"; break 2; }
done; done
# guards: P vs T ELFs must differ (the swap reaches the compiler); each shift arm's trisc kernel_main sits <shift> above P's / T's
python3 $S/elfpair.py $OUT/cache_${A[0]} $OUT/cache_${A[1]} PT_end
python3 $S/shiftchk.py $OUT "${A[@]}"
echo "CIFL DONE $(date -u +%FT%TZ) $(( $(date +%s) - T0 ))s ok=$ok void=$void"
exit $void
