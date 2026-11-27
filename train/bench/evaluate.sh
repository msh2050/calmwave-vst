#!/bin/bash
# Score networks on the benchmark: the generated sounds and the real ESC-50 recordings.
#
# usage: bench/evaluate.sh name=model.bin [name=model.bin ...]
# The classic trackers and the network built into the engine are always included for comparison.
# Run it from the train folder after `python bench/make_bench.py` and `python bench/make_bench.py --real`.
set -e
cd "$(dirname "$0")/.."
BENCH=../dsp/../target/release/examples/bench.exe
(cd ../dsp && cargo build --release --example bench 2>&1 | tail -1)

args_synth=(classic=data/bench/out_classic builtin=data/bench/out_builtin)
args_real=(classic=data/bench/real_classic builtin=data/bench/real_builtin)
$BENCH data/bench/set data/bench/out_classic --classic
$BENCH data/bench/set data/bench/out_builtin
if [ -d data/bench/real ]; then
  $BENCH data/bench/real data/bench/real_classic --classic
  $BENCH data/bench/real data/bench/real_builtin
fi
for spec in "$@"; do
  name=${spec%%=*}; model=${spec#*=}
  $BENCH data/bench/set data/bench/out_$name --model "$model"
  args_synth+=("$name=data/bench/out_$name")
  if [ -d data/bench/real ]; then
    $BENCH data/bench/real data/bench/real_$name --model "$model"
    args_real+=("$name=data/bench/real_$name")
  fi
done
args_clean=(classic=data/bench/clean_classic builtin=data/bench/clean_builtin)
python bench/clean_check.py make > /dev/null
$BENCH data/bench/clean data/bench/clean_classic --classic
$BENCH data/bench/clean data/bench/clean_builtin
for spec in "$@"; do
  name=${spec%%=*}; model=${spec#*=}
  $BENCH data/bench/clean data/bench/clean_$name --model "$model"
  args_clean+=("$name=data/bench/clean_$name")
done
echo; echo "================ generated sirens, fans, music ================"
python bench/score.py data/bench/set "${args_synth[@]}"
if [ -d data/bench/real ]; then
  echo; echo "================ real ESC-50 recordings (never trained on) ================"
  python bench/score.py data/bench/real "${args_real[@]}"
fi
echo; echo "================ clean speech, nothing to remove (the voice must survive) ================"
python bench/clean_check.py score "${args_clean[@]}"
