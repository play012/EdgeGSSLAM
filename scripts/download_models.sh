#!/bin/bash
# Downloads the model files into checkpoints/ (about 190 MB). Files already present are kept.
#   orb_vocab.fbow   ORB vocabulary for stella_vslam      github.com/stella-cv/FBoW_orb_vocab
#   DA360_small.pth  DA360 panoramic depth (small)         huggingface.co/hljiang/DA360
#   EdgeTAM-hf/      EdgeTAM, transformers format          huggingface.co/yonigozlan/EdgeTAM-hf
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CK=$ROOT/checkpoints
mkdir -p "$CK/EdgeTAM-hf"

get() {  # get <url> <file> <sha256>
  if [[ ! -s "$2" ]]; then
    echo "downloading $(basename "$2")"
    curl -fL --retry 3 -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
  if [[ -n "$3" ]] && ! echo "$3  $2" | sha256sum --check --status; then
    echo "checksum mismatch: $2 (delete it and run this script again)" >&2
    exit 1
  fi
}

get https://github.com/stella-cv/FBoW_orb_vocab/raw/main/orb_vocab.fbow "$CK/orb_vocab.fbow" \
  310cdf3581b5dd5becfabd75823606e315b1f049f70e51fa23be05021dc4b107
get https://huggingface.co/hljiang/DA360/resolve/main/DA360_small.pth "$CK/DA360_small.pth" \
  cba5dfeeb2199b4a7089a98ce08c7506c1e5ea12b22c3e4ad51cbdb15150dd74
HF=https://huggingface.co/yonigozlan/EdgeTAM-hf/resolve/main
get "$HF/model.safetensors" "$CK/EdgeTAM-hf/model.safetensors" 8858f8e4757b0b96dab8763f296ecffd845efbbbf698f64163cfa20a63d5fff4
for f in config.json preprocessor_config.json processor_config.json video_preprocessor_config.json; do
  get "$HF/$f" "$CK/EdgeTAM-hf/$f" ""
done
echo "models ready in $CK"
