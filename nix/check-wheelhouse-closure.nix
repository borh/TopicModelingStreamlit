{ pkgs }:
let
  fixed = import ./brotli-fix.nix { inherit pkgs; };
in
pkgs.runCommand "topic-modeling-wheelhouse-closure"
  {
    nativeBuildInputs = [
      pkgs.unzip
      pkgs.glibc.bin
    ];
  }
  ''
    for wheel in ${fixed.wheelhouse}/*.whl; do
      unzip -q -o "$wheel" -d wheels
    done
    missing=$(find wheels -type f \( -name '*.so' -o -name '*.so.*' \) -exec ldd {} \; | grep 'not found' | sort -u || true)
    if [ -n "$missing" ]; then
      echo "Libraries the wheels need that the wheelhouse closure lacks:" >&2
      echo "$missing" >&2
      exit 1
    fi
    touch $out
  ''
