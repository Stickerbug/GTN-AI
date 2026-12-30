#!/bin/bash
# Validate and unpack one trusted archive produced by gtn_ai.p3.bundle.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
bundle=${1:?supply a bundle path relative to the installation directory}
digest=${2:?supply the local SHA256 of this bundle}
[[ $digest =~ ^[a-f0-9]{64}$ ]]
echo "$digest  $bundle" | sha256sum -c -
mkdir -p releases runs
dir="$root/releases/$digest"
if [[ ! -d $dir ]]; then
    work=$(mktemp -d "$root/releases/.stage.XXXXXXXX")
    unzip -q "$bundle" -d "$work"
    (cd "$work" && sha256sum --quiet -c SHA256SUMS)
    mv -Tn "$work" "$dir"
fi
(cd "$dir" && sha256sum --quiet -c SHA256SUMS)
printf 'Verified %s\n' "$dir"
