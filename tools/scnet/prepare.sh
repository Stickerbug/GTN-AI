#!/bin/bash
# Install only in this user's Phelren directory. Never submit a job here.
set -eo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
mkdir -p bundles releases packages runs
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module purge
module load compiler/dtk/26.10 mpi/openmpi/5.0.3/gcc-8.5.0/shca
set -u
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
py="$root/env-dtk2610/bin/python"
if ! test -x "$py"; then
    /usr/local/python3.12/bin/python3 -m venv "$root/env-dtk2610"
fi
url='https://download.sourcefind.cn:65024/file/4/pytorch/DAS2.0/torch-2.11.0+dtk2610.2611121723.gc86da8-cp312-cp312-manylinux_2_28_x86_64.whl'
digest=1a7371e2b033a3822bc69497677a40bb9fadab0387bd3863e3f1431cca00737b
wheel=packages/${url##*/}
if ! test -f "$wheel"; then
    # New curl processes resume from disk, including after a slow connection.
    for attempt in {1..15}; do
        if curl -fLsS --connect-timeout 15 --speed-time 60 --speed-limit 160000 \
             -C - "$url" -o "$wheel.part"; then
            break
        fi
        sleep 5
    done
    echo "$digest  $wheel.part" | sha256sum -c -
    mv -n "$wheel.part" "$wheel"
fi
echo "$digest  $wheel" | sha256sum -c -
"$py" -m pip --disable-pip-version-check install --no-cache-dir --no-compile --only-binary=:all: \
    -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
"$py" -m pip --disable-pip-version-check install --no-deps --no-index --no-cache-dir --no-compile "$wheel"
"$py" -m pip check
"$py" -m pip freeze > packages/installed.txt
# Resolve extension symbols too. The 4.x MPI library has the right soname
# but lacks MPIX_Query_rocm_support. Supply CPython only to this linker check.
LD_PRELOAD=/usr/local/python3.12/lib/libpython3.12.so.1.0 \
    ldd -r env-dtk2610/lib/python3.12/site-packages/torch/_C.*.so > packages/runtime-libs.txt 2>&1
if grep -E 'not found|undefined symbol' packages/runtime-libs.txt; then
    echo "Unresolved symbols or libraries. Check DTK and OpenMPI before scheduling." >&2
    exit 1
fi
