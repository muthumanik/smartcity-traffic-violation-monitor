#!/usr/bin/env bash
# Saves the system packages installed in THIS session to /kaggle/working/deps_cache.tar.zst,
# so the next session restores them in about a minute instead of reinstalling (~15 min).
# Needs Settings -> Persistence -> Files only. Run it after a full install
# (kaggle_session.sh tells you when). Takes about 5 min; T4 only.
set -uo pipefail
W=${SC_WORK:-/kaggle/working}  # override only for testing
cd "$W"

# Packages installed by apt/dpkg today or yesterday (UTC), from the dpkg log.
PKGS=$(grep -h " install " /var/log/dpkg.log 2>/dev/null |
       grep -E "^($(date -u +%F)|$(date -u -d yesterday +%F))" | awk '{print $4}' | sort -u)
N=$(echo "$PKGS" | grep -c . || true)
echo "packages installed in this session: $N"
if [ "$N" -lt 50 ]; then
  echo "Too few: this session restored the cache instead of installing. Keeping the existing cache."
  ls -lh deps_cache.tar.zst 2>/dev/null
  exit 0
fi

for p in $PKGS; do dpkg -L "$p" 2>/dev/null; done | sort -u | while read -r f; do
  if [ -f "$f" ] || [ -L "$f" ]; then echo "$f"; fi
done > /tmp/files.txt
# Drop what we never use: static libraries (4 GB), docs, samples, Python bindings,
# TensorRT builder code for GPUs other than the T4 (sm75), and the Nsight profilers.
grep -vE '\.a$|^/usr/share/(doc|man|info)/|/samples/|python3|builder_resource_sm(80|86|89|90|100|120)|nsight' \
  /tmp/files.txt > /tmp/files_t4.txt
echo "files kept: $(wc -l < /tmp/files_t4.txt) of $(wc -l < /tmp/files.txt)"

if ! command -v zstd > /dev/null; then apt-get install -y -qq zstd > /dev/null 2>&1; fi
cp "$(command -v zstd)" "$W/zstd" && chmod +x "$W/zstd"
tar -cf - -T /tmp/files_t4.txt 2>/dev/null | "$W/zstd" -T0 -3 -q -o deps_cache.tar.zst.new &&
  mv deps_cache.tar.zst.new deps_cache.tar.zst
ls -lh deps_cache.tar.zst zstd
echo "Saved. Stop the session normally so Kaggle keeps /kaggle/working."
