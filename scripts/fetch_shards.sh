#!/bin/bash
# Standalone ClimbMix shard fetcher.
#
# Why this exists: the Python downloader depends on the system resolver, which
# on this machine returns poisoned answers for huggingface.co, and its retries
# tear down connections in a way that wastes a lot of time through a slow/flaky
# proxy. This script instead:
#   * resolves via DNS-over-HTTPS (curl --doh-url), so no poisoning
#   * resumes with `curl -C -` into a .tmp file
#   * aborts stalled transfers (--speed-limit/--speed-time) and immediately
#     resumes, instead of hanging
#   * verifies the final size against Content-Length before renaming
#
# Usage:
#   ./scripts/fetch_shards.sh [start] [end] [parallel]
# Defaults: 0 169 6   (also always fetches the val shard 6542 when end >= 169)
#
# Env:
#   NANOCHAT_DATA_URL  mirror/origin base URL
#   NANOCHAT_BASE_DIR  cache root (default ~/.cache/nanochat)
#   NANOCHAT_DOH       DoH endpoint (default https://1.1.1.1/dns-query)

set -u

BASE="${NANOCHAT_DATA_URL:-https://hf-mirror.com/datasets/karpathy/climbmix-400b-shuffle/resolve/main}"
DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}/base_data_climbmix"
# DoH avoids the flaky/poisoned system resolver; doh.pub is reachable from CN
# as well as through a proxy. Set NANOCHAT_DOH= to disable it entirely.
DOH="${NANOCHAT_DOH-https://doh.pub/dns-query}"
START="${1:-0}"
END="${2:-169}"
PAR="${3:-6}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-60}"

mkdir -p "$DIR"

remote_size() {
    local doh_opt=()
    if [ -n "$DOH" ]; then
        doh_opt=(--doh-url "$DOH")
    fi
    curl -sSIL "${doh_opt[@]}" --max-time 30 "$BASE/$1" \
        | awk 'BEGIN{IGNORECASE=1} /^content-length:/{gsub("\r","");v=$2} END{print v}'
}

fetch_one() {
    local i="$1"
    local name out tmp part attempt code want have got
    local doh_opt=()
    if [ -n "$DOH" ]; then
        doh_opt=(--doh-url "$DOH")
    fi
    name=$(printf 'shard_%05d.parquet' "$i")
    out="$DIR/$name"
    tmp="$out.tmp"
    part="$out.part"

    if [ -f "$out" ]; then
        return 0
    fi

    # We manage the range ourselves instead of relying on `curl -C -`: some
    # CDNs answer the resume request with a full 200 response, and `-C -` then
    # appends the whole file again, growing the .tmp past the real size and
    # looping forever.
    attempt=1
    while [ "$attempt" -le "$MAX_ATTEMPTS" ]; do
        want=$(remote_size "$name")
        have=0
        if [ -f "$tmp" ]; then
            have=$(stat -c %s "$tmp")
        fi

        # repair an oversized/corrupt partial (bytes from a restarted transfer)
        if [ -n "$want" ] && [ "$have" -gt "$want" ]; then
            echo "reset $name (partial $have > expected $want bytes)"
            rm -f "$tmp"
            have=0
        fi

        if [ -n "$want" ] && [ "$want" != "0" ] && [ "$have" = "$want" ]; then
            mv "$tmp" "$out"
            echo "OK    $name ($have bytes)"
            return 0
        fi

        rm -f "$part"
        code=$(curl -sSL "${doh_opt[@]}" -r "${have}-" -o "$part" -w '%{http_code}' \
            --connect-timeout 20 --speed-limit 20480 --speed-time 45 \
            --max-time 3600 "$BASE/$name" 2>/dev/null || echo "000")

        got=0
        if [ -f "$part" ]; then
            got=$(stat -c %s "$part")
        fi

        case "$code" in
            206) cat "$part" >> "$tmp" ;;      # partial content: append it
            200) mv "$part" "$tmp" ;;          # range ignored: it is the whole file
            416) : ;;                          # already complete, verified below
            *) [ "$got" -gt 0 ] && cat "$part" >> "$tmp" ;; # keep what arrived
        esac
        rm -f "$part"

        want=$(remote_size "$name")
        have=0
        if [ -f "$tmp" ]; then
            have=$(stat -c %s "$tmp")
        fi
        if [ -n "$want" ] && [ "$want" != "0" ] && [ "$have" = "$want" ]; then
            mv "$tmp" "$out"
            echo "OK    $name ($have bytes)"
            return 0
        fi

        echo "retry $name #$attempt (have ${have}/${want:-?}, http $code)"
        attempt=$((attempt + 1))
        sleep 2
    done

    echo "FAIL  $name (gave up after $MAX_ATTEMPTS attempts)"
    return 1
}

export -f fetch_one
export -f remote_size
export BASE DIR DOH MAX_ATTEMPTS

echo "endpoint : $BASE"
echo "resolver : $DOH"
echo "target   : $DIR"
echo "shards   : $START..$END with $PAR parallel"
echo

TOTAL=$((END - START + 1))
if [ "$END" -ge 169 ]; then
    TOTAL=$((TOTAL + 1)) # plus the val shard
fi

# periodic progress line, so `tail -f` on the log shows it is alive
(
    while :
    do
        sleep 15
        n=$(ls "$DIR"/*.parquet 2>/dev/null | wc -l)
        b=$(du -sb "$DIR" 2>/dev/null | cut -f1)
        ts=$(date '+%H:%M:%S')
        awk -v n="$n" -v t="$TOTAL" -v b="${b:-0}" -v ts="$ts" \
            'BEGIN{printf "[shards] %s  %d/%d (%.1f%%)  %.2f GB on disk\n", ts, n, t, n/t*100, b/1e9}'
    done
) &
REPORTER=$!
trap 'kill $REPORTER 2>/dev/null' EXIT INT TERM

if [ "$END" -ge 169 ]; then
    # the val shard is always the last one
    { seq "$START" "$END"; echo 6542; } | xargs -P "$PAR" -I{} bash -c 'fetch_one {}'
else
    seq "$START" "$END" | xargs -P "$PAR" -I{} bash -c 'fetch_one {}'
fi
