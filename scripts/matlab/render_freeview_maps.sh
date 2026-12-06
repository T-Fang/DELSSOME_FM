#!/bin/bash
# PNC E/I DK68 maps drawn by freeview on the fsLR-164k very inflated surface, as the original
# pFIC / DELSSOME paper maps (CBIG_pFIC_draw_surface_maps.m), on a private virtual X display.
#
#   bash scripts/matlab/render_freeview_maps.sh <report_data.mat> <out_dir> [map ...]
#
# map: age_slope, cognition_d, mean_ei (default: all three). report_data.mat is written by
# scripts/pnc_ei_figures.py. Steps: MATLAB writes one annot pair per map and arm
# (pnc_ei_freeview_maps.m 'prepare'), freeview takes four screenshots of each (lateral and
# medial, both hemispheres; ImageMagick trims them as CBIG_TrimFreeviewScreenshotCommand),
# MATLAB assembles them ('assemble'). Output: <out_dir>/<map>_<arm>.png, <out_dir>/<map>_maps.png,
# single views in <out_dir>/views/.
#
# The display: freeview needs an X server. In the sandbox Xvfb cannot create X's unix socket
# (/tmp/.X11-unix is owned by nobody), so it listens on TCP only, and Xorg cannot restrict TCP
# to localhost: the display is reachable from the network while this runs. Access needs the
# MIT cookie written to a private temporary directory (never -ac), and Xvfb is stopped and the
# cookie deleted when the script exits, also on failure.
#
# Claude Code may run exactly this command without a prompt (.claude/settings.local.json). Keep
# it that way: arguments are paths and map names only, never a command to run.
set -euo pipefail

usage() {
    echo "usage: bash scripts/matlab/render_freeview_maps.sh <report_data.mat> <out_dir> [age_slope|cognition_d|mean_ei ...]" >&2
    exit 2
}
die() { echo "render_freeview_maps: $*" >&2; exit 1; }

[ $# -ge 2 ] || usage
[ -f "$1" ] || die "no such file: $1"
mat=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
shift 2
maps=("$@")
[ ${#maps[@]} -gt 0 ] || maps=(age_slope cognition_d mean_ei)
for m in "${maps[@]}"; do
    case "$m" in
        age_slope|cognition_d|mean_ei) ;;
        *) die "unknown map '$m'; expected age_slope, cognition_d or mean_ei" ;;
    esac
done
case "$mat$out" in
    *[\'[:space:]]*) die "paths must not contain quotes or white space: $mat $out" ;;
esac
[ -n "${CBIG_CODE_DIR:-}" ] || die "CBIG_CODE_DIR is not set"
[ -n "${FREESURFER_HOME:-}" ] || die "FREESURFER_HOME is not set"

MATLAB=/apps/matlab/R2025b/bin/matlab
XVFB=/usr/bin/Xvfb
MAGNIFY=3   # freeview screenshot magnification: same framing as the original, 3x the pixels
for exe in "$MATLAB" "$XVFB" /usr/bin/xauth /usr/bin/mcookie /usr/bin/convert "$FREESURFER_HOME/bin/freeview"; do
    [ -x "$exe" ] || die "not found or not executable: $exe"
done
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
surf="$CBIG_CODE_DIR/data/templates/surface/fs_LR_164k/surf"
[ -f "$surf/lh.very_inflated" ] || die "fsLR-164k surfaces not found in $surf"

work=$(mktemp -d "${TMPDIR:-/tmp}/freeview_maps.XXXXXX")   # mode 700: holds the cookie
xpid=""
cleanup() {
    status=$?
    if [ -n "$xpid" ]; then
        kill "$xpid" 2>/dev/null || true
        wait "$xpid" 2>/dev/null || true
    fi
    if [ $status -ne 0 ] && [ -s "$work/Xvfb.log" ]; then
        echo "--- Xvfb log" >&2
        tail -20 "$work/Xvfb.log" >&2
    fi
    rm -rf "$work"
}
trap cleanup EXIT

# a display number with no lock file and no listener on its port
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
disp=""
for d in $(seq 90 199); do
    if [ ! -e "/tmp/.X$d-lock" ] && ! port_open $((6000 + d)); then
        disp=$d
        break
    fi
done
[ -n "$disp" ] || die "no free X display number in 90-199"

export XAUTHORITY="$work/Xauthority"
touch "$XAUTHORITY"
chmod 600 "$XAUTHORITY"
/usr/bin/xauth -q -f "$XAUTHORITY" add ":$disp" MIT-MAGIC-COOKIE-1 "$(/usr/bin/mcookie)"

# software OpenGL (Mesa) for Xvfb's GLX and for freeview: glvnd otherwise picks NVIDIA's EGL,
# which crashes Xvfb (segmentation fault in libEGL_nvidia) on a node without a usable GPU
mesa=(__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
      __GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1)
env "${mesa[@]}" "$XVFB" ":$disp" -auth "$XAUTHORITY" -nolisten unix -nolisten local -listen tcp \
    -screen 0 1600x1200x24 -noreset >"$work/Xvfb.log" 2>&1 &
xpid=$!
for _ in $(seq 1 60); do
    kill -0 "$xpid" 2>/dev/null || die "Xvfb exited during start-up"
    port_open $((6000 + disp)) && break
    sleep 0.5
done
port_open $((6000 + disp)) || die "Xvfb did not listen on port $((6000 + disp)) within 30 s"
echo "Xvfb on display :$disp (TCP port $((6000 + disp)), cookie in $work)"

maplist=$(printf "'%s'," "${maps[@]}")
maplist="{${maplist%,}}"
cd "$work"

# 1. annot files, colour bars, titles (MATLAB without the display: it does not need one)
env -u DISPLAY "$MATLAB" -batch \
    "addpath('$here'); pnc_ei_freeview_maps('prepare', '$mat', '$out', $maplist, '$work')"
[ -s "$work/jobs.txt" ] || die "MATLAB wrote no jobs list"

# 2. freeview screenshots (camera as CBIG_pFIC_draw_surface_maps.m). freeview 7.4 reads the
# white surface beside every surface it loads and exits with status 1 if it is missing; the
# fsLR-164k template folder has it as ?h.white_orig, so the surfaces are linked into a folder
# that has both names.
template="$surf"
surf="$work/surf"
mkdir "$surf"
for hemi in lh rh; do
    ln -s "$template/$hemi.very_inflated" "$surf/$hemi.very_inflated"
    ln -s "$template/$hemi.white_orig" "$surf/$hemi.white"
done
shot() {   # shot <hemi> <annot> <output png> [camera operations after 'dolly 1.6' ...]
    local hemi=$1 annot=$2 png=$3
    shift 3
    rm -f "$work/shot.png"
    local rc=0
    env "${mesa[@]}" DISPLAY="localhost:$disp" timeout 300 "$FREESURFER_HOME/bin/freeview" \
        -f "$surf/$hemi.very_inflated:annot=$annot:color=5,25,5:edgethickness=0" \
        --viewport 3d -cam dolly 1.6 "$@" -ss "$work/shot.png" "$MAGNIFY" \
        </dev/null >"$work/freeview.log" 2>&1 || rc=$?
    if [ $rc -ne 0 ] || [ ! -s "$work/shot.png" ]; then
        cp "$work/freeview.log" "$out/freeview_failure.log"
        [ -s "$work/shot.png" ] && cp "$work/shot.png" "$out/freeview_failure.png"
        die "freeview exit status $rc, screenshot $( [ -s "$work/shot.png" ] && echo written || echo missing ) for $png (log: $out/freeview_failure.log)"
    fi
    # white background as the paper maps (their freeview preferences; this freeview's default is
    # black and the preference is binary Qt data): flood fill pure black (fuzz 0) from each
    # corner that is pure black. The medial wall and the boundaries are the shaded surface colour
    # 5,25,5, never 0,0,0, so only the background changes.
    local w h c px fills=()
    read -r w h < <(/usr/bin/identify -format '%w %h\n' "$work/shot.png")
    for c in "0,0" "$((w - 1)),0" "0,$((h - 1))" "$((w - 1)),$((h - 1))"; do
        px=$(/usr/bin/convert "$work/shot.png" -format "%[pixel:p{$c}]" info:)
        case "$px" in
            "srgb(0,0,0)"|black) fills+=(-draw "color $c floodfill") ;;
        esac
    done
    [ ${#fills[@]} -gt 0 ] || die "no corner of the freeview screenshot is background (0,0,0) for $png"
    /usr/bin/convert "$work/shot.png" -fuzz 0 -fill white "${fills[@]}" -trim +repage "PNG24:$png"
}
views="$out/views"
while read -r name lh rh; do
    shot lh "$lh" "$views/${name}_lh_lateral.png"
    shot lh "$lh" "$views/${name}_lh_medial.png" Azimuth 180
    shot rh "$rh" "$views/${name}_rh_medial.png"
    shot rh "$rh" "$views/${name}_rh_lateral.png" Azimuth 180
    echo "freeview: $name"
done <"$work/jobs.txt"

# 3. combined figures
env -u DISPLAY "$MATLAB" -batch \
    "addpath('$here'); pnc_ei_freeview_maps('assemble', '$mat', '$out', $maplist)"
echo "freeview maps in $out"
