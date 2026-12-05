#!/usr/bin/env bash
# L0-Compliant RoboTwin 2.0 Dataset Downloader for `lyouyou` (strictly inside /data/liujiarui/myge_wam/).
# Downloads official `aloha-agilex_clean_50.zip` (~250-350 MB/task, ~15 GB total for all 50 tasks)
# via https://hf-mirror.com with resume (-C -) and parallel jobs (-P 4), then extracts cleanly.
#
# Usage:
#   bash scripts/lyouyou_download_robotwin50.sh dev10    # Dev-10 tasks (~3 GB)
#   bash scripts/lyouyou_download_robotwin50.sh all50    # All 50 RoboTwin 2.0 tasks (~15 GB)
#   bash scripts/lyouyou_download_robotwin50.sh rand10   # Dev-10 demo_randomized_500 (~50 GB)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lyouyou_env.sh"

MODE="${1:-dev10}"
ZIP_ROOT="${MYGE_WAM_ROOT}/datasets/robotwin2.0_zips"
OUT_ROOT="${MYGE_WAM_ROOT}/datasets/robotwin2.0"
mkdir -p "${ZIP_ROOT}" "${OUT_ROOT}"

DEV10_TASKS=(
    adjust_bottle click_bell handover_block lift_pot stack_blocks_three
    place_container_plate beat_block_hammer move_can_pot open_laptop blocks_ranking_rgb
    put_bottles_dustbin
)

ALL50_TASKS=(
    adjust_bottle beat_block_hammer blocks_ranking_rgb blocks_ranking_size
    click_alarmclock click_bell dump_bin_bigbin grab_roller handover_block
    handover_mic hanging_mug lift_pot move_can_pot move_pillbottle_pad
    move_playingcard_away move_stapler_pad open_laptop open_microwave
    pick_diverse_bottles pick_dual_bottles place_a2b_left place_a2b_right
    place_bread_basket place_bread_skillet place_burger_fries place_can_basket
    place_cans_plasticbox place_container_plate place_dual_shoes place_empty_cup
    place_fan place_mouse_pad place_object_basket place_object_scale
    place_object_stand place_phone_stand place_shoe press_stapler
    put_bottles_dustbin put_object_cabinet rotate_qrcode scan_object
    shake_bottle_horizontally shake_bottle stack_blocks_three stack_blocks_two
    stack_bowls_three stack_bowls_two stamp_seal turn_switch
)

case "${MODE}" in
    dev10)  TASKS=("${DEV10_TASKS[@]}"); ZIP_NAME="aloha-agilex_clean_50.zip" ;;
    all50)  TASKS=("${ALL50_TASKS[@]}"); ZIP_NAME="aloha-agilex_clean_50.zip" ;;
    rand10) TASKS=("${DEV10_TASKS[@]}"); ZIP_NAME="aloha-agilex_randomized_500.zip" ;;
    *) echo "Usage: $0 [dev10|all50|rand10]" >&2; exit 2 ;;
esac

echo "[RoboTwin Download] mode=${MODE} tasks=${#TASKS[@]} file=${ZIP_NAME}"
echo "  zip_root=${ZIP_ROOT}"
echo "  out_root=${OUT_ROOT}"

for task in "${TASKS[@]}"; do
    mkdir -p "${ZIP_ROOT}/${task}" "${OUT_ROOT}/${task}"
    zip_path="${ZIP_ROOT}/${task}/${ZIP_NAME}"
    url="https://hf-mirror.com/datasets/TianxingChen/RoboTwin2.0/resolve/main/dataset/${task}/${ZIP_NAME}"
    echo "[DL] ${task}/${ZIP_NAME}"
    curl -fL --silent --show-error --retry 4 --retry-delay 3 -C - -o "${zip_path}" "${url}"
    if [[ ! -f "${OUT_ROOT}/${task}/.${ZIP_NAME}.extracted" ]]; then
        PYTHONNOUSERSITE=1 "${OPENWAM_PYTHON_RO}" -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); z.extractall(sys.argv[2])" "${zip_path}" "${OUT_ROOT}/${task}"
        touch "${OUT_ROOT}/${task}/.${ZIP_NAME}.extracted"
        echo "[OK] extracted ${task}/${ZIP_NAME}"
    else
        echo "[SKIP] already extracted ${task}/${ZIP_NAME}"
    fi
done

echo "=== ROBOWIN DOWNLOAD SUMMARY (${MODE}) ==="
du -sh "${ZIP_ROOT}" "${OUT_ROOT}"
