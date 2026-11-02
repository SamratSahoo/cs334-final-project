#!/usr/bin/env bash
# Run this on the robodorm computer, with the Gita powered on. It collects what
# the dashboard needs and cannot find out from a laptop: how the course's
# gita_test node actually commands the robot, and how EE-IoT is set up.
#
#   bash gita_probe.sh            run from the folder with docker-compose.yaml
#
# It only reads. It writes gita_probe_report.txt beside itself and sends no drive
# commands. Wi-Fi passwords are not collected: `nmcli` hides them unless asked
# with -s, and this script does not ask. If EE-IoT access is needed on a laptop,
# get it from course staff.
#
# Have a quick look through the report before sharing it. It includes the
# gita_test source, in case that contains anything that should stay private.
set -uo pipefail

report="$PWD/gita_probe_report.txt"
service="${GITA_SERVICE:-ros2_foxy}"
: >"$report"

section() { printf '\n========== %s ==========\n' "$1" | tee -a "$report"; }
run() {
    printf '\n$ %s\n' "$*" >>"$report"
    timeout 20 "$@" >>"$report" 2>&1 || printf '(exit %s)\n' "$?" >>"$report"
}

section "Network on this computer"
run hostname
run ip -4 -brief address
run ip route
run iwgetid -r
run nmcli -f NAME,TYPE,DEVICE connection show --active
# Non-secret settings only: hidden SSID, security type, and addressing.
run nmcli -f 802-11-wireless.ssid,802-11-wireless.hidden,802-11-wireless.mac-address-blacklist,802-11-wireless-security.key-mgmt,ipv4.method connection show EE-IoT

section "Can EE-IoT reach the mocap computers?"
# If these answer, one laptop may be able to reach both Gita and Motive.
for host in 172.24.68.67 172.24.68.77 172.24.69.66 172.24.69.102 172.24.69.108; do
    run ping -c 2 -W 1 "$host"
done

section "ROS environment on this computer"
env | grep -E '^(ROS_|RMW_|CYCLONEDDS|FASTRTPS|FASTDDS)' >>"$report"

section "Docker"
run docker compose ps
run docker ps --format '{{.Names}}\t{{.Image}}\t{{.Status}}'

section "gita_test source"
# The onboarding notes put this on the Desktop, and in the container's workspace.
find "$HOME/Desktop" -maxdepth 6 -type d -name 'gita*' -not -path '*/build/*' -not -path '*/install/*' 2>/dev/null >>"$report"
while IFS= read -r file; do
    printf '\n----- %s -----\n' "$file" >>"$report"
    cat "$file" >>"$report"
done < <(find "$HOME/Desktop" -maxdepth 7 -type f \
    \( -name '*.py' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.msg' \
       -o -name '*.srv' -o -name '*.action' -o -name 'package.xml' -o -name 'CMakeLists.txt' \
       -o -name '*.xml' -o -name '*.yaml' \) \
    -not -path '*/build/*' -not -path '*/install/*' -not -path '*/log/*' 2>/dev/null \
    | grep -iE 'gita|src/' | head -80)

section "Inside the ROS container"
inner=$(cat <<'INNER'
source /opt/ros/foxy/setup.bash
[ -f install/setup.sh ] && source install/setup.sh
echo "--- environment"
env | grep -E '^(ROS_|RMW_|CYCLONEDDS|FASTRTPS|FASTDDS)'
echo "--- packages mentioning gita"
ros2 pkg list | grep -i gita
echo "--- topics"
timeout 8 ros2 topic list -t
echo "--- nodes"
timeout 8 ros2 node list
echo "--- services"
timeout 8 ros2 service list -t
echo "--- custom message definitions"
for type in $(timeout 8 ros2 topic list -t | sed -E 's/.*\[(.*)\]/\1/' | sort -u | grep -vE '^(rcl_interfaces|std_msgs|geometry_msgs|sensor_msgs|nav_msgs|tf2_msgs|builtin_interfaces)/'); do
    echo "### $type"
    ros2 interface show "$type"
done
for domain in 0 1 3; do
    echo "--- topics on ROS_DOMAIN_ID=$domain"
    ROS_DOMAIN_ID=$domain timeout 8 ros2 topic list -t
done
echo "--- source in the container"
find /home/srcuser -type f \( -name '*.py' -o -name '*.cpp' -o -name '*.msg' -o -name '*.srv' -o -name 'package.xml' \) \
    -not -path '*/build/*' -not -path '*/install/*' 2>/dev/null | grep -i gita | head -40 | while read -r file; do
    echo; echo "----- $file -----"; cat "$file"
done
INNER
)
if docker compose ps --services --filter status=running 2>/dev/null | grep -qx "$service"; then
    docker compose exec -T "$service" bash -c "$inner" >>"$report" 2>&1
else
    echo "Container $service is not running. Start it with: docker compose up -d" | tee -a "$report"
fi

section "Done"
echo "Report written to $report"
echo "Lines: $(wc -l <"$report")"
