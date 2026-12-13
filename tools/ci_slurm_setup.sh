#!/usr/bin/env bash
# Disposable integration fixture, NEVER run on an existing Slurm installation.
set -euo pipefail
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted && "$(uname -s)" == Linux ]] || {
  echo "This installer is restricted to an ephemeral GitHub-hosted Linux runner" >&2; exit 2;
}
if [[ -e /etc/slurm/slurm.conf || -e /etc/slurm/slurmdbd.conf ]] || pgrep -x slurmctld >/dev/null || pgrep -x slurmd >/dev/null || pgrep -x slurmdbd >/dev/null; then
  echo "Refusing to modify an existing Slurm installation" >&2; exit 2
fi
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y slurm-wlm slurmdbd munge
sudo install -d -o slurm -g slurm /var/spool/slurmctld /var/log/slurm
sudo install -d -o root -g root /var/spool/slurmd
sudo systemctl start munge
munge -n | unmunge >/dev/null
host=$(hostname -s)
# Generate hardware description using this runner's own Slurm binary.
node=$(sudo slurmd -C | awk '/^NodeName=/{print; exit}')
[[ -n "$node" ]]
node=$(printf '%s\n' "$node" | sed -E 's/^NodeName=[^ ]+/NodeName='"$host"'/;s/ UpTime=.*$//')
memory=$(printf '%s\n' "$node" | sed -nE 's/.*RealMemory=([0-9]+).*/\1/p')
[[ -n "$memory" && "$memory" -gt 512 ]]
node=$(printf '%s\n' "$node" | sed -E 's/RealMemory=[0-9]+/RealMemory='"$((memory-256))"'/')
sudo tee /etc/slurm/slurm.conf >/dev/null <<EOF
ClusterName=eonopt-ci
SlurmctldHost=$host(127.0.0.1)
SlurmUser=slurm
SlurmdUser=root
SlurmctldPort=6817
SlurmdPort=6818
AuthType=auth/munge
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldPidFile=/var/spool/slurmctld/slurmctld.pid
SlurmdPidFile=/var/spool/slurmd/slurmd.pid
SlurmctldLogFile=/var/log/slurm/ctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
SwitchType=switch/none
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SelectType=select/cons_tres
SelectTypeParameters=CR_CPU
SchedulerType=sched/backfill
ReturnToService=2
JobAcctGatherType=jobacct_gather/linux
AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageHost=127.0.0.1
AccountingStoragePort=6819
$node NodeAddr=127.0.0.1 State=UNKNOWN
PartitionName=ci Nodes=$host Default=YES MaxTime=INFINITE State=UP
EOF
# Test-only database, localhost-bound, with fresh credentials.
# Do not include passwords or slurmdbd.conf in the evidence artifacts.
rootpass=$(openssl rand -hex 24)
dbpass=$(openssl rand -hex 24)
echo "::add-mask::$rootpass"
echo "::add-mask::$dbpass"
docker run --detach --name eonopt-ci-db \
  -p 127.0.0.1:3307:3306 \
  -e MARIADB_ROOT_PASSWORD="$rootpass" -e MARIADB_DATABASE=slurm_acct_db \
  -e MARIADB_USER=slurm -e MARIADB_PASSWORD="$dbpass" \
  mariadb:10.11 --innodb-buffer-pool-size=128M --innodb-lock-wait-timeout=900
for i in $(seq 1 90); do
  if docker exec eonopt-ci-db mariadb-admin ping --silent >/dev/null 2>&1; then break; fi
  sleep 1
done
docker exec eonopt-ci-db mariadb-admin ping --silent
# Database server initialization is asynchronous; a real TCP authenticated query
# distinguishes readiness from the temporary initialization server.
for i in $(seq 1 90); do
  if docker exec -e MYSQL_PWD="$dbpass" eonopt-ci-db mariadb -h127.0.0.1 -uslurm slurm_acct_db -e "SELECT 1" >/dev/null 2>&1; then break; fi
  sleep 1
done
docker exec -e MYSQL_PWD="$dbpass" eonopt-ci-db mariadb -h127.0.0.1 -uslurm slurm_acct_db -e "SELECT 1"
tmp=$(mktemp)
chmod 600 "$tmp"
trap 'rm -f "$tmp"' EXIT
cat >"$tmp" <<EOF
AuthType=auth/munge
DbdHost=$host
DbdAddr=127.0.0.1
DbdPort=6819
SlurmUser=slurm
LogFile=/var/log/slurm/dbd.log
PidFile=/var/spool/slurmctld/slurmdbd.pid
StorageType=accounting_storage/mysql
StorageHost=127.0.0.1
StoragePort=3307
StorageLoc=slurm_acct_db
StorageUser=slurm
StoragePass=$dbpass
EOF
sudo install -o slurm -g slurm -m 600 "$tmp" /etc/slurm/slurmdbd.conf
sudo systemctl start slurmdbd
for i in $(seq 1 90); do
  if sudo sacctmgr -n list cluster >/dev/null 2>&1; then break; fi
  sleep 1
done
sudo sacctmgr -i add cluster eonopt-ci
sudo sacctmgr -i add account ci Cluster=eonopt-ci Description=ci Organization=ci
sudo sacctmgr -i add user "$(id -un)" Cluster=eonopt-ci Account=ci DefaultAccount=ci
sudo systemctl start slurmctld
sudo systemctl start slurmd
for i in $(seq 1 90); do
  if scontrol ping | grep -q 'UP' && sinfo -h -N -o '%t' | grep -q '^idle$'; then break; fi
  sleep 1
done
scontrol ping
sinfo -N -l
sinfo -h -N -o '%t' | grep -q '^idle$'
sbatch --version
sacctmgr -n list cluster
