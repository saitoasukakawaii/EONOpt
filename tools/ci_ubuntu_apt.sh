#!/usr/bin/env bash
# Install distro dependencies on the disposable ubuntu-24.04 hosted image.
# Limit APT to the image's Ubuntu sources; unrelated preinstalled vendor
# repositories (e.g. packages.microsoft.com) must not block these packages.
set -euo pipefail
if [[ "${GITHUB_ACTIONS:-}" != true || "${RUNNER_ENVIRONMENT:-}" != github-hosted || "$(uname -s)" != Linux ]]; then
  echo "This installer requires a disposable GitHub-hosted Linux runner" >&2
  exit 2
fi
if (( $# == 0 )); then
  echo "Usage: bash tools/ci_ubuntu_apt.sh package [package ...]" >&2
  exit 2
fi
sources=/etc/apt/sources.list.d/ubuntu.sources
if [[ ! -s "$sources" ]]; then
  echo "Expected Ubuntu 24.04 runner source list is missing: $sources" >&2
  exit 2
fi
# Keep normal signature verification, mirror configuration and package checks.
opts=(-o "Dir::Etc::sourcelist=$sources" -o Dir::Etc::sourceparts=- -o Acquire::Retries=3)
sudo apt-get "${opts[@]}" -o APT::Update::Error-Mode=any update
sudo env DEBIAN_FRONTEND=noninteractive apt-get "${opts[@]}" install -y "$@"
