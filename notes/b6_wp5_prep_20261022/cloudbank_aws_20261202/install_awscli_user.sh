#!/usr/bin/env bash
# Non-root AWS CLI v2 installer for Linux x86_64 (WSL, EC2, pronghorn) and aarch64 (DeltaAI).
set -euo pipefail

INSTALL_DIR="${AWS_INSTALL_DIR:-$HOME/.local/aws-cli}"
BIN_DIR="${AWS_BIN_DIR:-$HOME/.local/bin}"
ARCH="$(uname -m)"

case "$ARCH" in
  x86_64|amd64)
    PKG_URL="https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip"
    ;;
  aarch64|arm64)
    PKG_URL="https://awscli.amazonaws.com/awscli-exe-linux-aarch64.zip"
    ;;
  *)
    echo "Unsupported architecture: $ARCH" >&2
    exit 1
    ;;
esac

for dep in curl unzip; do
  command -v "$dep" >/dev/null 2>&1 || { echo "Missing required tool: $dep" >&2; exit 1; }
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading AWS CLI v2 for $ARCH from $PKG_URL ..."
curl -fsSL "$PKG_URL" -o "$TMP_DIR/awscliv2.zip"
unzip -q "$TMP_DIR/awscliv2.zip" -d "$TMP_DIR"

mkdir -p "$INSTALL_DIR" "$BIN_DIR"
"$TMP_DIR/aws/install" -i "$INSTALL_DIR" -b "$BIN_DIR" --update

echo "Installed: $("$BIN_DIR/aws" --version)"
if ! command -v aws >/dev/null 2>&1; then
  echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\""
fi
