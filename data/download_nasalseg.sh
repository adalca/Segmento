#!/usr/bin/env bash
# Download NasalSeg (CC BY 4.0, https://doi.org/10.5281/zenodo.13893419, ~210 MB) into data/NasalSeg/
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p NasalSeg
curl -L --fail -o NasalSeg.zip "https://zenodo.org/api/records/13893419/files/NasalSeg.zip/content"
unzip -q NasalSeg.zip -d NasalSeg
rm NasalSeg.zip
echo "NasalSeg: $(ls NasalSeg/images | wc -l) images in $(pwd)/NasalSeg"
