# Test videos

Videos are not committed to git (`.gitignore` skips `data/` and `*.mp4`).

| File | Use | Source and licence |
|---|---|---|
| `car-detection.mp4` (included in the tarball) | Steps 2-3 (preprocess, streams); quick detection test. No traffic light. | Intel IoT DevKit sample videos, https://github.com/intel-iot-devkit/sample-videos, CC BY 4.0 |
| `video4.mp4` (download) | **Main demo** - fixed camera, signal + stop line | Tiago Silva, *Dataset for Traffic Evaluation*, Zenodo 2024, DOI 10.5281/zenodo.14041920, CC BY 4.0 |
| `video6.mp4` (download) | Same junction, shorter | same as above |
| `rlr_occasions.mp4` (download) | Step 4 lesson: why a moving / cut scene breaks a fixed ROI | same as above |

Download the Zenodo clips with `bash scripts/get_videos.sh` (needs internet).

The Zenodo clips show a corner logo of a YouTube channel, so the footage most
likely belongs to that channel. Use them for development and testing only;
don't publish frames or GIFs from them in the public repository.
