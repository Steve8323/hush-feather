# Prepare one minute of video

[prepare_video.py](prepare_video.py) converts a local MP4 or MOV into a pair of grayscale image sequences. Use a recording of one consenting speaker, facing the camera in a continuous, well-lit shot. Keep the eyes and mouth visible. The evaluation used ordinary spoken English with audio withheld. Deliberate silent mouthing is untested.

The tool reads one video stream and never decodes audio. It makes no network requests. The output still shows the speaker's face. Keep it private and outside source control.

## Install the optional tracker

In a Python 3.12 environment on Linux, install the video dependencies. A separate environment avoids changing the recognition dependencies.

```sh
python -m pip install numpy 'av>=16' 'opencv-contrib-python-headless>=4.10' 'mediapipe==0.10.32'
python -B prepare_video.py --self-test
```

The self-test checks the geometry on a synthetic grid using NumPy and OpenCV. The original transfer runs reported PyAV 19.1.0, OpenCV 5.1.0, NumPy 2.5.5 and MediaPipe 0.10.32. Library versions and video encoding can change pixels.

Supply three separate files from [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and [Chaplin's alignment template](https://github.com/amanvirparhar/chaplin/tree/7aee1f8fca776ce4f63690063310b53573b7d804/pipelines/detectors/retinaface). Review the upstream terms before downloading. No detector or template files are included. Run the commands below once from the source root with a new asset directory.

```sh
mkdir tracking-assets
curl -fL -o tracking-assets/yunet.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -fL -o tracking-assets/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
curl -fL -o tracking-assets/20words_mean_face.npy \
  https://raw.githubusercontent.com/amanvirparhar/chaplin/7aee1f8fca776ce4f63690063310b53573b7d804/pipelines/detectors/retinaface/20words_mean_face.npy
python -B prepare_video.py --self-test --assets tracking-assets
```

This second check verifies the three SHA-256 values in the script, initializes the detectors and checks that a blank image yields no face. Every real run checks the same hashes before loading files. A URL can change. Investigate mismatches before using another revision.

## Run on a local recording

Use exactly 1,500 consecutive frames at 25 fps with the first timestamp at zero. Use upright video with square pixels. For a source at a different frame rate or a longer recording, this optional FFmpeg command takes the first minute. It drops or repeats frames to reach 25 fps. Choose an unbroken source with at least 60 seconds of real video.

```sh
ffmpeg -nostdin -n -i recording.mp4 -map 0:v:0 -an -sn -dn \
  -vf 'setpts=PTS-STARTPTS,fps=25' -frames:v 1500 \
  -c:v libx264 -crf 16 -pix_fmt yuv420p minute.mp4
```

Use a fresh output path on a filesystem that supports hard links.

```sh
python -B prepare_video.py minute.mp4 crops.npz --assets tracking-assets
```

Pass the resulting crops.npz to the visual reader. Its only fields are `lip` and `face`, each an unsigned eight-bit array of shape `[1500, 96, 96]` in time, height, width order. The script leaves existing outputs intact. No video, landmark coordinates or speaker identifiers are embedded as metadata.

## Geometry and limits

* The script buffers five seconds of grayscale frames at a time. Every third frame and the final frame of each block supply 43 landmark probes. Missing landmarks are interpolated only within the block. At least 80% of probes must succeed and observed gaps must be at most six frames.
* YuNet finds candidate faces. MediaPipe estimates a dense mesh on a square around the face. Eight smoothed landmarks align the mouth to a mean-face template. The second stream uses smoothed eye positions and a square 3.75 times the inter-eye distance.
* The default detection width is 480 pixels. The optional `--width 384` and `--width 320` select the other widths used in the transfer evaluation. Width affects detection. It does not change the output dimensions.
* This implements the ordinary single-face path. One transfer recording used an extra proposal check that is omitted here. The public tool rejects a probe with multiple detections. It cannot verify identity, detect every bystander or guarantee continuity across camera cuts. A dark frame, an eye separation below 15 source pixels or unreliable tracking also stops processing. Use a closer, unobstructed recording in that case.
* The evaluation timed recognition from prepared crops. Preparation, including detector initialization, uses additional time and memory. A synthetic self-test alone cannot establish matching pixels on real recordings.

The alignment adapts Auto-AVSR's RetinaFace preprocessing through Chaplin, copyright 2023 Imperial College London (Pingchuan Ma). See the [Apache 2.0 license](licenses/Apache-2.0.txt) and [Chaplin notice](licenses/Chaplin-MIT.txt).
