import argparse
import glob
import re
from pathlib import Path

import cv2

import utlis

###################################
DEFAULT_IMAGE_PATH = '2.jpg'
DEFAULT_BRIGHTNESS = 0
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
SCALE = 3
###################################


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Realtime object measurement with selectable webcam input.'
    )
    parser.add_argument(
        '--camera',
        help='Camera index, /dev/video path, or a camera-name substring such as "JETE-W7".',
    )
    parser.add_argument(
        '--image',
        help='Use an image file instead of a webcam feed.',
    )
    parser.add_argument(
        '--brightness',
        type=float,
        default=DEFAULT_BRIGHTNESS,
        help='Camera brightness to request from OpenCV. Lower values help if the webcam image looks washed out.',
    )
    parser.add_argument(
        '--list-cameras',
        action='store_true',
        help='List working cameras detected on this machine and exit.',
    )
    parser.add_argument(
        'input_path',
        nargs='?',
        help='Optional image path for backwards-compatible image input.',
    )
    return parser


def _camera_index_hint(source):
    if isinstance(source, int):
        return source

    match = re.search(r'video(\d+)$', str(source))
    if match:
        return int(match.group(1))

    return -1


def _linux_camera_name(device_path):
    name_path = Path('/sys/class/video4linux') / Path(device_path).name / 'name'
    try:
        return name_path.read_text(encoding='utf-8').strip()
    except OSError:
        return ''


def _open_video_capture(source):
    if isinstance(source, str) and source.startswith('/dev/video'):
        return cv2.VideoCapture(source, cv2.CAP_V4L2)
    return cv2.VideoCapture(source)


def _probe_camera(source, name=''):
    cap = _open_video_capture(source)
    try:
        if not cap.isOpened():
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        success, frame = cap.read()
        if not success or frame is None:
            return None

        height, width = frame.shape[:2]
        return {
            'source': source,
            'name': name,
            'width': width,
            'height': height,
            'frame_area': width * height,
            'index_hint': _camera_index_hint(source),
        }
    finally:
        cap.release()


def discover_cameras():
    cameras = []
    previous_log_level = None

    if hasattr(cv2, 'utils') and hasattr(cv2.utils, 'logging'):
        previous_log_level = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)

    try:
        for device_path in sorted(glob.glob('/dev/video*'), key=_camera_index_hint):
            camera = _probe_camera(device_path, _linux_camera_name(device_path))
            if camera is not None:
                cameras.append(camera)

        if cameras:
            return cameras

        for index in range(5):
            camera = _probe_camera(index, 'Camera {}'.format(index))
            if camera is not None:
                cameras.append(camera)

        return cameras
    finally:
        if previous_log_level is not None:
            cv2.utils.logging.setLogLevel(previous_log_level)


def choose_default_camera(cameras):
    if not cameras:
        return {
            'source': 0,
            'name': 'Camera 0',
            'width': 0,
            'height': 0,
            'frame_area': 0,
            'index_hint': 0,
        }

    if len(cameras) == 1:
        return cameras[0]

    primary_camera = min(cameras, key=lambda camera: camera['index_hint'])
    distinct_names = {camera['name'] for camera in cameras if camera['name']}

    if primary_camera['name'] and len(distinct_names) > 1:
        alternate_cameras = [
            camera for camera in cameras if camera['name'] != primary_camera['name']
        ]
        if alternate_cameras:
            return max(
                alternate_cameras,
                key=lambda camera: (camera['frame_area'], camera['index_hint']),
            )

    return max(cameras, key=lambda camera: (camera['frame_area'], camera['index_hint']))


def resolve_requested_camera(camera_arg, cameras):
    if not camera_arg:
        return choose_default_camera(cameras)

    camera_arg = camera_arg.strip()

    if camera_arg.isdigit():
        return {
            'source': int(camera_arg),
            'name': 'Camera index {}'.format(camera_arg),
            'width': 0,
            'height': 0,
            'frame_area': 0,
            'index_hint': int(camera_arg),
        }

    if camera_arg.startswith('/dev/video'):
        return {
            'source': camera_arg,
            'name': _linux_camera_name(camera_arg) or camera_arg,
            'width': 0,
            'height': 0,
            'frame_area': 0,
            'index_hint': _camera_index_hint(camera_arg),
        }

    camera_arg_lower = camera_arg.lower()
    matches = []
    for camera in cameras:
        camera_name = (camera['name'] or '').lower()
        camera_source = str(camera['source']).lower()
        camera_basename = Path(str(camera['source'])).name.lower()

        if (
            camera_arg_lower in camera_name
            or camera_arg_lower in camera_source
            or camera_arg_lower in camera_basename
        ):
            matches.append(camera)

    if matches:
        return max(matches, key=lambda camera: (camera['frame_area'], camera['index_hint']))

    raise ValueError(
        "Camera '{}' was not found. Run with --list-cameras to see available devices.".format(
            camera_arg
        )
    )


def print_cameras(cameras):
    if not cameras:
        print('No working cameras were detected.')
        return

    default_camera = choose_default_camera(cameras)
    print('Detected cameras:')
    for camera in cameras:
        marker = '*' if camera['source'] == default_camera['source'] else ' '
        label = camera['name'] or 'Unnamed camera'
        print(
            '{} {} - {} ({}x{})'.format(
                marker,
                camera['source'],
                label,
                camera['width'],
                camera['height'],
            )
        )

    print('\n* = default camera when you run without --camera')


def open_camera(source, brightness):
    cap = _open_video_capture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not open camera {}. Try --list-cameras and then pass --camera /dev/videoN.".format(
                source
            )
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, brightness)
    return cap


def main():
    args = build_arg_parser().parse_args()
    image_path = args.image or args.input_path
    use_webcam = image_path is None

    cameras = []
    if use_webcam and (
        args.list_cameras
        or args.camera is None
        or (not args.camera.isdigit() and not args.camera.startswith('/dev/video'))
    ):
        cameras = discover_cameras()

    if args.list_cameras:
        print_cameras(cameras)
        return

    cap = None
    static_image = None

    if use_webcam:
        selected_camera = resolve_requested_camera(args.camera, cameras)
        cap = open_camera(selected_camera['source'], args.brightness)
        camera_name = selected_camera['name'] or str(selected_camera['source'])
        print(
            'Using camera: {} [{}], brightness={}'.format(
                camera_name,
                selected_camera['source'],
                args.brightness,
            )
        )
    else:
        static_image = cv2.imread(image_path or DEFAULT_IMAGE_PATH)
        if static_image is None:
            raise FileNotFoundError('Could not read image: {}'.format(image_path))

    try:
        while True:
            if use_webcam:
                success, img = cap.read()
                if not success or img is None:
                    print('Failed to read a frame from the selected camera.')
                    break
            else:
                img = static_image.copy()

            biggest = utlis.detectPaperContour(img, minArea=50000)
            if biggest is not None:
                paperW, paperH = utlis.getQuadSize(biggest)
                if paperW >= paperH:
                    warpW, warpH = 297 * SCALE, 210 * SCALE
                else:
                    warpW, warpH = 210 * SCALE, 297 * SCALE

                imgWarp = utlis.warpImg(img, biggest, warpW, warpH)
                imgWarpWorking = utlis.prepareDetectionImage(imgWarp)
                imgContours2 = imgWarp.copy()
                _, conts2 = utlis.getContours(
                    imgWarpWorking,
                    minArea=2000,
                    filter=4,
                    cThr=[50, 50],
                    draw=False,
                )
                if len(conts2) != 0:
                    for obj in conts2:
                        cv2.polylines(imgContours2, [obj[2]], True, (0, 255, 0), 2)
                        nPoints = utlis.reorder(obj[2])
                        nW = round(
                            (
                                utlis.findDis(
                                    nPoints[0][0] // SCALE,
                                    nPoints[1][0] // SCALE,
                                )
                                / 10
                            ),
                            1,
                        )
                        nH = round(
                            (
                                utlis.findDis(
                                    nPoints[0][0] // SCALE,
                                    nPoints[2][0] // SCALE,
                                )
                                / 10
                            ),
                            1,
                        )
                        cv2.arrowedLine(
                            imgContours2,
                            (nPoints[0][0][0], nPoints[0][0][1]),
                            (nPoints[1][0][0], nPoints[1][0][1]),
                            (255, 0, 255),
                            3,
                            8,
                            0,
                            0.05,
                        )
                        cv2.arrowedLine(
                            imgContours2,
                            (nPoints[0][0][0], nPoints[0][0][1]),
                            (nPoints[2][0][0], nPoints[2][0][1]),
                            (255, 0, 255),
                            3,
                            8,
                            0,
                            0.05,
                        )
                        x, y, w, h = obj[3]
                        cv2.putText(
                            imgContours2,
                            '{}cm'.format(nW),
                            (x + 30, y - 10),
                            cv2.FONT_HERSHEY_COMPLEX_SMALL,
                            1.5,
                            (255, 0, 255),
                            2,
                        )
                        cv2.putText(
                            imgContours2,
                            '{}cm'.format(nH),
                            (x - 70, y + h // 2),
                            cv2.FONT_HERSHEY_COMPLEX_SMALL,
                            1.5,
                            (255, 0, 255),
                            2,
                        )
                cv2.imshow('A4', imgContours2)
            else:
                cv2.putText(
                    img,
                    'Paper not detected. Reduce glare or lower --brightness.',
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )

            img = cv2.resize(img, (0, 0), None, 0.5, 0.5)
            cv2.imshow('Original', img)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break

            if not use_webcam and key != 255:
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
