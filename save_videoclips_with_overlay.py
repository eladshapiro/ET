import glob
import cv2 as cv
import os
import json
from tqdm import tqdm


def save_video_w_BB(video_path, jsonFolder, videos_with_BB_path):
    video_file_name = os.path.basename(video_path)

    # Define the output path for the processed video
    output_video_path = os.path.join(videos_with_BB_path, video_file_name)

    json_file_path = os.path.join(jsonFolder, video_file_name)
    json_file_path = json_file_path.replace('.mp4', '.json')

    frame_bboxes = {}

    with open(json_file_path, 'r') as f:
        data = json.load(f)
        start_frame = data['startFrame']
        predictedLabel = data['class']
        sensorId = data['sensorId']
        nowStr = data['nowStr']
        for bbox in data['path_history']['bbox']:
            frame_id = bbox[-1]  # Last element is the frame id
            coordinates = bbox[:4]  # First four elements are the bounding box coordinates
            frame_bboxes[frame_id] = coordinates

    LocalCap = cv.VideoCapture(video_path)

    ret, LocalFrame = LocalCap.read()

    if not ret:
        print(f"Failed to read video: {video_path}")
        return

    (H, W) = LocalFrame.shape[:2]

    # Define the codec and create a VideoWriter object to save the video
    fourcc = cv.VideoWriter_fourcc(*'avc1')  # Codec for mp4
    out = cv.VideoWriter(output_video_path, fourcc, LocalCap.get(cv.CAP_PROP_FPS), (W, H))

    frame_count = int(LocalCap.get(cv.CAP_PROP_FRAME_COUNT))
    middle_frame = frame_count // 2

    localframeID = start_frame + 1

    frame_counter = 0

    while True:
        ret, frame = LocalCap.read()

        if not ret:
            break

        frame_counter += 1
        localframeID += 1

        BB_color = (0, 255, 0)

        if localframeID in frame_bboxes:
            bboxStartX = frame_bboxes[localframeID][0]
            bboxStartY = frame_bboxes[localframeID][1]
            bboxEndX = frame_bboxes[localframeID][2]
            bboxEndY = frame_bboxes[localframeID][3]
            cv.rectangle(frame, (bboxStartX, bboxStartY), (bboxEndX, bboxEndY), BB_color, 2)
            cv.putText(frame, f'{predictedLabel}', (bboxStartX - 2, bboxStartY - 4),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, BB_color, 1, cv.LINE_AA)

        space = 20
        cv.putText(frame, "Sensor ID: " + format(sensorId), (7, space * 1), cv.FONT_HERSHEY_SIMPLEX, 0.5,
                   (100, 255, 0), 1, cv.LINE_AA)
        cv.putText(frame, "Frame: " + format(localframeID), (7, space * 3), cv.FONT_HERSHEY_SIMPLEX, 0.5,
                   (100, 255, 0), 1, cv.LINE_AA)
        cv.putText(frame, nowStr, (7, space * 2), cv.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 0), 1, cv.LINE_AA)

        # Write the frame into the output video file
        out.write(frame)

        # Save the middle frame as a JPG image
        if frame_counter == middle_frame:
            jpg_image_path = os.path.join(videos_with_BB_path, video_file_name.replace('.mp4', '.jpg'))
            cv.imwrite(jpg_image_path, frame)

    # Release everything when job is finished
    LocalCap.release()
    out.release()


def process_all_videos():
    with open('basePath.txt', 'r') as file:
        mainFolder = file.readline().strip()

    folderName = 'realTime'
    resultsDir = os.path.join(mainFolder, 'outResults', folderName)
    jsonFolder = os.path.join(resultsDir, 'Events_History_Data')
    videos_with_BB_path = os.path.join(resultsDir, 'video_clips_with_BB')

    if not os.path.exists(videos_with_BB_path):
        os.makedirs(videos_with_BB_path)
    else:
        files = glob.glob(os.path.join(videos_with_BB_path, '*'))
        for f in files:
            os.remove(f)

    videoFilesPath = glob.glob(os.path.join(resultsDir, '*.mp4'))

    # Process each video file and show progress with tqdm
    for video_file in tqdm(videoFilesPath, desc="Processing videos"):
        save_video_w_BB(video_file, jsonFolder, videos_with_BB_path)

    # save_video_w_BB(videoFilesPath[1], jsonFolder, videos_with_BB_path)


if __name__ == "__main__":
    process_all_videos()
