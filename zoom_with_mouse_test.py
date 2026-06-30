import cv2
import numpy as np

# Global variables to store last known mouse position
last_known_x = -1
last_known_y = -1
right_button_down = False

# Function to handle mouse events
def mouse_event(event, x, y, flags, param):
    global zoom_factor, pivot_x, pivot_y, last_known_x, last_known_y, image, cropped_image,\
            x1, y1, right_button_down, x_ancor, y_ancor, pivot_x_ancor, pivot_y_ancor

    if event == cv2.EVENT_MOUSEMOVE:
        # Update last known mouse position
        last_known_x = x / image.shape[1] * cropped_image.shape[1] + x1
        last_known_y = y / image.shape[0] * cropped_image.shape[0] + y1

        if right_button_down:
            temp_pivot_x = pivot_x_ancor - (x - x_ancor) / image.shape[1] * cropped_image.shape[1]
            temp_pivot_y = pivot_y_ancor - (y - y_ancor) / image.shape[0] * cropped_image.shape[0]

            if temp_pivot_x + cropped_image.shape[1] / 2 < image.shape[1] and temp_pivot_x - cropped_image.shape[1] / 2 > 0:
                pivot_x = temp_pivot_x

            if temp_pivot_y + cropped_image.shape[0] / 2 < image.shape[0] and temp_pivot_y - cropped_image.shape[0] / 2 > 0:
                pivot_y = temp_pivot_y


    elif event == cv2.EVENT_RBUTTONDOWN:
        right_button_down = True
        x_ancor = x
        y_ancor = y
        pivot_x_ancor = pivot_x
        pivot_y_ancor = pivot_y

    elif event == cv2.EVENT_RBUTTONUP:
        right_button_down = False

    elif event == cv2.EVENT_MOUSEHWHEEL:
        x = last_known_x
        y = last_known_y

        zoom_adjusment = 1.1

        # Zoom in
        if flags < 0:
            zoom_factor *= zoom_adjusment
            temp_pivot_x = x + (pivot_x - x) / zoom_adjusment
            temp_pivot_y = y + (pivot_y - y) / zoom_adjusment
        # Zoom out
        else:
            zoom_factor /= zoom_adjusment
            temp_pivot_x = x + (pivot_x - x) * zoom_adjusment
            temp_pivot_y = y + (pivot_y - y) * zoom_adjusment

        if 1 <= zoom_factor <= 10:
            pivot_x = temp_pivot_x
            pivot_y = temp_pivot_y
        else:
            zoom_factor = max(1.0, min(zoom_factor, 10.0))


# Main function
def main():
    global zoom_factor, pivot_x, pivot_y, image, cropped_image, x1, y1

    # Load an image
    image = cv2.imread('/home/eliran/Desktop/anomalyResults/outResults/realTime/0sec_0.402_ID_6411_Ch0.jpg')
    if image is None:
        print("Could not open or find the image")
        return

    zoom_factor = 1.0


    # Create a window and set the mouse callback function
    cv2.namedWindow('Zoomable Image')
    cv2.setMouseCallback('Zoomable Image', mouse_event)

    while True:

        if zoom_factor == 1:
            pivot_x, pivot_y = image.shape[1] // 2, image.shape[0] // 2

        # Calculate the ROI based on the center of zoom and the current zoom factor
        cropped_half_width = int(image.shape[1] / (2 * zoom_factor))
        cropped_half_height = int(image.shape[0] / (2 * zoom_factor))

        x1 = max(0, int(pivot_x - cropped_half_width))
        x2 = min(image.shape[1], int(pivot_x + cropped_half_width))
        y1 = max(0, int(pivot_y - cropped_half_height))
        y2 = min(image.shape[0], int(pivot_y + cropped_half_height))

        # Get the cropped region of interest
        cropped_image = image[y1:y2, x1:x2]

        # Resize the bordered image to maintain the original window size
        resized_image = cv2.resize(cropped_image, (image.shape[1], image.shape[0]))

        # Display the zoomable image
        cv2.imshow('Zoomable Image', resized_image)

        # Check for key events
        key = cv2.waitKey(20)
        if key == 27:  # ESC key to exit
            break

    # Destroy all windows
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
